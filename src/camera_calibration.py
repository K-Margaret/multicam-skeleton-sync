"""Checkerboard calibration algorithms and their image/video command-line modes."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_intrinsics(calibration: Path, camera2_calibration_width: int | None,
                    camera2_video_width: int) -> tuple[dict, dict]:
    """Load both (3, 3) K matrices and distortion vectors in video pixels.

    Camera 2 was calibrated on a centered crop. The principal-point shift
    maps its K to the full-width recording; pass None when no crop was used.
    The returned dictionaries are keyed by ``camera1`` and ``camera2``.
    """
    matrices = {}
    distortion = {}
    for camera in ("camera1", "camera2"):
        matrices[camera] = np.load(calibration / f"{camera}_K.npy").astype(np.float64)
        distortion[camera] = np.load(calibration / f"{camera}_dist.npy").astype(np.float64)
        if matrices[camera].shape != (3, 3):
            raise ValueError(f"Invalid intrinsic matrix for {camera}")
    if camera2_calibration_width is not None:
        matrices["camera2"][0, 2] += (
            camera2_video_width - camera2_calibration_width) / 2.0
    return matrices, distortion


def normalize_corners(corners: np.ndarray) -> np.ndarray:
    """Ensure corners have shape (N, 1, 2) and dtype float32."""
    arr = np.asarray(corners, dtype=np.float32)
    return arr.reshape(-1, 1, 2)


def create_object_points(pattern_size: tuple[int, int], square_size: float) -> np.ndarray:
    """Create 3D coordinates of inner chessboard corners in the board frame (Z = 0)."""
    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid * np.float32(square_size)
    return objp


def is_sharp_enough(gray: np.ndarray, min_laplacian_var: float = 20.0) -> tuple[bool, float]:
    """Estimate image sharpness using variance of the Laplacian."""
    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return score >= min_laplacian_var, score


def is_sufficiently_different(
    corners: np.ndarray,
    prev_corners: np.ndarray | None,
    min_mean_shift_px: float = 5.0,
) -> bool:
    """Check whether corners moved enough compared to the last accepted sample."""
    curr = normalize_corners(corners)
    if prev_corners is None:
        return True
    prev = normalize_corners(prev_corners)
    if prev.shape != curr.shape:
        return True
    mean_shift = float(np.mean(np.linalg.norm(curr - prev, axis=2)))
    return mean_shift >= min_mean_shift_px


def detect_chessboard_corners(
    gray: np.ndarray,
    pattern_size: tuple[int, int],
    subpix_win: tuple[int, int] = (11, 11),
) -> tuple[bool, np.ndarray | None]:
    """Find inner chessboard corners and refine to sub-pixel accuracy."""
    find_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags=find_flags)
    if not found or corners is None:
        return False, None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(gray, normalize_corners(corners), subpix_win, (-1, -1), criteria)
    return True, normalize_corners(refined)


def extract_calibration_samples_from_video(
    video_path: str,
    pattern_size: tuple[int, int],
    square_size: float,
    frame_step: int = 10,
    max_samples: int = 30,
    min_laplacian_var: float = 80.0,
    min_mean_shift_px: float = 15.0,
) -> tuple[list[np.ndarray], list[np.ndarray], list[int], tuple[int, int], dict]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    single_objp = create_object_points(pattern_size, square_size)
    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    sampled_frame_indices: list[int] = []
    last_accepted_corners: np.ndarray | None = None

    image_size: tuple[int, int] | None = None
    frame_idx = 0
    checked_frames = 0
    detected_frames = 0
    skipped_blur = 0
    skipped_similar = 0
    skipped_not_found = 0

    try:
        while len(imgpoints) < max_samples:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % max(1, frame_step) != 0:
                frame_idx += 1
                continue

            checked_frames += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if image_size is None:
                image_size = (gray.shape[1], gray.shape[0])

            sharp, _ = is_sharp_enough(gray, min_laplacian_var=min_laplacian_var)
            if not sharp:
                skipped_blur += 1
                frame_idx += 1
                continue

            found, corners = detect_chessboard_corners(gray, pattern_size)
            if not found or corners is None:
                skipped_not_found += 1
                frame_idx += 1
                continue

            detected_frames += 1

            if not is_sufficiently_different(
                corners, last_accepted_corners, min_mean_shift_px=min_mean_shift_px
            ):
                skipped_similar += 1
                frame_idx += 1
                continue

            objpoints.append(single_objp.copy())
            imgpoints.append(normalize_corners(corners))
            sampled_frame_indices.append(frame_idx)
            last_accepted_corners = normalize_corners(corners)
            frame_idx += 1
    finally:
        cap.release()

    if image_size is None:
        raise RuntimeError("No frames could be read from the video.")

    stats = {
        "total_frames_scanned": frame_idx,
        "checked_frames": checked_frames,
        "skipped_blur": skipped_blur,
        "skipped_not_found": skipped_not_found,
        "detected_frames": detected_frames,
        "skipped_similar": skipped_similar,
        "accepted_samples": len(imgpoints),
    }
    return objpoints, imgpoints, sampled_frame_indices, image_size, stats


def compute_mean_reprojection_error(
    objpoints: list[np.ndarray],
    imgpoints: list[np.ndarray],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rvecs: list[np.ndarray],
    tvecs: list[np.ndarray],
) -> float:
    """Compute mean Euclidean reprojection error in pixels across all calibration views."""
    total_error = 0.0
    total_points = 0

    for objp, imgp, rvec, tvec in zip(objpoints, imgpoints, rvecs, tvecs):
        projected, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, dist_coeffs)
        err = cv2.norm(imgp, projected, cv2.NORM_L2)
        n_pts = len(objp)
        total_error += err * err
        total_points += n_pts

    return float(np.sqrt(total_error / max(total_points, 1)))


def calibrate_from_video(
    video_path: str,
    pattern_size: tuple[int, int],
    square_size: float = 2.56,
    frame_step: int = 10,
    max_samples: int = 30,
    min_laplacian_var: float = 80.0,
    min_mean_shift_px: float = 15.0,
    calibration_flags: int = 0,
) -> dict:
    """Fit native-pixel K (3, 3) and distortion from distinct board views.

    ``pattern_size`` counts inner corners, while ``square_size`` sets the
    unit of board object points. At least ten accepted views are required.
    The result includes K, distortion, per-view poses, and sampled frames.
    """
    objpoints, imgpoints, sampled_frame_indices, image_size, stats = (
        extract_calibration_samples_from_video(
            video_path=video_path,
            pattern_size=pattern_size,
            square_size=square_size,
            frame_step=frame_step,
            max_samples=max_samples,
            min_laplacian_var=min_laplacian_var,
            min_mean_shift_px=min_mean_shift_px,
        )
    )

    if len(imgpoints) < 10:
        raise ValueError(
            f"Only {len(imgpoints)} valid views collected (need at least ~10). "
            "Check pattern_size (inner corners), lighting/glare on the laptop screen, "
            "or lower frame_step / min_laplacian_var / min_mean_shift_px."
        )

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None, flags=calibration_flags
    )
    mean_err = compute_mean_reprojection_error(
        objpoints, imgpoints, camera_matrix, dist_coeffs, rvecs, tvecs
    )

    return {
        "rms": float(rms),
        "mean_reprojection_error_px": mean_err,
        "camera_matrix": camera_matrix,
        "dist_coeffs": dist_coeffs,
        "rvecs": rvecs,
        "tvecs": tvecs,
        "image_size": image_size,
        "stats": stats,
        "objpoints": objpoints,
        "imgpoints": imgpoints,
        "sampled_frame_indices": sampled_frame_indices,
        "calibration_flags": calibration_flags,
    }


def undistort_video(
    input_video_path: str,
    output_video_path: str,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    alpha: float = 0.0,
    fourcc_str: str = "mp4v",
) -> None:
    """Undistort an entire video using precomputed `initUndistortRectifyMap` + `remap`."""
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    new_cam_mtx, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (width, height), alpha, (width, height)
    )
    map1, map2 = cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, None, new_cam_mtx, (width, height), cv2.CV_16SC2
    )

    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            undistorted = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)
            writer.write(undistorted)
    finally:
        cap.release()
        writer.release()




def calibrate_image(
    image_path: Path,
    output_dir: Path,
    pattern_size: tuple[int, int] = (6, 3),
    square_size_cm: float = 2.0,
    initial_focal_px: float = 4000.0,
    size_is_placeholder: bool = True,
) -> np.ndarray:
    """Run the repository detector and a constrained OpenCV one-view fit.

    Args:
        image_path: checkerboard PNG path, or HEIC path with a sibling PNG.
        output_dir: directory for JSON result and cropped PNG overlay.
        pattern_size: (2,) inner corners [columns, rows].
        square_size_cm: physical square pitch in centimeters; demo default.
        initial_focal_px: positive starting focal length in image pixels.
        size_is_placeholder: whether square_size_cm has been measured.

    Returns:
        K: (3, 3) constrained camera intrinsic matrix in image pixels.
    """
    if image_path.suffix.lower() in {".heic", ".heif"}:
        converted = image_path.with_suffix(".png")
        if not converted.exists():
            raise FileNotFoundError(f"Convert HEIC to PNG first: {converted}")
        image_path = converted
    if square_size_cm <= 0 or initial_focal_px <= 0:
        raise ValueError("Square size and initial focal length must be positive")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = detect_chessboard_corners(gray, pattern_size)
    if not found or corners is None:
        raise ValueError(f"No {pattern_size[0]}x{pattern_size[1]} checkerboard found")

    # Repo helper: P_ij = (i*s, j*s, 0), with s in centimeters.
    board_points = create_object_points(pattern_size, square_size_cm)
    height, width = gray.shape
    image_size = (width, height)
    # One-view constraints: K=[[f,0,W/2],[0,f,H/2],[0,0,1]].
    K_initial = np.array([
        [initial_focal_px, 0.0, width / 2],
        [0.0, initial_focal_px, height / 2],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
        | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6
    )
    # Fit f and board R,t via the repo's OpenCV calibration approach.
    rms, K, distortion, rvecs, tvecs = cv2.calibrateCamera(
        [board_points], [corners], image_size, K_initial, None, flags=flags,
    )
    measured_rms = compute_mean_reprojection_error(
        [board_points], [corners], K, distortion, rvecs, tvecs,
    )
    projected, _ = cv2.projectPoints(board_points, rvecs[0], tvecs[0], K, distortion)
    projected = projected.reshape(-1, 2)
    observed = corners.reshape(-1, 2)
    overlay = image.copy()
    for (u, v), (pu, pv) in zip(observed, projected):
        cv2.circle(overlay, (round(u), round(v)), 4, (0, 210, 0), -1)
        cv2.circle(overlay, (round(pu), round(pv)), 6, (0, 0, 255), 2)
    low = np.maximum(np.floor(observed.min(axis=0) - 100).astype(int), 0)
    high = np.minimum(np.ceil(observed.max(axis=0) + 100).astype(int), [width, height])
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "corner_overlay.png"), overlay[low[1]:high[1], low[0]:high[0]])
    np.savez_compressed(output_dir / "corners.npz", observed_uv=observed, projected_uv=projected,
                        object_points_cm=board_points)
    result = {
        "source_image": str(image_path.resolve()),
        "repo_detector": "findChessboardCorners + cornerSubPix",
        "method": "cv2.calibrateCamera with one-view constraints",
        "status": "single_view_constrained_demo_not_full_calibration",
        "inner_corners": list(pattern_size), "corner_count": len(corners),
        "square_size_cm": square_size_cm, "square_size_is_placeholder": size_is_placeholder,
        "image_size": [width, height], "K": K.tolist(),
        "dist_coeffs": distortion.ravel().tolist(),
        "opencv_rms_px": float(rms), "mean_reprojection_error_px": measured_rms,
        "rvec": rvecs[0].ravel().tolist(), "tvec_cm": tvecs[0].ravel().tolist(),
        "assumptions": ["fx = fy", "skew = 0", "principal point = image center", "distortion = 0"],
        "note": "One board image cannot calibrate a general K. The repo's video routine requires at least 10 distinct views.",
    }
    (output_dir / "calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Detected {len(corners)} inner corners; RMS {measured_rms:.3f} px")
    print("K = np.array(" + repr(K.tolist()) + ", dtype=float)")
    print(f"Saved results to {output_dir}")
    return K



def run_one(label: str, video: Path, output_dir: Path, square_size_cm: float,
            placeholder: bool, frame_step: int, max_samples: int) -> dict:
    """Fit one camera and save (3,3) K plus (5,) distortion coefficients.

    Args:
        label: camera name for output files.
        video: input calibration video path.
        output_dir: destination directory.
        square_size_cm: checkerboard pitch in centimeters.
        placeholder: whether the pitch has not yet been measured.
        frame_step: scan every Nth frame.
        max_samples: maximum number of accepted board views.

    Returns:
        record: JSON-compatible calibration values, frame indices, and errors.
    """
    if not video.is_file() or square_size_cm <= 0:
        raise ValueError(f"Video must exist and square size must be positive: {video}")
    result = calibrate_from_video(
        str(video), pattern_size=(6, 3), square_size=square_size_cm,
        frame_step=frame_step, max_samples=max_samples,
        min_laplacian_var=80.0, min_mean_shift_px=15.0,
        calibration_flags=cv2.CALIB_FIX_K3,
    )
    camera_K = np.asarray(result["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(result["dist_coeffs"], dtype=np.float64).ravel()
    if camera_K.shape != (3, 3) or not np.isfinite(camera_K).all() or np.any(np.diag(camera_K) <= 0):
        raise ValueError(f"Invalid intrinsic matrix for {label}")
    if not np.isfinite(distortion).all():
        raise ValueError(f"Invalid distortion coefficients for {label}")
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / f"{label}_K.npy", camera_K)
    np.save(output_dir / f"{label}_dist.npy", distortion)

    # Per-view RMS_j = sqrt(mean_i ||project(P_i)-uv_ij||²), in pixels.
    view_errors = []
    for board, image, rvec, tvec in zip(result["objpoints"], result["imgpoints"],
                                        result["rvecs"], result["tvecs"]):
        projected, _ = cv2.projectPoints(board, rvec, tvec, camera_K, distortion)
        delta = projected.reshape(-1, 2) - image.reshape(-1, 2)
        view_errors.append(float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1)))))
    record = {
        "camera": label, "video": str(video.resolve()),
        "image_size_px": list(result["image_size"]),
        "pattern_inner_corners": [6, 3], "square_size_cm": square_size_cm,
        "square_size_is_placeholder": placeholder,
        "K": camera_K.tolist(), "dist_coeffs": distortion.tolist(),
        "calibration_flags": ["CALIB_FIX_K3"],
        "rms_reprojection_px": float(result["rms"]),
        "mean_reprojection_error_px": float(result["mean_reprojection_error_px"]),
        "per_view_rms_px": view_errors,
        "sampled_frame_indices": result["sampled_frame_indices"],
        "stats": result["stats"],
    }
    print(f"{label}: {len(view_errors)} views, {result['image_size']}, "
          f"RMS {result['rms']:.3f} px")
    print(camera_K)
    return record



def main() -> None:
    """Choose one-image demo or independent two-video intrinsic calibration."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)

    image = modes.add_parser("image", help="Constrained one-image demonstration")
    image.add_argument("--image", type=Path, required=True)
    image.add_argument("--out", type=Path, required=True)
    image.add_argument("--cols", type=int, default=6)
    image.add_argument("--rows", type=int, default=3)
    image.add_argument("--square-size-cm", type=float, default=2.0)
    image.add_argument("--initial-focal-px", type=float, default=4000.0)
    image.add_argument("--measured-size", action="store_true")

    pair = modes.add_parser("two-videos", help="Calibrate each camera from board video")
    pair.add_argument("--camera1-video", type=Path, required=True)
    pair.add_argument("--camera2-video", type=Path, required=True)
    pair.add_argument("--out", type=Path, required=True)
    pair.add_argument("--square-size-cm", type=float, default=2.0)
    pair.add_argument("--measured-size", action="store_true")
    pair.add_argument("--frame-step", type=int, default=10)
    pair.add_argument("--max-samples", type=int, default=30)
    args = parser.parse_args()

    if args.mode == "image":
        # calibrate_image returns K: (3, 3) in the image's native pixels.
        calibrate_image(args.image, args.out, (args.cols, args.rows),
                        args.square_size_cm, args.initial_focal_px,
                        not args.measured_size)
        return

    # Each run saves its camera_K.npy (3, 3) and distortion coefficients (D,).
    records = [
        run_one("camera1", args.camera1_video, args.out, args.square_size_cm,
                not args.measured_size, args.frame_step, args.max_samples),
        run_one("camera2", args.camera2_video, args.out, args.square_size_cm,
                not args.measured_size, args.frame_step, args.max_samples),
    ]
    (args.out / "calibration_summary.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
