import cv2
import numpy as np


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


# --- Example usage ---
if __name__ == "__main__":
    INNER_CORNERS = (6, 3)
    SQUARE_SIZE_CM = 2.0  # Placeholder until the square pitch is measured.
    video_path = "../data/camera1_checkerboard.mov"

    results = calibrate_from_video(
        video_path=video_path,
        pattern_size=INNER_CORNERS,
        square_size=SQUARE_SIZE_CM,
        frame_step=10,
        max_samples=30,
        min_laplacian_var=80.0,
        min_mean_shift_px=15.0,
    )

    print("Stats:", results["stats"])
    print(f"OpenCV RMS: {results['rms']:.4f} px")
    print(f"Mean reprojection error: {results['mean_reprojection_error_px']:.4f} px")
    print("Camera matrix K:\n", results["camera_matrix"])
    print("Distortion coeffs:\n", results["dist_coeffs"].ravel())
