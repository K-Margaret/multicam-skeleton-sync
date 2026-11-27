"""One-image checkerboard demo using this repository's calibration helpers.

The repository's full calibrate_from_video routine requires at least ten
distinct views. A single photo cannot identify a general intrinsic matrix.
This demo fixes the principal point to the image center, fx=fy, skew=0, and
all lens distortion to zero, then fits one focal length and the board pose.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from camera_calibration import (
    compute_mean_reprojection_error,
    create_object_points,
    detect_chessboard_corners,
)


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


def main() -> None:
    """Parse one-image demonstration arguments and return K to the caller."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--square-size-cm", type=float, default=2.0)
    parser.add_argument("--initial-focal-px", type=float, default=4000.0)
    parser.add_argument("--measured-size", action="store_true")
    args = parser.parse_args()
    calibrate_image(args.image, args.out, (args.cols, args.rows),
                    args.square_size_cm, args.initial_focal_px, not args.measured_size)


if __name__ == "__main__":
    main()
