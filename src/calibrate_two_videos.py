"""Calibrate the two checkerboard videos and save camera-named NumPy arrays.

Square pitch defaults to an unmeasured 2 cm placeholder. K uses each video's
native pixel coordinates; use the saved distortion vector alongside K.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from camera_calibration import calibrate_from_video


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
    """Run both calibrations and write camera arrays plus a JSON audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera1-video", type=Path, required=True)
    parser.add_argument("--camera2-video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--square-size-cm", type=float, default=2.0)
    parser.add_argument("--measured-size", action="store_true")
    parser.add_argument("--frame-step", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=30)
    args = parser.parse_args()
    records = [
        run_one("camera1", args.camera1_video, args.out, args.square_size_cm,
                not args.measured_size, args.frame_step, args.max_samples),
        run_one("camera2", args.camera2_video, args.out, args.square_size_cm,
                not args.measured_size, args.frame_step, args.max_samples),
    ]
    (args.out / "calibration_summary.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
