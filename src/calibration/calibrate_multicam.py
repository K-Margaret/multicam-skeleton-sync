"""Calibrate three cameras from the configured checkerboard videos."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.calibration.camera_calibration import calibrate_from_video
from src.pipeline.multicam_config import (CAMERAS, LAYOUT, OUTPUT_ROOT, RECORDINGS,
                             VIDEO_MANIFEST, calibration_video_paths)


def calibrate_one(video: Path, label: str, out: Path, *,
                  pattern: tuple[int, int], square_size_cm: float,
                  frame_step: int, max_samples: int, blur_threshold: float,
                  min_shift_px: float) -> dict:
    result = calibrate_from_video(
        str(video), pattern, square_size=square_size_cm,
        frame_step=frame_step, max_samples=max_samples,
        min_laplacian_var=blur_threshold, min_mean_shift_px=min_shift_px,
        calibration_flags=cv2.CALIB_FIX_K3)
    matrix = result["camera_matrix"]
    distortion = result["dist_coeffs"].ravel()
    if not np.isfinite(matrix).all() or not np.isfinite(distortion).all():
        raise ValueError(f"Non-finite calibration for {label}")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{label}_K.npy", matrix)
    np.save(out / f"{label}_dist.npy", distortion)
    return {"video": str(video), "image_size": list(result["image_size"]),
            "K": matrix.tolist(), "distortion": distortion.tolist(),
            "rms_px": float(result["rms"]),
            "mean_reprojection_error_px": float(result["mean_reprojection_error_px"]),
            "accepted_frames": result["sampled_frame_indices"],
            "sample_stats": result["stats"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path,
                        help="Calibration video directory (recording02 naming)")
    parser.add_argument("--layout", choices=("recording02", "camera_directories", "manifest"),
                        default=LAYOUT)
    parser.add_argument("--recordings", type=Path, default=RECORDINGS)
    parser.add_argument("--video-manifest", type=Path,
                        default=Path(VIDEO_MANIFEST) if VIDEO_MANIFEST else None)
    for camera in CAMERAS:
        parser.add_argument(f"--{camera}-video", type=Path)
    parser.add_argument("--out", type=Path, default=OUTPUT_ROOT / "calibration")
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--square-size-cm", type=float, default=2.,
                        help="Only board translation scale depends on this value; K does not")
    parser.add_argument("--frame-step", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument("--blur-threshold", type=float, default=0.,
                        help="Older 80 threshold rejects nearly all frames of these HEVC clips")
    parser.add_argument("--min-shift-px", type=float, default=15.)
    args = parser.parse_args()
    explicit = {camera: getattr(args, f"{camera}_video") for camera in CAMERAS}
    if any(path is not None for path in explicit.values()):
        if not all(path is not None for path in explicit.values()):
            parser.error("Specify all three --cameraN-video paths together")
        paths = explicit
    elif args.videos is not None:
        patterns = ("*A001*", "*A002*", "*Chanyunocamera001*")
        matches = {camera: list(args.videos.glob(pattern))
                   for camera, pattern in zip(CAMERAS, patterns)}
        if any(len(found) != 1 for found in matches.values()):
            parser.error("--videos must contain one match for each recording02 camera")
        paths = {camera: found[0] for camera, found in matches.items()}
    else:
        paths = calibration_video_paths(layout=args.layout,
                                        recordings=args.recordings,
                                        manifest=args.video_manifest)
    summary = {"camera_mapping": {camera: str(path) for camera, path in paths.items()},
               "pattern_inner_corners": [args.cols, args.rows],
               "square_size_cm_placeholder": args.square_size_cm,
               "settings": {"frame_step": args.frame_step,
                            "max_samples": args.max_samples,
                            "blur_threshold": args.blur_threshold,
                            "min_shift_px": args.min_shift_px}, "cameras": {}}
    for label, video in paths.items():
        print(f"Calibrating {label} from {video.name}", flush=True)
        summary["cameras"][label] = calibrate_one(
            video, label, args.out, pattern=(args.cols, args.rows),
            square_size_cm=args.square_size_cm, frame_step=args.frame_step,
            max_samples=args.max_samples, blur_threshold=args.blur_threshold,
            min_shift_px=args.min_shift_px)
        print(f"{label}: {summary['cameras'][label]['rms_px']:.3f} px RMS, "
              f"{len(summary['cameras'][label]['accepted_frames'])} views", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(args.out), **summary}, indent=2))


if __name__ == "__main__":
    main()
