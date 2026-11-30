"""Compare saved stereo and independent-3D body-joint pixel errors."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
CAMERAS = ("camera1", "camera2")
METHODS = (
    ("RANSAC", "independent_3d_fit/cross_camera_joints.npz", "#6b7280"),
    ("ICP", "independent_3d_icp/cross_camera_joints_icp.npz", "#2563eb"),
    ("ICP + framewise scale", "independent_3d_icp_per_frame_scale/cross_camera_joints_icp.npz", "#d97706"),
    ("Gaussian + joint offsets", "body_only_gaussian_alignment/body_alignment_joints.npz", "#059669"),
)
BODY_ONLY_METHODS = (
    ("RANSAC", "independent_3d_fit_no_face/cross_camera_joints.npz", "#6b7280"),
    ("ICP", "body_only_icp_pnp_no_face/cross_camera_joints_icp.npz", "#2563eb"),
    ("ICP + framewise scale", "body_only_scaled_icp_pnp_no_face/cross_camera_joints_icp.npz", "#d97706"),
    ("Gaussian + joint offsets", "body_only_gaussian_pnp_no_face/body_alignment_joints.npz", "#059669"),
)
STEREO_METHODS = (
    ("Stereo triangulation", "all_frames_joints.npz", "#6b7280"),
    ("Translation RANSAC", "ransac_translation_joints.npz", "#2563eb"),
    ("3-frame mean + RANSAC", "temporal_mean3_joints.npz", "#d97706"),
)


def read_run(path: Path) -> dict:
    with np.load(path) as data:
        frames = data["frames"].astype(int)
        errors = {camera: data[f"{camera}_error_px"][:, 11:33].copy()
                  for camera in CAMERAS}
    if any(values.shape != (len(frames), 22) for values in errors.values()):
        raise ValueError(f"Expected 22 body joints per frame: {path}")
    return {"frames": frames, "errors": errors}


def read_stereo_run(path: Path) -> dict:
    with np.load(path) as data:
        errors = {camera: data[f"{camera}_error"][:, 5:17].copy()
                  for camera in CAMERAS}
    frames = np.arange(len(errors["camera1"]))
    if any(values.shape != (len(frames), 12) for values in errors.values()):
        raise ValueError(f"Expected 12 COCO body joints per frame: {path}")
    return {"frames": frames, "errors": errors}


def plot_errors(axis, time_s: np.ndarray, errors: np.ndarray, label: str,
                color: str) -> float:
    finite = np.isfinite(errors)
    overall = float(np.sqrt(np.mean(errors[finite] ** 2)))
    frame_count = finite.sum(axis=1)
    per_frame = np.full(len(errors), np.nan)
    np.divide(np.nansum(errors ** 2, axis=1), frame_count,
              out=per_frame, where=frame_count > 0)
    axis.plot(time_s, np.sqrt(per_frame), color=color, linewidth=1.1,
              alpha=0.84, label=f"{label} ({overall:.1f} px)")
    return overall


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=PROJECT / "outputs")
    parser.add_argument("--recording", type=Path,
                        default=PROJECT / "assets/recordings/camera1.mov")
    parser.add_argument("--stereo", type=Path,
                        default=PROJECT.parent / "final_proj/outputs/all_frames_stereo",
                        help="Earlier Keypoint R-CNN stereo results; omit the row if absent")
    parser.add_argument("--out", type=Path,
                        default=PROJECT / "outputs/unified_alignment_error_over_time.png")
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(args.recording))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Cannot read recording FPS: {args.recording}")

    groups = (("Face included in per-camera PnP", METHODS),
              ("Face excluded from per-camera PnP", BODY_ONLY_METHODS))
    loaded = {}
    reference_frames = None
    reference_masks = None
    for group_name, methods in groups:
        for label, relative_path, color in methods:
            path = args.outputs / relative_path
            run = read_run(path)
            if reference_frames is None:
                reference_frames = run["frames"]
                reference_masks = {camera: np.isfinite(run["errors"][camera])
                                   for camera in CAMERAS}
            if not np.array_equal(run["frames"], reference_frames):
                raise ValueError(f"Frame indices differ: {path}")
            for camera in CAMERAS:
                if not np.array_equal(np.isfinite(run["errors"][camera]),
                                      reference_masks[camera]):
                    raise ValueError(f"Valid body-joint masks differ: {path}, {camera}")
            loaded[(group_name, label)] = (run, color, relative_path)

    stereo_available = all((args.stereo / relative_path).exists()
                           for _, relative_path, _ in STEREO_METHODS)
    offset = 1 if stereo_available else 0
    time_s = reference_frames / fps
    fig, axes = plt.subplots(2 + offset, 2, figsize=(16, 9 + 4 * offset),
                             sharex=True, sharey="row")
    summary = {"fps": fps, "frames": len(reference_frames),
               "error_definition": "RMS 2D pixel distance to detected body joints; stereo uses 12 COCO joints, independent 3D uses 22 MediaPipe joints",
               "groups": {}}
    if stereo_available:
        summary["stereo_triangulation"] = {}
        stereo_masks = None
        for label, relative_path, color in STEREO_METHODS:
            path = args.stereo / relative_path
            run = read_stereo_run(path)
            if not np.array_equal(run["frames"], reference_frames):
                raise ValueError(f"Stereo frame indices differ: {path}")
            masks = {camera: np.isfinite(run["errors"][camera])
                     for camera in CAMERAS}
            if stereo_masks is None:
                stereo_masks = masks
            elif any(not np.array_equal(masks[camera], stereo_masks[camera])
                     for camera in CAMERAS):
                raise ValueError(f"Stereo valid body-joint masks differ: {path}")
            camera_rms = {}
            for col, camera in enumerate(CAMERAS):
                camera_rms[camera] = plot_errors(axes[0, col], time_s,
                                                 run["errors"][camera], label, color)
            summary["stereo_triangulation"][label] = {
                "file": str(path), "rms_px": camera_rms,
                "combined_rms_px": float(np.sqrt(np.mean(
                    [camera_rms[camera] ** 2 for camera in CAMERAS]))),
            }
        for col, camera in enumerate(CAMERAS):
            axis = axes[0, col]
            axis.set_title(f"{'Yu' if camera == 'camera1' else 'Karla'} • stereo triangulation (COCO body)")
            axis.set_ylabel("Body-joint reprojection RMS (px)")
            axis.grid(alpha=0.25)
            axis.legend(loc="upper right", fontsize=8, framealpha=0.9)
    for col, (group_name, methods) in enumerate(groups):
        summary["groups"][group_name] = {}
        for label, relative_path, _ in methods:
            run, color, _ = loaded[(group_name, label)]
            camera_rms = {}
            for row, camera in enumerate(CAMERAS):
                errors = run["errors"][camera]
                overall = plot_errors(axes[row + offset, col], time_s,
                                      errors, label, color)
                camera_rms[camera] = overall
            summary["groups"][group_name][label] = {
                "file": relative_path,
                "rms_px": camera_rms,
                "combined_rms_px": float(np.sqrt(np.mean(
                    [camera_rms[camera] ** 2 for camera in CAMERAS]))),
            }
        for row, camera in enumerate(CAMERAS):
            axis = axes[row + offset, col]
            axis.set_title(f"{camera} • {group_name}", fontsize=12)
            axis.set_ylabel("Body-joint reprojection RMS (px)")
            axis.grid(alpha=0.25)
            axis.legend(loc="upper right", fontsize=8, framealpha=0.9)
        axes[1 + offset, col].set_xlabel("Time (s)")

    fig.suptitle("Cross-camera alignment error across 765 paired frames", fontsize=16)
    fig.text(0.5, 0.015,
             "Compare within each row: stereo uses COCO body joints; independent 3D uses MediaPipe body joints. PnP columns differ by face inclusion.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170)
    plt.close(fig)
    summary_path = args.out.with_name("unified_alignment_error_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {args.out}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
