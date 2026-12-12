"""Compare saved stereo and independent-3D body-joint pixel errors."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pose.project_independent_skeletons import load_intrinsics, project


PROJECT = Path(__file__).resolve().parents[2]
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


def self_reprojection_errors(source: Path, calibration: Path,
                             camera2_recording: Path,
                             camera2_calibration_width: int = 1214) -> dict:
    """Measure own-view PnP consistency for cached (F, 33, 3) poses.

    The result has one (F, 33) pixel-error array per camera. These are
    distances to the same MediaPipe 2D joints used to place the 3D pose.
    """
    capture = cv2.VideoCapture(str(camera2_recording))
    camera2_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    capture.release()
    if camera2_width <= 0:
        raise ValueError(f"Cannot read camera 2 width: {camera2_recording}")
    matrices, distortion = load_intrinsics(
        calibration, camera2_calibration_width, camera2_width)
    with np.load(source) as data:
        frames = data["frames"].astype(int)
        xyz = {camera: data[f"{camera}_xyz"].copy() for camera in CAMERAS}
        observed = {camera: data[f"{camera}_uv"].copy() for camera in CAMERAS}
        saved_valid = {camera: data[f"{camera}_valid"].copy() for camera in CAMERAS}
    errors = {}
    for camera in CAMERAS:
        if xyz[camera].shape != (len(frames), 33, 3):
            raise ValueError(f"Expected 33 MediaPipe joints in {source}")
        error = np.full((len(frames), 33), np.nan)
        for index in range(len(frames)):
            projected = project(xyz[camera][index], matrices[camera], distortion[camera])
            valid = (saved_valid[camera][index]
                     & np.isfinite(observed[camera][index]).all(axis=1)
                     & np.isfinite(projected).all(axis=1))
            error[index, valid] = np.linalg.norm(
                projected[valid] - observed[camera][index, valid], axis=1)
        errors[camera] = error
    return {"frames": frames, "errors": errors,
            "definition": "Same-camera MediaPipe world pose -> body/face PnP -> camera 3D -> original 2D detections"}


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
                color: str, linestyle: str = "-") -> float:
    finite = np.isfinite(errors)
    overall = float(np.sqrt(np.mean(errors[finite] ** 2)))
    frame_count = finite.sum(axis=1)
    per_frame = np.full(len(errors), np.nan)
    np.divide(np.nansum(errors ** 2, axis=1), frame_count,
              out=per_frame, where=frame_count > 0)
    axis.plot(time_s, np.sqrt(per_frame), color=color, linestyle=linestyle,
              linewidth=1.1,
              alpha=0.84, label=f"{label} ({overall:.1f} px)")
    return overall


def mask_intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def detect_depth_motion(stereo_path: Path, fps: float,
                        sigma_s: float = 0.25,
                        min_axial_body_lengths_s: float = 0.25,
                        min_joints: int = 3,
                        max_gap_s: float = 0.20,
                        min_duration_s: float = 0.33) -> dict:
    """Mark coordinated body motion toward/away from each camera's optical axis."""
    with np.load(stereo_path) as data:
        positions = {camera: data[f"{camera}_xyz"][:, 5:17].copy()
                     for camera in CAMERAS}
        valid = data["valid"][:, 5:17].copy()
    sigma_frames = sigma_s * fps
    radius = int(np.ceil(4 * sigma_frames))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma_frames) ** 2)
    kernel /= kernel.sum()
    results = {}
    for camera in CAMERAS:
        xyz = positions[camera]
        shoulders = np.nanmean(xyz[:, [0, 1]], axis=1)
        hips = np.nanmean(xyz[:, [6, 7]], axis=1)
        torso_length = float(np.nanmedian(np.linalg.norm(shoulders - hips, axis=1)))
        if not np.isfinite(torso_length) or torso_length <= 0:
            raise ValueError(f"Cannot estimate torso length for {camera}")
        smoothed = np.full_like(xyz, np.nan)
        for joint in range(xyz.shape[1]):
            for coordinate in range(3):
                values = xyz[:, joint, coordinate]
                observed = valid[:, joint] & np.isfinite(values)
                if observed.sum() < 2:
                    continue
                filled = np.interp(np.arange(len(values)),
                                   np.flatnonzero(observed), values[observed])
                smoothed[:, joint, coordinate] = np.convolve(
                    np.pad(filled, (radius, radius), mode="edge"),
                    kernel, mode="valid")
        velocity = np.gradient(smoothed, 1 / fps, axis=0)
        axial = np.abs(velocity[:, :, 2])
        transverse = np.linalg.norm(velocity[:, :, :2], axis=2)
        moving_joint = (valid & (axial >= min_axial_body_lengths_s * torso_length)
                        & (axial >= transverse))
        raw = moving_joint.sum(axis=1) >= min_joints
        spans = mask_intervals(raw)
        merged = []
        max_gap_frames = round(max_gap_s * fps)
        for start, stop in spans:
            if merged and start - merged[-1][1] <= max_gap_frames:
                merged[-1] = (merged[-1][0], stop)
            else:
                merged.append((start, stop))
        minimum_frames = int(np.ceil(min_duration_s * fps))
        kept = [(start, stop) for start, stop in merged
                if stop - start >= minimum_frames]
        mask = np.zeros(len(xyz), dtype=bool)
        for start, stop in kept:
            mask[start:stop] = True
        results[camera] = {
            "mask": mask,
            "intervals": kept,
            "torso_length_placeholder_m": torso_length,
            "axial_speed_threshold_placeholder_m_s": min_axial_body_lengths_s * torso_length,
        }
    results["settings"] = {
        "source": str(stereo_path),
        "definition": "At least 3 COCO body joints move along camera Z at >=0.25 torso lengths/s with |Z velocity| >= XY velocity; smooth 0.25 s, join gaps <=0.20 s, keep intervals >=0.33 s",
        "sigma_s": sigma_s,
        "min_axial_body_lengths_s": min_axial_body_lengths_s,
        "min_joints": min_joints,
        "max_gap_s": max_gap_s,
        "min_duration_s": min_duration_s,
    }
    return results


def split_rms(errors: np.ndarray, depth_mask: np.ndarray) -> dict:
    result = {}
    for key, frame_mask in (("depth_motion", depth_mask),
                            ("other_frames", ~depth_mask)):
        selected = errors[frame_mask]
        finite = selected[np.isfinite(selected)]
        result[key] = {
            "frames": int(frame_mask.sum()),
            "joint_observations": int(len(finite)),
            "rms_px": float(np.sqrt(np.mean(finite ** 2))) if len(finite) else None,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=PROJECT / "outputs")
    parser.add_argument("--recording", type=Path,
                        default=PROJECT / "assets/recordings/camera1.mov")
    parser.add_argument("--camera2-recording", type=Path,
                        default=PROJECT / "assets/recordings/camera2.mov")
    parser.add_argument("--calibration", type=Path,
                        default=PROJECT / "outputs/video_camera_calibration")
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
    depth_motion = (detect_depth_motion(args.stereo / "all_frames_joints.npz", fps)
                    if stereo_available else None)
    offset = 1 if stereo_available else 0
    time_s = reference_frames / fps
    fig, axes = plt.subplots(2 + offset, 2, figsize=(16, 9 + 4 * offset),
                             sharex=True, sharey=True)
    summary = {"fps": fps, "frames": len(reference_frames),
               "error_definition": "RMS 2D pixel distance to detected body joints; stereo uses 12 COCO joints, independent 3D uses 22 MediaPipe joints",
               "groups": {}}
    if stereo_available:
        summary["depth_motion"] = {"settings": depth_motion["settings"]}
        for camera in CAMERAS:
            motion = depth_motion[camera]
            summary["depth_motion"][camera] = {
                "frames": int(motion["mask"].sum()),
                "fraction_of_frames": float(motion["mask"].mean()),
                "torso_length_placeholder_m": motion["torso_length_placeholder_m"],
                "axial_speed_threshold_placeholder_m_s": motion["axial_speed_threshold_placeholder_m_s"],
                "intervals": [{"first_frame": int(start), "last_frame": int(stop - 1),
                               "start_s": start / fps, "end_s": stop / fps}
                              for start, stop in motion["intervals"]],
            }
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
                "error_by_depth_motion": {
                    camera: split_rms(run["errors"][camera], depth_motion[camera]["mask"])
                    for camera in CAMERAS
                },
            }
        for col, camera in enumerate(CAMERAS):
            axis = axes[0, col]
            axis.set_title(f"{'Yu' if camera == 'camera1' else 'Karla'} • stereo triangulation (COCO body)")
            axis.set_ylabel("Body-joint reprojection RMS (px)")
            axis.grid(alpha=0.25)
        summary["mediapipe_self_reprojection"] = {}
        for policy, relative_path, color, style in (
            ("face PnP", "independent_3d_fit/cross_camera_joints.npz", "#7c3aed", "--"),
            ("body PnP", "independent_3d_fit_no_face/cross_camera_joints.npz", "#0f766e", ":"),
        ):
            source = args.outputs / relative_path
            if not source.exists():
                continue
            run = self_reprojection_errors(source, args.calibration,
                                           args.camera2_recording)
            if not np.array_equal(run["frames"], reference_frames):
                raise ValueError(f"MediaPipe self-projection frames differ: {source}")
            camera_rms = {}
            for col, camera in enumerate(CAMERAS):
                body_errors = run["errors"][camera][:, 11:33]
                camera_rms[camera] = plot_errors(
                    axes[0, col], time_s, body_errors,
                    f"MediaPipe 3D → own 2D ({policy})", color, style,
                )
            summary["mediapipe_self_reprojection"][policy] = {
                "source": relative_path, "rms_px": camera_rms,
                "definition": run["definition"],
                "joint_set": "MediaPipe body joints 11-32",
            }
        for col in range(2):
            axes[0, col].legend(loc="upper right", fontsize=8, framealpha=0.9)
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
            if depth_motion is not None:
                summary["groups"][group_name][label]["error_by_depth_motion"] = {
                    camera: split_rms(run["errors"][camera], depth_motion[camera]["mask"])
                    for camera in CAMERAS
                }
        for row, camera in enumerate(CAMERAS):
            axis = axes[row + offset, col]
            axis.set_title(f"{camera} • {group_name}", fontsize=12)
            axis.set_ylabel("Body-joint reprojection RMS (px)")
            axis.grid(alpha=0.25)
            axis.legend(loc="upper right", fontsize=8, framealpha=0.9)
        axes[1 + offset, col].set_xlabel("Time (s)")

    highest = max(float(np.nanmax(line.get_ydata()))
                  for axis in axes.flat for line in axis.lines)
    upper = float(50 * np.ceil(highest / 50))
    for axis in axes.flat:
        axis.set_ylim(0, upper)
    summary["unified_plot_y_limits_px"] = [0, upper]
    fig.suptitle(f"Cross-camera alignment error across {len(reference_frames)} paired frames",
                 fontsize=16)
    fig.text(0.5, 0.015,
             "Shared pixel-error scale. Top-row MediaPipe lines are same-camera 3D→2D fits; stereo uses COCO joints, MediaPipe uses its own joints.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170)
    plt.close(fig)
    summary_path = args.out.with_name("unified_alignment_error_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if depth_motion is not None:
        table_path = args.out.with_name("unified_depth_motion_error_table.csv")
        with table_path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("family", "method", "camera", "all_rms_px",
                             "depth_motion_rms_px", "other_frames_rms_px",
                             "depth_motion_frames", "other_frames",
                             "depth_motion_joint_observations",
                             "other_joint_observations"))
            families = (("stereo_triangulation", summary["stereo_triangulation"]),
                        *summary["groups"].items())
            for family, methods in families:
                for method, result in methods.items():
                    for camera in CAMERAS:
                        depth = result["error_by_depth_motion"][camera]["depth_motion"]
                        other = result["error_by_depth_motion"][camera]["other_frames"]
                        writer.writerow((family, method, camera,
                                         result["rms_px"][camera],
                                         depth["rms_px"], other["rms_px"],
                                         depth["frames"], other["frames"],
                                         depth["joint_observations"],
                                         other["joint_observations"]))
        mask_path = args.out.with_name("unified_depth_motion_masks.npz")
        np.savez_compressed(mask_path, frames=reference_frames,
                            camera1_depth_motion=depth_motion["camera1"]["mask"],
                            camera2_depth_motion=depth_motion["camera2"]["mask"])
        print(f"Saved {table_path}")
        print(f"Saved {mask_path}")
    print(f"Saved {args.out}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
