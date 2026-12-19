"""Overlay untouched MediaPipe world skeletons from two recordings in shared 3D axes."""

import argparse
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from src.pipeline.multicam_config import OUTPUT_ROOT
from src.registration.scale_normalized_rt import BODY_BONES, CAMERAS
from src.visualization.render_cross_camera_overlay import BODY_EDGES


# Each camera keeps one hue. Lighter lines show the reference recording.
COLORS = {"camera1": ("#93d5df", "#087f9d"),
          "camera2": ("#f0ca88", "#c67917"),
          "camera3": ("#e5add8", "#a83a9e")}


def load_pose(path: Path) -> dict:
    with np.load(path) as loaded:
        return {key: loaded[key] for key in loaded.files}


def visible_world(pose: dict, camera: str, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.asarray(pose[f"{camera}_world_xyz"], dtype=float)
    visibility = np.asarray(pose[f"{camera}_visibility"], dtype=float)
    valid = np.isfinite(xyz).all(axis=2) & (visibility >= threshold)
    return xyz, valid


def median_original_bone_m(xyz: np.ndarray, valid: np.ndarray) -> float:
    """Measure body size from original visible world joints, without placement."""
    lengths = np.stack([np.linalg.norm(xyz[:, first] - xyz[:, second], axis=1)
                        for first, second in BODY_BONES], axis=1)
    usable = np.stack([valid[:, first] & valid[:, second]
                       for first, second in BODY_BONES], axis=1)
    lengths[~usable | ~np.isfinite(lengths) | (lengths <= 0)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        frame_sizes = np.nanmedian(lengths, axis=1)
    finite = frame_sizes[np.isfinite(frame_sizes)]
    if not len(finite):
        raise ValueError("No visible original body bones to measure")
    return float(np.median(finite))


def representative_frame(xyz: np.ndarray, valid: np.ndarray) -> int:
    """Choose an actual frame closest to the jointwise median body pose."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(np.where(valid[:, :, None], xyz, np.nan), axis=0)
    distance = np.linalg.norm(xyz[:, 11:] - median[None, 11:], axis=2)
    body_valid = valid[:, 11:] & np.isfinite(distance)
    counts = body_valid.sum(axis=1)
    average = np.divide(np.where(body_valid, distance, 0).sum(axis=1), counts,
                        out=np.full(len(xyz), np.inf), where=counts >= 12)
    if not np.isfinite(average).any():
        raise ValueError("No frame has enough visible body joints to show")
    return int(np.argmin(average))


def closest_reference_frame(reference_xyz: np.ndarray, reference_valid: np.ndarray,
                            subject_xyz: np.ndarray, subject_valid: np.ndarray,
                            subject_frame: int) -> int:
    """Find a reference pose resembling one J frame without changing coordinates."""
    common = reference_valid[:, 11:] & subject_valid[subject_frame, None, 11:]
    counts = common.sum(axis=1)
    distance = np.linalg.norm(reference_xyz[:, 11:]
                              - subject_xyz[subject_frame, None, 11:], axis=2)
    average = np.divide(np.where(common, distance, 0).sum(axis=1), counts,
                        out=np.full(len(reference_xyz), np.inf), where=counts >= 12)
    if not np.isfinite(average).any():
        raise ValueError("No reference frame shares enough visible body joints with J")
    return int(np.argmin(average))


def draw_skeleton(axis, joints: np.ndarray, valid: np.ndarray,
                  color: str, alpha: float, width: float, style: str) -> None:
    for first, second in BODY_EDGES:
        if valid[first] and valid[second]:
            segment = joints[[first, second]]
            axis.plot(segment[:, 0], segment[:, 2], -segment[:, 1],
                      color=color, alpha=alpha, lw=width, linestyle=style)
    good = valid & np.isfinite(joints).all(axis=1)
    shown = joints[good]
    axis.scatter(shown[:, 0], shown[:, 2], -shown[:, 1],
                 color=color, s=14 if width > 1 else 2,
                 alpha=alpha, depthshade=False)


def plot(reference_path: Path, subject_path: Path, out: Path, summary_path: Path,
         threshold: float = .5) -> dict:
    reference = load_pose(reference_path)
    subject = load_pose(subject_path)
    poses = (("reference", reference), ("J", subject))
    data = {}
    clouds = []
    for camera in CAMERAS:
        data[camera] = {}
        for label, pose in poses:
            xyz, valid = visible_world(pose, camera, threshold)
            if not valid.any():
                raise ValueError(f"No visible world joints in {label} {camera}")
            chosen = representative_frame(xyz, valid)
            data[camera][label] = (xyz, valid, chosen)
            cloud = xyz[valid]
            clouds.append(np.column_stack((cloud[:, 0], cloud[:, 2], -cloud[:, 1])))
        reference_xyz, reference_valid, _ = data[camera]["reference"]
        subject_xyz, subject_valid, subject_frame = data[camera]["J"]
        matched_frame = closest_reference_frame(reference_xyz, reference_valid,
                                                subject_xyz, subject_valid,
                                                subject_frame)
        data[camera]["reference"] = (reference_xyz, reference_valid, matched_frame)
    all_points = np.concatenate(clouds)
    low = all_points.min(axis=0)
    high = all_points.max(axis=0)
    padding = np.maximum(.06 * (high - low), .04)
    low -= padding
    high += padding

    fig = plt.figure(figsize=(18, 7.2), facecolor="#f7f9fa")
    details = {}
    for index, camera in enumerate(CAMERAS, start=1):
        axis = fig.add_subplot(1, 3, index, projection="3d", facecolor="#f7f9fa")
        axis.view_init(elev=16, azim=-70)
        axis.set_xlim(low[0], high[0])
        axis.set_ylim(low[1], high[1])
        axis.set_zlim(low[2], high[2])
        axis.set_box_aspect(high - low, zoom=.86)
        axis.set_xlabel("World X (m)")
        axis.set_ylabel("World Z (m)")
        axis.set_zlabel("−World Y (m)")
        details[camera] = {}
        for recording_index, (label, pose) in enumerate(poses):
            xyz, valid, chosen = data[camera][label]
            color = COLORS[camera][recording_index]
            points = xyz[valid]
            axis.scatter(points[:, 0], points[:, 2], -points[:, 1],
                         s=.45, color=color, alpha=.018, depthshade=False,
                         rasterized=True)
            draw_skeleton(axis, xyz[chosen], valid[chosen], color,
                          .92, 2.4, "--" if recording_index == 0 else "-")
            details[camera][label] = {
                "source_frames": len(pose["frames"]),
                "visible_original_joint_points": int(valid.sum()),
                "displayed_frame": int(pose["frames"][chosen]),
                "frame_selection": ("closest unscaled 3D body pose to displayed J frame"
                                    if label == "reference" else
                                    "nearest to J's median 3D body pose"),
                "median_major_bone_m": median_original_bone_m(xyz, valid)}
        axis.set_title(f"Camera {index}\n"
                       f"RT {details[camera]['reference']['median_major_bone_m']:.3f} m · "
                       f"J {details[camera]['J']['median_major_bone_m']:.3f} m",
                       fontsize=12, pad=13)
    fig.suptitle("Original MediaPipe world skeletons · reference recording vs J",
                 fontsize=17, y=.98)
    fig.legend(handles=(Line2D([0], [0], color="#777", lw=2.4, linestyle="--",
                               label="Reference: closest raw pose to J (light dashed)"),
                        Line2D([0], [0], color="#333", lw=2.4,
                               label="J: representative raw pose (dark solid)")),
               loc="lower center", ncol=2, bbox_to_anchor=(.5, .065), frameon=False)
    fig.text(.5, .025,
             "Faint points: all visible original joints across all frames. "
             "Bold lines: one J frame and its closest reference pose. "
             "Shared axes; no scaling, rotation, or translation applied.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=.01, right=.99, top=.86, bottom=.16, wspace=.02)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    summary = {"reference_pose": str(reference_path), "subject_pose": str(subject_path),
               "plot": str(out), "visibility_threshold_for_display": threshold,
               "coordinates": "original MediaPipe hip-centered world_xyz (metres)",
               "coordinate_changes": "none",
               "camera_panels_use_shared_axis_limits": True,
               "axis_low_x_z_minus_y_m": low.tolist(),
               "axis_high_x_z_minus_y_m": high.tolist(),
               "cameras": details,
               "interpretation_limit": "Representative frames may show different poses; world axes are MediaPipe estimates, not camera extrinsics."}
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path,
                        default=OUTPUT_ROOT / "placement_comparison/translation_only/poses/rt.npz")
    parser.add_argument("--subject", type=Path, default=OUTPUT_ROOT / "poses/J.npz")
    parser.add_argument("--out", type=Path,
                        default=OUTPUT_ROOT / "plots/skeletons/J/3d_original_world_rt_vs_j_overlay.png")
    parser.add_argument("--summary", type=Path,
                        default=OUTPUT_ROOT / "samples/J/camera_matched_rt/raw_world_skeleton_comparison.json")
    parser.add_argument("--visibility", type=float, default=.5)
    args = parser.parse_args()
    print(json.dumps(plot(args.reference, args.subject, args.out,
                          args.summary, args.visibility), indent=2), flush=True)


if __name__ == "__main__":
    main()
