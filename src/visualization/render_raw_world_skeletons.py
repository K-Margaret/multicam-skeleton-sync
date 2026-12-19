"""Animate two recordings' original or translated MediaPipe 3D skeletons."""

import argparse
import json
from pathlib import Path
import shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import proj3d
import numpy as np

from src.pipeline.multicam_config import OUTPUT_ROOT
from src.registration.scale_normalized_rt import CAMERAS
from src.visualization.plot_raw_world_skeletons import (
    COLORS, load_pose, visible_world)
from src.visualization.render_cross_camera_overlay import BODY_EDGES, open_encoder


# In camera-space comparisons, color identifies the recording in every panel.
CAMERA_SPACE_COLORS = {"reference": "#d55e00", "J": "#087fba"}


def visible_coordinates(pose: dict, camera: str, threshold: float,
                        space: str) -> tuple[np.ndarray, np.ndarray]:
    if space == "world":
        return visible_world(pose, camera, threshold)
    xyz = np.asarray(pose[f"{camera}_camera_xyz"], dtype=float)
    world = np.asarray(pose[f"{camera}_world_xyz"], dtype=float)
    visibility = np.asarray(pose[f"{camera}_visibility"], dtype=float)
    valid = (np.isfinite(xyz).all(axis=2) & (xyz[:, :, 2] > 0)
             & np.isfinite(world).all(axis=2) & (visibility >= threshold))
    # This view is specifically for the translation-only pose-placement cache.
    for frame in np.flatnonzero(valid.any(axis=1)):
        offsets = xyz[frame, valid[frame]] - world[frame, valid[frame]]
        center = np.median(offsets, axis=0)
        if np.max(np.linalg.norm(offsets - center, axis=1)) > 1e-4:
            raise ValueError(f"{camera} frame {frame} was not placed by T only")
    return xyz, valid


def shared_limits(data: dict) -> tuple[np.ndarray, np.ndarray]:
    clouds = []
    for camera in CAMERAS:
        for label in ("reference", "J"):
            xyz, valid = data[camera][label]
            points = xyz[valid]
            clouds.append(np.column_stack((points[:, 0], points[:, 2], -points[:, 1])))
    all_points = np.concatenate(clouds)
    low, high = all_points.min(axis=0), all_points.max(axis=0)
    padding = np.maximum(.06 * (high - low), .04)
    return low - padding, high + padding


def make_background(low: np.ndarray, high: np.ndarray, space: str):
    fig = plt.figure(figsize=(15, 5.6), dpi=100, facecolor="#f7f9fa")
    axes = []
    for index in range(1, 4):
        ax = fig.add_subplot(1, 3, index, projection="3d", facecolor="#f7f9fa")
        ax.view_init(elev=16, azim=-70)
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        ax.set_zlim(low[2], high[2])
        ax.set_box_aspect(high - low, zoom=.88)
        label = "Camera" if space == "camera" else "World"
        ax.set_xlabel(f"{label} X (m)", labelpad=5)
        ax.set_ylabel(f"{label} Z (m)", labelpad=5)
        ax.set_zlabel(f"−{label} Y (m)", labelpad=5)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(4))
        ax.set_title(f"Camera {index}", fontsize=13, pad=8)
        axes.append(ax)
    title = ("Camera-space MediaPipe 3D after T · K RT-fitting video vs J"
             if space == "camera" else
             "Original MediaPipe 3D skeletons · fitting recording vs J")
    fig.suptitle(title, fontsize=16, y=.98)
    if space == "camera":
        handles = (Line2D([0], [0], color=CAMERA_SPACE_COLORS["reference"], lw=3,
                          label="K RT-fitting video · orange solid"),
                   Line2D([0], [0], color=CAMERA_SPACE_COLORS["J"], lw=3,
                          label="J video · blue solid"))
    else:
        handles = (Line2D([0], [0], color="#777", lw=2.5, linestyle="--",
                          label="Fitting recording · light dashed"),
                   Line2D([0], [0], color="#333", lw=2.5,
                          label="J · dark solid"))
    fig.legend(handles=handles,
        loc="lower center", ncol=2, bbox_to_anchor=(.5, .015), frameon=False)
    fig.subplots_adjust(left=.01, right=.99, top=.86, bottom=.13, wspace=.02)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    background = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    return fig, axes, background


def project_joints(ax, xyz: np.ndarray, height: int) -> np.ndarray:
    """Use the same fixed Matplotlib 3D view as the background axes."""
    x, y, _ = proj3d.proj_transform(xyz[:, 0], xyz[:, 2], -xyz[:, 1], ax.get_proj())
    pixels = ax.transData.transform(np.column_stack((x, y)))
    pixels[:, 1] = height - pixels[:, 1]
    return pixels


def draw_dashed_line(image: np.ndarray, p1: np.ndarray, p2: np.ndarray,
                     color: tuple[int, int, int], thickness: int = 2) -> None:
    delta = p2 - p1
    distance = float(np.linalg.norm(delta))
    if distance < 1:
        return
    for start in np.arange(0, distance, 10):
        end = min(start + 6, distance)
        first = np.rint(p1 + delta * (start / distance)).astype(int)
        second = np.rint(p1 + delta * (end / distance)).astype(int)
        cv2.line(image, tuple(first), tuple(second), color, thickness, cv2.LINE_AA)


def draw_pose(image: np.ndarray, ax, xyz: np.ndarray, valid: np.ndarray,
              color_hex: str, dashed: bool, line_width: int = 3,
              point_radius: int = 3) -> None:
    if not valid.any():
        return
    pixels = project_joints(ax, xyz, image.shape[0])
    rgb = tuple(int(color_hex[i:i + 2], 16) for i in (1, 3, 5))
    color = (rgb[2], rgb[1], rgb[0])
    for first, second in BODY_EDGES:
        if valid[first] and valid[second] and np.isfinite(pixels[[first, second]]).all():
            if dashed:
                draw_dashed_line(image, pixels[first], pixels[second], color)
            else:
                p1, p2 = np.rint(pixels[[first, second]]).astype(int)
                cv2.line(image, tuple(p1), tuple(p2), color, line_width, cv2.LINE_AA)
    for point in pixels[valid & np.isfinite(pixels).all(axis=1)]:
        cv2.circle(image, tuple(np.rint(point).astype(int)),
                   point_radius, color, -1, cv2.LINE_AA)


def render_frame(background: np.ndarray, axes: list, data: dict,
                 reference_index: int, subject_index: int,
                 reference_frames: np.ndarray, subject_frames: np.ndarray,
                 reference_fps: float, subject_fps: float,
                 progress: float, space: str) -> np.ndarray:
    frame = background.copy()
    for camera, ax in zip(CAMERAS, axes):
        for recording_index, (label, index) in enumerate((("reference", reference_index),
                                                         ("J", subject_index))):
            xyz, valid = data[camera][label]
            if space == "camera":
                draw_pose(frame, ax, xyz[index], valid[index],
                          CAMERA_SPACE_COLORS[label], dashed=False,
                          line_width=5 if label == "reference" else 3,
                          point_radius=4 if label == "reference" else 3)
            else:
                draw_pose(frame, ax, xyz[index], valid[index],
                          COLORS[camera][recording_index], dashed=recording_index == 0)
    footer = np.full((72, frame.shape[1], 3), (247, 249, 250), dtype=np.uint8)
    ref_number = int(reference_frames[reference_index])
    j_number = int(subject_frames[subject_index])
    caption = (f"K RT video: frame {ref_number} / {reference_frames[-1]}"
               f"  ({ref_number/reference_fps:.1f} s)     "
               f"J: frame {j_number} / {subject_frames[-1]}"
               f"  ({j_number/subject_fps:.1f} s)")
    cv2.putText(footer, caption, (25, 30), cv2.FONT_HERSHEY_SIMPLEX,
                .65, (45, 50, 55), 2, cv2.LINE_AA)
    cv2.putText(footer, "Both sequences aligned by progress; frame times are independent.",
                (25, 59), cv2.FONT_HERSHEY_SIMPLEX, .53, (85, 88, 90), 1, cv2.LINE_AA)
    cv2.rectangle(footer, (0, 67), (int(round(progress * (frame.shape[1] - 1))), 71),
                  (150, 100, 50), -1)
    return np.vstack((frame, footer))


def render(reference_path: Path, subject_path: Path, output: Path,
           preview: Path, summary_path: Path, visibility: float = .5,
           stride: int = 1, max_frames: int | None = None,
           space: str = "world") -> dict:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required")
    if stride < 1:
        raise ValueError("stride must be positive")
    if space not in ("world", "camera"):
        raise ValueError(f"Unknown coordinate space: {space}")
    reference = load_pose(reference_path)
    subject = load_pose(subject_path)
    poses = {"reference": reference, "J": subject}
    data = {camera: {label: visible_coordinates(pose, camera, visibility, space)
                     for label, pose in poses.items()} for camera in CAMERAS}
    for camera in CAMERAS:
        for label in poses:
            if not data[camera][label][1].any():
                raise ValueError(f"No visible {space} joints for {camera}, {label}")
    reference_frames = np.asarray(reference["frames"])
    subject_frames = np.asarray(subject["frames"])
    if len(reference_frames) < 2 or len(subject_frames) < 2:
        raise ValueError("Each recording needs at least two frames")
    selected = np.arange(0, len(reference_frames), stride)
    if max_frames is not None:
        selected = selected[:max_frames]
    if len(selected) < 2:
        raise ValueError("Need at least two selected reference frames")
    # Each complete recording advances through its own timeline at the same progress.
    # The source frame numbers in the footer prevent confusion with synchronization.
    progress = selected / (len(reference_frames) - 1)
    matched = np.rint(progress * (len(subject_frames) - 1)).astype(int)
    low, high = shared_limits(data)
    fig, axes, background = make_background(low, high, space)
    reference_fps = float(np.asarray(reference["fps"]))
    subject_fps = float(np.asarray(subject["fps"]))
    fps = reference_fps / stride
    output.parent.mkdir(parents=True, exist_ok=True)
    preview.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    encoder = None
    try:
        for number, (reference_index, subject_index, fraction) in enumerate(
                zip(selected, matched, progress), start=1):
            image = render_frame(background, axes, data, int(reference_index),
                                 int(subject_index), reference_frames, subject_frames,
                                 reference_fps, subject_fps, float(fraction), space)
            if number == 1:
                if image.shape[0] % 2 or image.shape[1] % 2:
                    raise ValueError("H.264 output dimensions must be even")
                if not cv2.imwrite(str(preview), image):
                    raise RuntimeError(f"Cannot save preview: {preview}")
                encoder = open_encoder(output, image.shape[1], image.shape[0], fps)
            encoder.stdin.write(image.tobytes())
            if number % 100 == 0 or number == len(selected):
                print(f"Rendered {number}/{len(selected)} {space} 3D frames", flush=True)
        encoder.stdin.close()
        error = encoder.stderr.read().decode(errors="replace")
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {output}: {error}")
    except Exception:
        if encoder is not None and encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        raise
    finally:
        plt.close(fig)
    summary = {"video": str(output), "preview": str(preview),
               "reference_pose": str(reference_path), "subject_pose": str(subject_path),
               "coordinates": ("translation-only camera_xyz = world_xyz + per-frame T (metres)"
                               if space == "camera" else
                               "original MediaPipe hip-centered world_xyz (metres)"),
               "coordinate_changes": ("T only, no MediaPipe-to-camera rotation"
                                      if space == "camera" else
                                      "none; only 3D view projection for display"),
               "coordinate_space": space,
               "colors_by_recording": (CAMERA_SPACE_COLORS if space == "camera" else None),
               "all_panels_use_shared_axis_limits_covering_both_recordings": True,
               "recordings_aligned_by": "normalized progress, not synchronized time",
               "reference_source_frames": len(reference_frames),
               "subject_source_frames": len(subject_frames),
               "rendered_frames": len(selected), "stride": stride,
               "fps": fps, "resolution": [image.shape[1], image.shape[0]],
               "axis_low_x_z_minus_y_m": low.tolist(),
               "axis_high_x_z_minus_y_m": high.tolist(),
               "visibility_threshold_for_display": visibility}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path,
                        default=OUTPUT_ROOT / "placement_comparison/translation_only/poses/rt.npz")
    parser.add_argument("--subject", type=Path, default=OUTPUT_ROOT / "poses/J.npz")
    parser.add_argument("--space", choices=("world", "camera"), default="world")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--visibility", type=float, default=.5)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    stem = ("3d_camera_xyz_k_rt_vs_j_sequences" if args.space == "camera"
            else "3d_original_world_rt_vs_j_sequences")
    output = args.out or OUTPUT_ROOT / "plots/videos/J" / f"{stem}.mp4"
    preview = args.preview or OUTPUT_ROOT / "plots/skeletons/J" / f"{stem}_preview.png"
    summary = (args.summary or OUTPUT_ROOT / "samples/J/camera_matched_rt"
               / f"{stem}.json")
    print(json.dumps(render(args.reference, args.subject, output,
                            preview, summary, args.visibility,
                            args.stride, args.max_frames, args.space),
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
