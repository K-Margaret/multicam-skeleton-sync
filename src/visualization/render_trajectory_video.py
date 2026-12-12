"""Render synchronized MP4s: growing trajectory | camera 1 | camera 2.

Each output frame uses the same original frame index for its embedding and
both source videos. 3D embeddings use a fixed perspective during playback.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
import numpy as np

from src.visualization.visualize_fused_trajectory import ROOT, TIME_COLORS

PANEL_WIDTH = 640
PANEL_HEIGHT = 540
METHODS = ("pca_2d", "pca_3d", "tsne_2d", "tsne_3d", "umap_2d", "umap_3d")
RECORDINGS = ROOT / "assets/recordings/recording01"


def trajectory_background(coordinates: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Draw static axes and return each embedding point's panel pixel position."""
    dimensions = coordinates.shape[1]
    figure = plt.figure(figsize=(PANEL_WIDTH / 100, PANEL_HEIGHT / 100), dpi=100)
    if dimensions == 3:
        axis = figure.add_axes((.03, .15, .91, .70), projection="3d")
        axis.view_init(elev=25, azim=-60)
        axis.plot(*coordinates.T, color="#bbc4cf", alpha=.48, linewidth=.9)
        for dimension in range(3):
            low, high = np.min(coordinates[:, dimension]), np.max(coordinates[:, dimension])
            padding = max((high - low) * .10, 1e-6)
            (axis.set_xlim, axis.set_ylim, axis.set_zlim)[dimension](
                low - padding, high + padding)
        axis.set_zlabel(f"{name.split('_')[0].upper()} 3", fontsize=9)
    else:
        axis = figure.add_axes((.14, .17, .78, .68))
        axis.plot(*coordinates.T, color="#bbc4cf", alpha=.55, linewidth=.9)
        for dimension in range(2):
            low, high = np.min(coordinates[:, dimension]), np.max(coordinates[:, dimension])
            padding = max((high - low) * .10, 1e-6)
            (axis.set_xlim, axis.set_ylim)[dimension](low - padding, high + padding)
    label = name.split("_")[0].upper()
    axis.set_xlabel(f"{label} 1", fontsize=10)
    axis.set_ylabel(f"{label} 2", fontsize=10)
    axis.set_title(f"{label} {dimensions}D · fused 3D skeleton", fontsize=14, pad=12)
    axis.grid(alpha=.22)
    figure.canvas.draw()
    if dimensions == 3:
        projected = np.array([proj3d.proj_transform(*point, axis.get_proj())[:2]
                              for point in coordinates])
    else:
        projected = coordinates
    pixels = axis.transData.transform(projected)
    pixels[:, 1] = PANEL_HEIGHT - pixels[:, 1]
    pixels = np.rint(pixels).astype(np.int32)
    rgba = np.asarray(figure.canvas.buffer_rgba()).copy()
    plt.close(figure)
    return cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR), pixels


def time_color(progress: float) -> tuple[int, int, int]:
    rgb = TIME_COLORS(progress)[:3]
    return tuple(int(round(channel * 255)) for channel in rgb[::-1])


def draw_time_bar(panel: np.ndarray, progress: float, total_s: float) -> None:
    left, right, top, bottom = 52, PANEL_WIDTH - 52, PANEL_HEIGHT - 41, PANEL_HEIGHT - 29
    for column in range(left, right):
        color = time_color((column - left) / (right - left - 1))
        cv2.line(panel, (column, top), (column, bottom), color, 1)
    position = int(round(left + progress * (right - left)))
    cv2.circle(panel, (position, (top + bottom) // 2), 8, (255, 255, 255), -1,
               cv2.LINE_AA)
    cv2.circle(panel, (position, (top + bottom) // 2), 8, (30, 30, 30), 1,
               cv2.LINE_AA)
    cv2.putText(panel, "0 s", (left, PANEL_HEIGHT - 11), cv2.FONT_HERSHEY_SIMPLEX,
                .42, (55, 55, 55), 1, cv2.LINE_AA)
    cv2.putText(panel, f"{total_s:.1f} s", (right - 55, PANEL_HEIGHT - 11),
                cv2.FONT_HERSHEY_SIMPLEX, .42, (55, 55, 55), 1, cv2.LINE_AA)


def camera_panel(frame: np.ndarray, label: str, frame_number: int,
                 time_s: float) -> np.ndarray:
    """Preserve the full 16:9 raw frame, centered in a 640 × 540 panel."""
    panel = np.full((PANEL_HEIGHT, PANEL_WIDTH, 3), (29, 29, 29), dtype=np.uint8)
    height, width = frame.shape[:2]
    target_height = int(round(height * PANEL_WIDTH / width))
    image = cv2.resize(frame, (PANEL_WIDTH, target_height),
                       interpolation=cv2.INTER_AREA)
    top = (PANEL_HEIGHT - target_height) // 2
    panel[top:top + target_height] = image
    cv2.putText(panel, label, (20, 42), cv2.FONT_HERSHEY_SIMPLEX,
                1.05, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, f"Frame {frame_number}    {time_s:.2f} s",
                (20, PANEL_HEIGHT - 28), cv2.FONT_HERSHEY_SIMPLEX,
                .72, (235, 235, 235), 2, cv2.LINE_AA)
    return panel


def start_encoder(path: Path, fps: float) -> subprocess.Popen:
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
               f"{PANEL_WIDTH * 3}x{PANEL_HEIGHT}", "-r", f"{fps:.8f}",
               "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               "-threads", "2", str(path)]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def render(embeddings: Path, camera1: Path, camera2: Path, out: Path,
           methods: tuple[str, ...], max_frames: int | None = None) -> dict:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required for H.264 MP4 output")
    with np.load(embeddings) as data:
        frames = data["frames"].copy()
        times = data["time_s"].copy()
        coordinates = {name: data[name].copy() for name in methods}
    if (len(frames) < 2 or not np.array_equal(frames, np.arange(len(frames)))
            or len(times) != len(frames) or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0)):
        raise ValueError("Embeddings need consecutive, timed original frames")
    if max_frames is not None:
        if max_frames < 2:
            raise ValueError("--max-frames must be at least 2")
        frames = frames[:max_frames]
        times = times[:max_frames]
        coordinates = {name: value[:len(frames)] for name, value in coordinates.items()}
    fps = 1 / float(np.median(np.diff(times)))
    for name, value in coordinates.items():
        dimensions = 2 if name.endswith("_2d") else 3
        if value.shape != (len(frames), dimensions) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {name} embedding dimensions or coordinates")
    sources = [cv2.VideoCapture(str(camera1)), cv2.VideoCapture(str(camera2))]
    if not all(source.isOpened() for source in sources):
        for source in sources:
            source.release()
        raise FileNotFoundError("Could not open both synchronized raw videos")
    out.mkdir(parents=True, exist_ok=True)
    plots = {name: trajectory_background(value, name)
             for name, value in coordinates.items()}
    trails = {name: background.copy() for name, (background, _) in plots.items()}
    encoders = {name: start_encoder(out / f"{name}_demo.mp4", fps) for name in methods}
    try:
        for index, frame_number in enumerate(frames):
            raw = []
            for source in sources:
                success, image = source.read()
                if not success or int(round(source.get(cv2.CAP_PROP_POS_FRAMES))) != frame_number + 1:
                    raise ValueError(f"Raw video missing synchronized frame {frame_number}")
                raw.append(image)
            video_panels = [camera_panel(raw[0], "CAMERA 1", int(frame_number),
                                         float(times[index])),
                            camera_panel(raw[1], "CAMERA 2", int(frame_number),
                                         float(times[index]))]
            progress = index / (len(frames) - 1)
            color = time_color(progress)
            for name in methods:
                pixels = plots[name][1]
                trail = trails[name]
                if index:
                    cv2.line(trail, tuple(pixels[index - 1]), tuple(pixels[index]),
                             color, 3, cv2.LINE_AA)
                panel = trail.copy()
                point = tuple(pixels[index])
                cv2.circle(panel, point, 11, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(panel, point, 8, color, -1, cv2.LINE_AA)
                cv2.putText(panel, f"Frame {frame_number}    {times[index]:.2f} s",
                            (19, 34), cv2.FONT_HERSHEY_SIMPLEX, .7,
                            (35, 35, 35), 2, cv2.LINE_AA)
                draw_time_bar(panel, progress, float(times[-1]))
                combined = np.hstack((panel, *video_panels))
                encoders[name].stdin.write(combined.tobytes())
            if (index + 1) % 100 == 0 or index + 1 == len(frames):
                print(f"Rendered {index + 1}/{len(frames)} synchronized frames", flush=True)
    except Exception:
        for encoder in encoders.values():
            encoder.kill()
            encoder.wait()
        raise
    finally:
        for source in sources:
            source.release()
    for name, encoder in encoders.items():
        encoder.stdin.close()
        error = encoder.stderr.read().decode(errors="replace")
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {name}: {error}")
    return {"embeddings": str(embeddings), "camera1": str(camera1),
            "camera2": str(camera2), "fps": fps, "frames": len(frames),
            "duration_s": float(len(frames) / fps), "methods": list(methods),
            "panel_order": ["trajectory", "camera1", "camera2"],
            "resolution": [PANEL_WIDTH * 3, PANEL_HEIGHT]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=ROOT /
                        "outputs/trajectory_embeddings/continuous_global_3d/embeddings.npz")
    parser.add_argument("--camera1", type=Path, default=RECORDINGS / "camera1.mov")
    parser.add_argument("--camera2", type=Path, default=RECORDINGS / "camera2.mov")
    parser.add_argument("--out", type=Path, default=ROOT /
                        "outputs/trajectory_embeddings/continuous_global_3d/mp4")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--max-frames", type=int, help="Short preview for checking layout")
    args = parser.parse_args()
    summary = render(args.embeddings, args.camera1, args.camera2, args.out,
                     tuple(dict.fromkeys(args.methods)), args.max_frames)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(args.out), **summary}, indent=2))


if __name__ == "__main__":
    main()
