"""Render transferred and fused body skeletons in camera-1 3D coordinates."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from src.pipeline.multicam_config import OUTPUT_ROOT
from src.registration.fit_camera_transforms import MODES
from src.analysis.plot_multicam_quality import visual_mode_name
from src.visualization.render_cross_camera_overlay import BODY_EDGES


SOURCES = ("camera1", "camera2", "camera3", "fused")
LABELS = {"camera1": "Camera 1", "camera2": "Camera 2 → 1",
          "camera3": "Camera 3 → 1", "fused": "Fused"}
COLORS = {"camera1": "#0086a8", "camera2": "#de8b14",
          "camera3": "#b241a5", "fused": "#2e423e"}
VIEWS = ((18, -70, "Oblique X–depth–height view"),
         (12, 22, "Side depth–height view"))


def load_skeletons(path: Path, sources: tuple[str, ...] = SOURCES
                   ) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    with np.load(path) as data:
        frames = data["frames"].copy()
        times = data["time_s"].copy()
        xyz = {source: (data["fused_xyz"].copy() if source == "fused"
                        else data[f"{source}_aligned_xyz"].copy())
               for source in sources}
        valid = {source: (data["observation_count"] > 0 if source == "fused"
                          else data[f"{source}_weight"] > 0)
                 for source in sources}
    for source in sources:
        valid[source] &= np.isfinite(xyz[source]).all(2)
        valid[source][:, :11] = False
    return frames, times, xyz, valid


def limits(xyz: dict, valid: dict, sources: tuple[str, ...] = SOURCES
           ) -> tuple[np.ndarray, np.ndarray]:
    points = np.concatenate([xyz[source][valid[source]] for source in sources])
    low = np.quantile(points, .001, axis=0)
    high = np.quantile(points, .999, axis=0)
    padding = np.maximum(.10 * (high - low), .08)
    return low - padding, high + padding


def make_figure(low: np.ndarray, high: np.ndarray,
                sources: tuple[str, ...] = SOURCES,
                views: tuple = VIEWS):
    fig = plt.figure(figsize=(8 * len(views), 7.2), dpi=110,
                     facecolor="#f7f9fa")
    axes = []
    artists = []
    for index, (elev, azim, title) in enumerate(views, start=1):
        ax = fig.add_subplot(1, len(views), index, projection="3d",
                             facecolor="#f7f9fa")
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[2], high[2])
        ax.set_zlim(-high[1], -low[1])
        ax.set_box_aspect((high - low)[[0, 2, 1]], zoom=.85)
        ax.set_xlabel("X · camera 1 (m)", labelpad=10)
        ax.set_ylabel("Z · depth (m)", labelpad=10)
        ax.set_zlabel("−Y · up (m)", labelpad=10)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(4))
        ax.set_title(title, fontsize=14, pad=15)
        ax.grid(alpha=.25)
        panel = {}
        for source in sources:
            alpha = 1. if source == "fused" else .72
            width = 2.8 if source == "fused" else 1.7
            lines = [ax.plot([], [], [], color=COLORS[source], lw=width,
                             alpha=alpha)[0] for _ in BODY_EDGES]
            dots = ax.scatter([], [], [], s=19 if source == "fused" else 13,
                              color=COLORS[source], alpha=alpha,
                              depthshade=False, label=LABELS[source])
            panel[source] = (lines, dots)
        axes.append(ax)
        artists.append(panel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(sources), frameon=False,
               bbox_to_anchor=(.5, .99), fontsize=12)
    heading = fig.text(.5, .035, "", ha="center", fontsize=12, color="#25343b")
    fig.subplots_adjust(left=.01, right=.99, top=.88, bottom=.08, wspace=.02)
    return fig, artists, heading


def update_artists(artists: list, heading, index: int, frames: np.ndarray,
                   times: np.ndarray, xyz: dict, valid: dict) -> None:
    heading.set_text(f"Joints in camera 1 XYZ · frame {frames[index]} · {times[index]:.2f} s")
    for panel in artists:
        for source in xyz:
            points = xyz[source][index]
            good = valid[source][index]
            lines, dots = panel[source]
            for line, (first, second) in zip(lines, BODY_EDGES):
                if good[first] and good[second]:
                    line.set_data_3d(points[[first, second], 0],
                                     points[[first, second], 2],
                                     -points[[first, second], 1])
                else:
                    line.set_data_3d([], [], [])
            shown = points[good]
            dots._offsets3d = (shown[:, 0], shown[:, 2], -shown[:, 1])


def canvas_bgr(fig) -> np.ndarray:
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def render(input_path: Path, video: Path, preview: Path, montage: Path,
           stride: int, max_frames: int | None,
           sources: tuple[str, ...] = SOURCES,
           views: tuple = VIEWS,
           axis_limits: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required")
    frames, times, xyz, valid = load_skeletons(input_path, sources)
    end = len(frames) if max_frames is None else min(len(frames), max_frames)
    selected = np.arange(0, end, stride)
    if len(selected) < 2:
        raise ValueError("Need at least two selected frames")
    low, high = (axis_limits if axis_limits is not None
                 else limits(xyz, valid, sources))
    fig, artists, heading = make_figure(low, high, sources, views)
    update_artists(artists, heading, int(selected[0]), frames, times, xyz, valid)
    first = canvas_bgr(fig)
    height, width = first.shape[:2]
    if width % 2 or height % 2:
        raise ValueError("Even canvas dimensions required by H.264")
    fps = 1 / float(np.median(np.diff(times[selected])))
    video.parent.mkdir(parents=True, exist_ok=True)
    preview.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview), first)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f",
               "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", f"{fps:.8f}", "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", "-threads", "2", str(video)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for number, index in enumerate(selected):
            if number:
                update_artists(artists, heading, int(index), frames, times, xyz, valid)
            picture = first if not number else canvas_bgr(fig)
            encoder.stdin.write(picture.tobytes())
            if (number + 1) % 50 == 0 or number + 1 == len(selected):
                print(f"Rendered {number + 1}/{len(selected)} 3D frames", flush=True)
    except Exception:
        encoder.kill()
        encoder.wait()
        raise
    finally:
        encoder.stdin.close()
        error = encoder.stderr.read().decode(errors="replace")
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {error}")
        plt.close(fig)

    # Four evenly spaced instants, with two metric 3D views at each instant.
    moments = np.unique(np.linspace(0, len(frames) - 1, 4, dtype=int))
    tiles = []
    still, still_artists, still_heading = make_figure(low, high, sources, views)
    for index in moments:
        update_artists(still_artists, still_heading, int(index), frames, times,
                       xyz, valid)
        tiles.append(canvas_bgr(still))
    plt.close(still)
    cv2.imwrite(str(montage), np.vstack(tiles))
    return {"input": str(input_path), "video": str(video),
            "preview": str(preview), "montage": str(montage),
            "reference_space": "camera1 XYZ, metres",
            "display_axes": ["X", "Z depth", "-Y up"],
            "sources": list(sources), "views": [view[2] for view in views],
            "frames": len(frames),
            "rendered_frames": len(selected), "stride": stride,
            "fps": fps, "resolution": [width, height],
            "axis_low_xyz_m": low.tolist(), "axis_high_xyz_m": high.tolist(),
            "montage_frames": frames[moments].tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", nargs="?", default="J")
    parser.add_argument("--mode", choices=MODES, default="global_3d")
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--input", type=Path, help="Use a separately fused skeleton NPZ")
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--montage", type=Path)
    parser.add_argument("--exclude-fused", action="store_true")
    parser.add_argument("--oblique-only", action="store_true")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    prefix = visual_mode_name(args.mode)
    name = f"{prefix}_transferred_skeletons_xyz"
    input_path = (args.input or args.root / "samples" / args.sequence
                  / args.mode / "fused.npz")
    video = args.out or args.root / "plots/videos" / args.sequence / f"{name}.mp4"
    preview = (args.preview or args.root / "plots/quality" / args.sequence
               / f"{name}_preview.png")
    montage = (args.montage or args.root / "plots/quality" / args.sequence
               / f"{name}_montage.png")
    summary = render(input_path, video, preview, montage,
                     args.stride, args.max_frames,
                     SOURCES[:3] if args.exclude_fused else SOURCES,
                     VIEWS[:1] if args.oblique_only else VIEWS)
    summary_path = input_path.parent / "transferred_skeletons_xyz_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
