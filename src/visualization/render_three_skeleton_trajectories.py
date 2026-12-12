"""Compare fused, camera-1, and aligned camera-2 skeletons in one MP4 view.

All three XYZ sequences are embedded jointly, so positions in each PCA,
t-SNE, or UMAP plot share the same coordinates. Each source gets its own
single-hue time gradation. The raw videos remain synchronized on the right.
"""

import argparse
import json
from pathlib import Path
import shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d import proj3d
import numpy as np

from src.visualization.render_trajectory_video import (METHODS, PANEL_HEIGHT, PANEL_WIDTH,
                                     RECORDINGS, camera_panel, start_encoder)
from src.visualization.visualize_fused_trajectory import ROOT, skeleton_matrix

SOURCES = ("fused", "camera1", "camera2")
# Each trajectory changes shade within its own hue family as time advances.
PALETTE = {
    "fused": ("#BFA6F4", "#6631B5"),
    "camera1": ("#9BD4F7", "#1261A8"),
    "camera2": ("#FFD19A", "#C45413"),
}


def load_source_matrices(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Use the same visible body joints as the fusion, then interpolate gaps."""
    with np.load(path) as data:
        frames = data["frames"].copy()
        times = data["time_s"].copy()
        fused = data["fused_xyz"].copy()
        cam1 = data["camera1_xyz"].copy()
        cam2 = data["camera2_aligned_xyz"].copy()
        w1 = data["camera1_weight"].copy()
        w2 = data["camera2_weight"].copy()
    if not np.array_equal(frames, np.arange(len(frames))) or not np.all(np.diff(times) > 0):
        raise ValueError("Expected consecutive original frame indices and times")
    arrays = {"fused": fused,
              "camera1": np.where(w1[:, :, None] > 0, cam1, np.nan),
              "camera2": np.where(w2[:, :, None] > 0, cam2, np.nan)}
    matrices, missing = {}, {}
    for source, xyz in arrays.items():
        matrices[source], observed = skeleton_matrix(xyz)
        missing[source] = int((~observed).sum())
    return frames, times, np.stack([matrices[source] for source in SOURCES]), missing


def joint_embeddings(matrices: np.ndarray, methods: tuple[str, ...],
                     seed: int) -> tuple[dict[str, np.ndarray], list[float]]:
    """Fit each manifold on all three sequences in one common feature space."""
    if matrices.ndim != 3 or matrices.shape[0] != 3 or matrices.shape[2] != 66:
        raise ValueError("Expected three (frames, 66) body XYZ matrices")
    count = matrices.shape[1]
    pooled = matrices.reshape(3 * count, 66)
    centered = pooled - pooled.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    pca = centered @ vt[:3].T
    variance = singular ** 2
    explained = (variance[:3] / variance.sum()).tolist()
    output = {}
    for method in methods:
        if method.startswith("pca"):
            reduced = pca[:, :2 if method.endswith("_2d") else 3]
        elif method.startswith("tsne"):
            from sklearn.manifold import TSNE
            reduced = TSNE(n_components=2 if method.endswith("_2d") else 3,
                           perplexity=min(30., (len(pooled) - 1) / 3.),
                           init="pca", learning_rate="auto", random_state=seed,
                           max_iter=1000).fit_transform(pooled)
        else:
            import umap
            reduced = umap.UMAP(n_components=2 if method.endswith("_2d") else 3,
                                n_neighbors=min(15, len(pooled) - 1),
                                random_state=seed, n_jobs=1).fit_transform(pooled)
        output[method] = reduced.reshape(3, count, -1).transpose(1, 0, 2)
        print(f"Fitted shared {method} embedding", flush=True)
    return output, explained


def gradient_color(source: str, progress: float) -> tuple[int, int, int]:
    start, stop = (np.array(to_rgb(value)) for value in PALETTE[source])
    rgb = (1 - progress) * start + progress * stop
    return tuple(int(round(value * 255)) for value in rgb[::-1])


def background_and_pixels(points: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Draw all three future paths faintly and project their common coordinates."""
    dimensions = points.shape[2]
    figure = plt.figure(figsize=(PANEL_WIDTH / 100, PANEL_HEIGHT / 100), dpi=100)
    if dimensions == 3:
        axis = figure.add_axes((.03, .15, .91, .70), projection="3d")
        axis.view_init(elev=25, azim=-60)
    else:
        axis = figure.add_axes((.14, .17, .78, .68))
    for source_index, source in enumerate(SOURCES):
        axis.plot(*points[:, source_index].T, color=PALETTE[source][1],
                  alpha=.18, linewidth=.9)
    for dimension in range(dimensions):
        low, high = points[:, :, dimension].min(), points[:, :, dimension].max()
        padding = max((high - low) * .10, 1e-6)
        setter = (axis.set_xlim, axis.set_ylim, axis.set_zlim)[dimension] if dimensions == 3 \
            else (axis.set_xlim, axis.set_ylim)[dimension]
        setter(low - padding, high + padding)
    label = name.split("_")[0].upper()
    axis.set_xlabel(f"{label} 1", fontsize=9)
    axis.set_ylabel(f"{label} 2", fontsize=9)
    if dimensions == 3:
        axis.set_zlabel(f"{label} 3", fontsize=9)
    axis.set_title(f"{label} {dimensions}D · shared skeleton space", fontsize=13, pad=12)
    axis.grid(alpha=.22)
    figure.canvas.draw()
    pixels = np.zeros((len(points), 3, 2), dtype=np.int32)
    for source_index in range(3):
        coordinates = points[:, source_index]
        if dimensions == 3:
            projected = np.array([proj3d.proj_transform(*point, axis.get_proj())[:2]
                                  for point in coordinates])
        else:
            projected = coordinates
        transformed = axis.transData.transform(projected)
        transformed[:, 1] = PANEL_HEIGHT - transformed[:, 1]
        pixels[:, source_index] = np.rint(transformed).astype(np.int32)
    rgba = np.asarray(figure.canvas.buffer_rgba()).copy()
    plt.close(figure)
    return cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR), pixels


def draw_legend(panel: np.ndarray) -> None:
    for source_index, (source, label) in enumerate(zip(
            SOURCES, ("Fused", "Cam 1", "Cam 2"))):
        x = 285 + source_index * 116
        cv2.circle(panel, (x, 27), 6, gradient_color(source, 1), -1, cv2.LINE_AA)
        cv2.putText(panel, label, (x + 11, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    .43, (35, 35, 35), 1, cv2.LINE_AA)


def draw_current_points(panel: np.ndarray, pixels: np.ndarray,
                        progress: float) -> None:
    """Use leader badges so all three sources remain visible when points overlap."""
    offsets = {"fused": (-27, -27), "camera1": (0, 29),
               "camera2": (29, -26)}
    letters = {"fused": "F", "camera1": "1", "camera2": "2"}
    for source_index in (1, 2, 0):
        source = SOURCES[source_index]
        point = tuple(int(value) for value in pixels[source_index])
        color = gradient_color(source, progress)
        cv2.circle(panel, point, 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(panel, point, 5, color, -1, cv2.LINE_AA)
    for source_index in (1, 2, 0):
        source = SOURCES[source_index]
        x, y = (int(value) for value in pixels[source_index])
        dx, dy = offsets[source]
        badge = (int(np.clip(x + dx, 15, PANEL_WIDTH - 15)),
                 int(np.clip(y + dy, 75, PANEL_HEIGHT - 65)))
        color = gradient_color(source, progress)
        cv2.line(panel, (x, y), badge, color, 1, cv2.LINE_AA)
        cv2.circle(panel, badge, 12, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(panel, badge, 10, color, -1, cv2.LINE_AA)
        cv2.putText(panel, letters[source], (badge[0] - 4, badge[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, .44, (255, 255, 255),
                    1, cv2.LINE_AA)


def draw_progress(panel: np.ndarray, progress: float, total_s: float) -> None:
    left, right, top, bottom = 52, PANEL_WIDTH - 52, PANEL_HEIGHT - 41, PANEL_HEIGHT - 29
    for source_index, source in enumerate(SOURCES):
        y = top + source_index * 5
        for column in range(left, right):
            cv2.line(panel, (column, y), (column, y + 3),
                     gradient_color(source, (column - left) / (right - left - 1)), 1)
    position = int(round(left + progress * (right - left)))
    cv2.line(panel, (position, top - 3), (position, bottom + 12),
             (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(panel, "0 s", (left, PANEL_HEIGHT - 8), cv2.FONT_HERSHEY_SIMPLEX,
                .38, (55, 55, 55), 1, cv2.LINE_AA)
    cv2.putText(panel, f"{total_s:.1f} s", (right - 55, PANEL_HEIGHT - 8),
                cv2.FONT_HERSHEY_SIMPLEX, .38, (55, 55, 55), 1, cv2.LINE_AA)


def render_videos(embeddings: dict[str, np.ndarray], frames: np.ndarray,
                  times: np.ndarray, camera1: Path, camera2: Path, out: Path,
                  max_frames: int | None = None) -> dict:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required for H.264 MP4 output")
    if max_frames is not None:
        if max_frames < 2:
            raise ValueError("--max-frames must be at least 2")
        frames = frames[:max_frames]
        times = times[:max_frames]
        embeddings = {name: value[:len(frames)] for name, value in embeddings.items()}
    fps = 1 / float(np.median(np.diff(times)))
    sources = [cv2.VideoCapture(str(camera1)), cv2.VideoCapture(str(camera2))]
    if not all(source.isOpened() for source in sources):
        for source in sources:
            source.release()
        raise FileNotFoundError("Could not open both synchronized raw videos")
    out.mkdir(parents=True, exist_ok=True)
    plots = {name: background_and_pixels(value, name)
             for name, value in embeddings.items()}
    trails = {name: background.copy() for name, (background, _) in plots.items()}
    encoders = {name: start_encoder(out / f"{name}_three_skeletons.mp4", fps)
                for name in embeddings}
    try:
        for index, frame_number in enumerate(frames):
            raw = []
            for source in sources:
                success, image = source.read()
                if not success or int(round(source.get(cv2.CAP_PROP_POS_FRAMES))) != frame_number + 1:
                    raise ValueError(f"Raw video missing synchronized frame {frame_number}")
                raw.append(image)
            camera_panels = [camera_panel(raw[0], "CAMERA 1", int(frame_number),
                                          float(times[index])),
                             camera_panel(raw[1], "CAMERA 2", int(frame_number),
                                          float(times[index]))]
            progress = index / (len(frames) - 1)
            for name in embeddings:
                trail = trails[name]
                pixels = plots[name][1]
                if index:
                    for source_index, source in enumerate(SOURCES):
                        cv2.line(trail, tuple(pixels[index - 1, source_index]),
                                 tuple(pixels[index, source_index]),
                                 gradient_color(source, progress), 2, cv2.LINE_AA)
                panel = trail.copy()
                draw_current_points(panel, pixels[index], progress)
                cv2.putText(panel, f"Frame {frame_number}    {times[index]:.2f} s",
                            (19, 34), cv2.FONT_HERSHEY_SIMPLEX, .7,
                            (35, 35, 35), 2, cv2.LINE_AA)
                draw_legend(panel)
                draw_progress(panel, progress, float(times[-1]))
                combined = np.hstack((panel, *camera_panels))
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
    return {"fps": fps, "frames": len(frames), "duration_s": float(len(frames) / fps),
            "methods": list(embeddings), "panel_order": ["trajectory", "camera1", "camera2"],
            "resolution": [PANEL_WIDTH * 3, PANEL_HEIGHT]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fused", type=Path, default=ROOT /
                        "outputs/fused_skeletons/continuous_global_3d.npz")
    parser.add_argument("--camera1", type=Path, default=RECORDINGS / "camera1.mov")
    parser.add_argument("--camera2", type=Path, default=RECORDINGS / "camera2.mov")
    parser.add_argument("--out", type=Path, default=ROOT /
                        "outputs/trajectory_embeddings/continuous_global_3d/three_skeleton_mp4")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-frames", type=int, help="Short preview after fitting")
    args = parser.parse_args()
    methods = tuple(dict.fromkeys(args.methods))
    frames, times, matrices, missing = load_source_matrices(args.fused)
    embeddings, explained = joint_embeddings(matrices, methods, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "joint_embeddings.npz", frames=frames,
                        time_s=times, sources=np.array(SOURCES), **embeddings)
    video_summary = render_videos(embeddings, frames, times, args.camera1,
                                  args.camera2, args.out, args.max_frames)
    summary = {"fused_input": str(args.fused), "camera1": str(args.camera1),
               "camera2": str(args.camera2), "shared_embedding": True,
               "coordinate_frame": "camera1", "body_joints": list(range(11, 33)),
               "interpolated_coordinate_count": missing,
               "pca_explained_variance_ratio": explained,
               "source_gradients": PALETTE, "seed": args.seed, **video_summary}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(args.out), **summary}, indent=2))


if __name__ == "__main__":
    main()
