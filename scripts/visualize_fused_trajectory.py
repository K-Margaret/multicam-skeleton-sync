"""Embed fused skeleton XYZ vectors and save 2D/3D time-colored trajectories."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = (ROOT / "assets/recordings/recording01/camera1.mov"
                 if (ROOT / "assets/recordings/recording01/camera1.mov").exists()
                 else ROOT / "assets/recordings/camera1.mov")
TIME_COLORS = LinearSegmentedColormap.from_list(
    "blue_to_red_time", ["#1556d1", "#00b7f0", "#25b85b", "#f6d43a", "#f27b28", "#d51e31"])
BLUE_GRADATION = LinearSegmentedColormap.from_list(
    "blue_time_gradation", ["#beddf8", "#4e9fe0", "#123e86"])
LABEL_OFFSETS = ((12, 12), (8, 10), (-18, 15), (-19, 10),
                 (17, -15), (-20, -16), (8, 10), (12, 27))


def skeleton_matrix(xyz: np.ndarray, *, include_face: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Stack joint XYZ into rows; interpolate missing coordinates in time."""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or len(xyz) < 4:
        raise ValueError("fused_xyz needs at least four (joints, 3) frames")
    selected = xyz if include_face else xyz[:, 11:]
    raw = selected.reshape(len(xyz), -1)
    finite = np.isfinite(raw)
    if not finite.any(axis=0).all():
        missing = np.flatnonzero(~finite.any(axis=0))
        raise ValueError(f"Coordinates absent in every frame: columns {missing.tolist()}")
    filled = raw.copy()
    timeline = np.arange(len(raw))
    for column in range(raw.shape[1]):
        good = finite[:, column]
        if not good.all():
            filled[:, column] = np.interp(timeline, timeline[good], raw[good, column])
    return filled, finite


def pca_3d(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = matrix - matrix.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    components = centered @ vt[:3].T
    variance = singular ** 2
    fractions = variance[:3] / variance.sum() if variance.sum() else np.zeros(3)
    return components, fractions


def embed(matrix: np.ndarray, method: str, dimensions: int,
          seed: int) -> np.ndarray:
    if method == "pca":
        return pca_3d(matrix)[0][:, :dimensions]
    try:
        if method == "tsne":
            from sklearn.manifold import TSNE
            perplexity = min(30., (len(matrix) - 1) / 3.)
            return TSNE(n_components=dimensions, perplexity=perplexity,
                        init="pca", learning_rate="auto", random_state=seed,
                        max_iter=1000).fit_transform(matrix)
        if method == "umap":
            import umap
            return umap.UMAP(n_components=dimensions,
                             n_neighbors=min(15, len(matrix) - 1),
                             random_state=seed, n_jobs=1).fit_transform(matrix)
    except ImportError as exc:
        raise SystemExit(f"{method} requires scikit-learn and umap-learn; "
                         "install the analysis requirements first") from exc
    raise ValueError(f"Unknown method: {method}")


def select_keyframes(coordinates: np.ndarray, count: int = 8) -> list[int]:
    """Choose endpoints, smoothed axis extremes, turns, and time anchors."""
    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] not in (2, 3):
        raise ValueError("Expected (frames, 2/3) embedding coordinates")
    if count < 2 or not np.isfinite(coordinates).all():
        raise ValueError("Need at least two thumbnails and finite coordinates")
    frames = len(coordinates)
    if frames < 2:
        raise ValueError("Need at least two frames")
    window = min(9, frames if frames % 2 else frames - 1)
    smoothed = np.column_stack([
        np.convolve(np.pad(coordinates[:, axis], window // 2, mode="edge"),
                    np.ones(window) / window, mode="valid")
        for axis in range(coordinates.shape[1])])
    candidates = [0, frames - 1]
    for axis in range(coordinates.shape[1]):
        candidates.extend((int(np.argmin(smoothed[:, axis])),
                           int(np.argmax(smoothed[:, axis]))))
    candidates.extend(int(round(fraction * (frames - 1)))
                      for fraction in (.25, .5, .75))
    lag = max(2, frames // 100)
    if frames > 2 * lag:
        before = smoothed[lag:-lag] - smoothed[:-2 * lag]
        after = smoothed[2 * lag:] - smoothed[lag:-lag]
        lengths = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
        cosine = np.divide(np.sum(before * after, axis=1), lengths,
                           out=np.ones(len(lengths)), where=lengths > 1e-12)
        turn = (1 - np.clip(cosine, -1, 1)) * np.minimum(
            np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1))
        candidates.extend((np.argsort(turn)[::-1][:count * 3] + lag).tolist())
    minimum_gap = max(1, frames // (count * 3))
    chosen = []
    for index in candidates:
        if all(abs(index - existing) >= minimum_gap for existing in chosen):
            chosen.append(index)
        if len(chosen) == min(count, frames):
            break
    return sorted(chosen)


def read_video_frames(video: Path, frame_numbers: set[int], out: Path,
                      prefix: str = "") -> dict[int, np.ndarray]:
    """Decode the exact zero-based source frames selected by the embeddings."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open raw video: {video}")
    images = {}
    out.mkdir(parents=True, exist_ok=True)
    try:
        for frame in sorted(frame_numbers):
            for attempt in range(3):
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                success, bgr = capture.read()
                if success and int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) == frame + 1:
                    break
                capture.release()
                capture = cv2.VideoCapture(str(video))
                if not capture.isOpened():
                    raise FileNotFoundError(f"Cannot reopen raw video: {video}")
            else:
                raise ValueError(f"Could not decode exact frame {frame} from {video}")
            height, width = bgr.shape[:2]
            thumbnail = cv2.resize(bgr, (420, round(height * 420 / width)),
                                   interpolation=cv2.INTER_AREA)
            images[frame] = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2RGB)
            cv2.imwrite(str(out / f"{prefix}frame_{frame:04d}.jpg"), thumbnail)
    finally:
        capture.release()
    return images


def draw_trajectory(coordinates: np.ndarray, time_s: np.ndarray,
                    title: str, labels: list[str], output: Path,
                    *, frames: np.ndarray | None = None,
                    keyframes: list[int] | None = None,
                    images: dict[int, np.ndarray] | None = None,
                    video_label: str = "") -> None:
    dimensions = coordinates.shape[1]
    progress = np.linspace(0, 1, len(coordinates))
    norm = Normalize(0, 1)
    annotated = keyframes is not None
    figure = plt.figure(figsize=(16, 9) if annotated else (10, 8),
                        constrained_layout=True)
    if annotated:
        grid = figure.add_gridspec(1, 2, width_ratios=(3.4, 2.0))
        axis = figure.add_subplot(grid[0, 0],
                                  projection="3d" if dimensions == 3 else None)
    else:
        axis = figure.add_subplot(111, projection="3d" if dimensions == 3 else None)
    segments = np.stack((coordinates[:-1], coordinates[1:]), axis=1)
    if dimensions == 3:
        lines = Line3DCollection(segments, cmap=TIME_COLORS, norm=norm,
                                 linewidths=1.6, alpha=.9)
        lines.set_array(progress[:-1])
        axis.add_collection3d(lines)
        axis.scatter(*coordinates.T, c=progress, cmap=TIME_COLORS, norm=norm,
                     s=8, depthshade=False)
        axis.auto_scale_xyz(*coordinates.T)
        axis.set_zlabel(labels[2])
    else:
        lines = LineCollection(segments, cmap=TIME_COLORS, norm=norm,
                               linewidths=1.6, alpha=.9)
        lines.set_array(progress[:-1])
        axis.add_collection(lines)
        axis.scatter(coordinates[:, 0], coordinates[:, 1], c=progress,
                     cmap=TIME_COLORS, norm=norm, s=8)
        axis.autoscale()
    axis.scatter(*coordinates[0], color=TIME_COLORS(0.), s=85, marker="o", label="start")
    axis.scatter(*coordinates[-1], color=TIME_COLORS(1.), s=85, marker="X", label="end")
    axis.set_xlabel(labels[0])
    axis.set_ylabel(labels[1])
    axis.set_title(title)
    axis.legend(loc="best")
    colorbar = figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=TIME_COLORS),
                               ax=axis, shrink=.7, pad=.1)
    colorbar.set_label("Time (s)")
    colorbar.set_ticks(np.linspace(0, 1, 6),
                       labels=[f"{v:.1f}" for v in np.linspace(time_s[0], time_s[-1], 6)])
    if annotated:
        if frames is None or images is None:
            raise ValueError("Annotated plots need frame numbers and video images")
        rows = math.ceil(len(keyframes) / 2)
        tiles = grid[0, 1].subgridspec(rows, 2, hspace=.16, wspace=.06)
        projected_labels = []
        for number, index in enumerate(keyframes, start=1):
            color = TIME_COLORS(progress[index])
            point = coordinates[index]
            marker_options = {"s": 90, "c": [color], "edgecolors": "black",
                              "linewidths": .9}
            if dimensions == 3:
                marker_options["depthshade"] = False
            axis.scatter(*point, **marker_options)
            if dimensions == 3:
                projected_labels.append((number, point, color))
            else:
                axis.annotate(str(number), point,
                              xytext=LABEL_OFFSETS[(number - 1) % len(LABEL_OFFSETS)],
                              textcoords="offset points", fontsize=9, weight="bold",
                              arrowprops={"arrowstyle": "-", "color": color, "lw": .8},
                              bbox={"facecolor": "white", "edgecolor": color,
                                    "boxstyle": "round,pad=.2", "alpha": .85})
            tile = figure.add_subplot(tiles[(number - 1) // 2, (number - 1) % 2])
            tile.imshow(images[int(frames[index])])
            tile.set_xticks([])
            tile.set_yticks([])
            tile.set_title(f"{number}  ·  frame {frames[index]}  ·  {time_s[index]:.1f} s",
                           fontsize=8, loc="left", pad=3)
            tile.add_patch(Rectangle((0, 0), 1, 1, transform=tile.transAxes,
                                     fill=False, edgecolor=color, linewidth=3))
        figure.text(.985, .99, f"Raw video: {video_label}", ha="right", va="top",
                    fontsize=9)
        if dimensions == 3:
            figure.canvas.draw()
            for number, point, color in projected_labels:
                x, y, _ = proj3d.proj_transform(*point, axis.get_proj())
                axis.annotate(str(number), (x, y),
                              xytext=LABEL_OFFSETS[(number - 1) % len(LABEL_OFFSETS)],
                              textcoords="offset points", fontsize=9,
                              weight="bold", zorder=100,
                              arrowprops={"arrowstyle": "-", "color": color, "lw": .8},
                              bbox={"facecolor": "white", "edgecolor": color,
                                    "boxstyle": "round,pad=.2", "alpha": .9})
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    global TIME_COLORS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "outputs/fused_skeletons/continuous_global_3d.npz")
    parser.add_argument("--out", type=Path, help="Output directory")
    parser.add_argument("--data-out", type=Path,
                        help="Directory for embeddings.npz and summary.json (defaults to --out)")
    parser.add_argument("--methods", nargs="+", choices=("pca", "tsne", "umap"),
                        default=("pca", "tsne", "umap"))
    parser.add_argument("--include-face", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO,
                        help="Raw synchronized video used for frame thumbnails")
    parser.add_argument("--thumbnail-count", type=int, default=8)
    parser.add_argument("--no-thumbnails", action="store_true")
    parser.add_argument("--gradation", action="store_true",
                        help="Use a blue light-to-dark time gradation")
    parser.add_argument("--prefix", default="", help="Prefix for visual filenames")
    args = parser.parse_args()
    if args.gradation:
        TIME_COLORS = BLUE_GRADATION
    with np.load(args.input) as data:
        xyz = data["fused_xyz"].copy()
        frames = data["frames"].copy()
        time_s = data["time_s"].copy()
    if xyz.shape[0] != len(frames) or len(time_s) != len(frames):
        raise ValueError("Frame, time, and skeleton counts differ")
    matrix, observed = skeleton_matrix(xyz, include_face=args.include_face)
    if args.thumbnail_count < 2:
        parser.error("--thumbnail-count must be at least 2")
    out = args.out or ROOT / "outputs/trajectory_embeddings" / args.input.stem
    data_out = args.data_out or out
    out.mkdir(parents=True, exist_ok=True)
    data_out.mkdir(parents=True, exist_ok=True)
    pca_coordinates, explained = pca_3d(matrix)
    arrays = {"frames": frames, "time_s": time_s, "xyz_matrix": matrix,
              "observed_coordinate_mask": observed}
    plots = []
    selected = {}
    for method in dict.fromkeys(args.methods):
        for dimensions in (2, 3):
            coordinates = (pca_coordinates[:, :dimensions] if method == "pca"
                           else embed(matrix, method, dimensions, args.seed))
            arrays[f"{method}_{dimensions}d"] = coordinates
            labels = ([f"PC{i + 1} ({explained[i]:.1%})" for i in range(dimensions)]
                      if method == "pca" else
                      [f"{method.upper()} {i + 1}" for i in range(dimensions)])
            key = f"{method}_{dimensions}d"
            keyframes = (select_keyframes(coordinates, args.thumbnail_count)
                         if not args.no_thumbnails else [])
            selected[key] = [{"frame": int(frames[index]),
                              "time_s": float(time_s[index]), "plot_index": index}
                             for index in keyframes]
            plots.append((method, dimensions, coordinates, labels, keyframes))
    images = (read_video_frames(args.video,
                               {int(frames[index]) for plot in plots
                                for index in plot[4]}, out / "keyframes",
                                prefix=args.prefix)
              if not args.no_thumbnails else {})
    for method, dimensions, coordinates, labels, keyframes in plots:
        title = f"{method.upper()} | fused 3D skeleton | {dimensions}D"
        draw_trajectory(coordinates, time_s,
                        title, labels, out / f"{args.prefix}{method}_{dimensions}d.png")
        if not args.no_thumbnails:
            draw_trajectory(coordinates, time_s, title, labels,
                            out / f"{args.prefix}{method}_{dimensions}d_with_frames.png",
                            frames=frames, keyframes=keyframes, images=images,
                            video_label=args.video.name)
        print(f"Saved {method} {dimensions}D", flush=True)
    np.savez_compressed(data_out / "embeddings.npz", **arrays)
    summary = {"input": str(args.input), "frames": len(frames),
               "plots_dir": str(out), "data_dir": str(data_out),
               "joint_count": matrix.shape[1] // 3,
               "missing_coordinates_interpolated": int((~observed).sum()),
               "pca_explained_variance_ratio": explained.tolist(),
               "methods": list(dict.fromkeys(args.methods)), "seed": args.seed,
               "video": str(args.video) if not args.no_thumbnails else None,
               "keyframes_by_plot": selected,
               "time_colors": ("light-to-dark blue gradation" if args.gradation else
                               "blue at start, through cyan/green/yellow/orange, red at end")}
    (data_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(out), **summary}, indent=2))


if __name__ == "__main__":
    main()
