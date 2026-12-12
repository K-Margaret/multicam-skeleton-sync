"""Shared 2D/3D embeddings and four-panel demos for multicamera samples.

Panel order: moving trajectories, raw camera 1, raw camera 2, raw camera 3.
Fused and three aligned camera skeletons share each embedding. Each source
has a distinct single-hue time gradation.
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
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d import proj3d
import numpy as np

from src.pipeline.multicam_config import OUTPUT_ROOT, video_paths
from src.visualization.render_trajectory_video import METHODS, PANEL_HEIGHT, PANEL_WIDTH, camera_panel
from src.visualization.visualize_fused_trajectory import skeleton_matrix
from src.analysis.plot_multicam_quality import visual_mode_name

SOURCES = ("fused", "camera1", "camera2", "camera3")
PALETTE = {"fused": ("#c6afe9", "#6533a8"),
           "camera1": ("#b5dbf5", "#1365a4"),
           "camera2": ("#f9d1a0", "#b85c17"),
           "camera3": ("#b9e8c1", "#23804a")}


def load_matrices(fused_path):
    with np.load(fused_path) as data:
        frames, times = data["frames"].copy(), data["time_s"].copy()
        arrays = {"fused": data["fused_xyz"].copy()}
        for camera in SOURCES[1:]:
            xyz = data[f"{camera}_aligned_xyz"].copy()
            weight = data[f"{camera}_weight"].copy()
            arrays[camera] = np.where(weight[:, :, None] > 0, xyz, np.nan)
    matrices, missing = [], {}
    for source in SOURCES:
        matrix, observed = skeleton_matrix(arrays[source])
        matrices.append(matrix)
        missing[source] = int((~observed).sum())
    return frames, times, np.stack(matrices), missing


def embed_all(matrices, seed=42):
    count = matrices.shape[1]
    pooled = matrices.reshape(len(SOURCES) * count, -1)
    centered = pooled - pooled.mean(0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    pca = centered @ vt[:3].T
    variance = singular ** 2
    explained = (variance[:3] / variance.sum()).tolist()
    output = {}
    for method in METHODS:
        dims = 2 if method.endswith("_2d") else 3
        if method.startswith("pca"):
            reduced = pca[:, :dims]
        elif method.startswith("tsne"):
            from sklearn.manifold import TSNE
            reduced = TSNE(n_components=dims, perplexity=min(30., (len(pooled)-1)/3),
                           init="pca", learning_rate="auto", random_state=seed,
                           max_iter=1000).fit_transform(pooled)
        else:
            import umap
            reduced = umap.UMAP(n_components=dims, n_neighbors=min(15, len(pooled)-1),
                                random_state=seed, n_jobs=1).fit_transform(pooled)
        output[method] = reduced.reshape(len(SOURCES), count, dims).transpose(1, 0, 2)
        print(f"Fitted {method}: {output[method].shape}", flush=True)
    return output, explained


def color(source, progress):
    first, last = (np.array(to_rgb(value)) for value in PALETTE[source])
    return tuple(int(value) for value in
                 np.rint(((1-progress)*first + progress*last)[::-1] * 255))


def background(points, name):
    dims = points.shape[-1]
    fig = plt.figure(figsize=(PANEL_WIDTH/100, PANEL_HEIGHT/100), dpi=100)
    if dims == 3:
        ax = fig.add_axes((.03, .15, .91, .70), projection="3d")
        ax.view_init(elev=25, azim=-60)
    else:
        ax = fig.add_axes((.14, .17, .78, .68))
    for index, source in enumerate(SOURCES):
        ax.plot(*points[:, index].T, color=PALETTE[source][1], alpha=.22, lw=.9)
    for dim in range(dims):
        values = points[:, :, dim]
        lo, hi = np.nanmin(values), np.nanmax(values)
        pad = max(.1 * (hi-lo), 1e-6)
        (ax.set_xlim, ax.set_ylim, ax.set_zlim)[dim](lo-pad, hi+pad) if dims == 3 \
            else (ax.set_xlim, ax.set_ylim)[dim](lo-pad, hi+pad)
    label = name.split("_")[0].upper()
    ax.set_xlabel(label+" 1")
    ax.set_ylabel(label+" 2")
    if dims == 3:
        ax.set_zlabel(label+" 3")
    ax.set_title(f"{label} {dims}D · shared 3D skeleton space", fontsize=12)
    ax.grid(alpha=.22)
    fig.canvas.draw()
    pixels = np.zeros((len(points), len(SOURCES), 2), np.int32)
    for index in range(len(SOURCES)):
        coords = points[:, index]
        if dims == 3:
            coords = np.array([proj3d.proj_transform(*p, ax.get_proj())[:2] for p in coords])
        screen = ax.transData.transform(coords)
        screen[:, 1] = PANEL_HEIGHT - screen[:, 1]
        pixels[:, index] = np.rint(screen)
    image = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(),
                         cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return image, pixels


def draw_panel(base, pixels, index, frame, time_s, total):
    panel = base.copy()
    progress = index / max(1, total-1)
    for source_index, source in enumerate(SOURCES):
        x, y = map(int, pixels[index, source_index])
        col = color(source, progress)
        cv2.circle(panel, (x, y), 8, (255,255,255), -1, cv2.LINE_AA)
        cv2.circle(panel, (x, y), 6, col, -1, cv2.LINE_AA)
        dx, dy = ((-26,-25), (26,-25), (-26,27), (26,27))[source_index]
        bx = int(np.clip(x+dx, 15, PANEL_WIDTH-15))
        by = int(np.clip(y+dy, 68, PANEL_HEIGHT-65))
        cv2.line(panel, (x,y), (bx,by), col, 1, cv2.LINE_AA)
        cv2.circle(panel, (bx,by), 10, col, -1, cv2.LINE_AA)
        cv2.putText(panel, ("F","1","2","3")[source_index], (bx-4,by+4),
                    cv2.FONT_HERSHEY_SIMPLEX, .38, (255,255,255), 1, cv2.LINE_AA)
        lx = 171 + source_index*112
        cv2.circle(panel, (lx,28), 5, col, -1)
        cv2.putText(panel, ("Fused","Cam 1","Cam 2","Cam 3")[source_index],
                    (lx+8,33), cv2.FONT_HERSHEY_SIMPLEX, .39, (40,40,40), 1, cv2.LINE_AA)
    cv2.putText(panel, f"Frame {frame}   {time_s:.2f} s", (18, PANEL_HEIGHT-65),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (35,35,35), 1, cv2.LINE_AA)
    left, right = 46, PANEL_WIDTH-46
    for col in range(left, right):
        frac = (col-left)/(right-left-1)
        for source_index, source in enumerate(SOURCES):
            yy = PANEL_HEIGHT-44+source_index*4
            cv2.line(panel, (col,yy), (col,yy+2), color(source,frac), 1)
    cursor = int(left+progress*(right-left))
    cv2.line(panel, (cursor,PANEL_HEIGHT-49), (cursor,PANEL_HEIGHT-23), (25,25,25), 2)
    return panel


def start_encoder(path, fps):
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-s", f"{PANEL_WIDTH*4}x{PANEL_HEIGHT}",
               "-r", f"{fps:.8f}", "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", "-threads", "2", str(path)]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def render(embeddings, frames, times, videos, out, stride=2, max_frames=None,
           prefix=""):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required")
    out.mkdir(parents=True, exist_ok=True)
    selected = np.arange(0, len(frames) if max_frames is None else min(len(frames), max_frames), stride)
    if len(selected) < 2:
        raise ValueError("Need at least two video frames")
    fps = 1 / float(np.median(np.diff(times[selected])))
    plots = {name: background(points, name) for name, points in embeddings.items()}
    trails = {name: item[0].copy() for name, item in plots.items()}
    encoders = {name: start_encoder(out/f"{prefix}{name}_four_skeletons.mp4", fps)
                for name in embeddings}
    captures = [cv2.VideoCapture(str(videos[camera])) for camera in SOURCES[1:]]
    positions = [0] * len(captures)
    last_images = [None] * len(captures)
    unreadable = {camera: [] for camera in SOURCES[1:]}
    try:
        for output_index, index in enumerate(selected):
            raw_panels = []
            for camera_index, capture in enumerate(captures):
                target = int(frames[index])
                while positions[camera_index] < target:
                    if not capture.grab():
                        capture.set(cv2.CAP_PROP_POS_FRAMES, target)
                        positions[camera_index] = target
                        break
                    positions[camera_index] += 1
                ok, image = capture.read()
                positions[camera_index] = target + 1
                if not ok:
                    camera = SOURCES[camera_index+1]
                    unreadable[camera].append(int(frames[index]))
                    image = last_images[camera_index]
                    if image is None:
                        image = np.full((360, 640, 3), 30, np.uint8)
                    print(f"Video panel uses last readable {camera} frame at {frames[index]}", flush=True)
                    capture.set(cv2.CAP_PROP_POS_FRAMES, target + 1)
                else:
                    last_images[camera_index] = image
                raw_panels.append(camera_panel(image, f"CAMERA {camera_index+1}",
                                                int(frames[index]), float(times[index])))
            for name in embeddings:
                trail = trails[name]
                pixels = plots[name][1]
                if output_index:
                    previous = selected[output_index-1]
                    progress = output_index/(len(selected)-1)
                    for source_index, source in enumerate(SOURCES):
                        cv2.line(trail, tuple(pixels[previous,source_index]),
                                 tuple(pixels[index,source_index]),
                                 color(source,progress), 2, cv2.LINE_AA)
                panel = draw_panel(trail, pixels, index, int(frames[index]),
                                   float(times[index]), len(frames))
                encoders[name].stdin.write(np.hstack((panel,*raw_panels)).tobytes())
            if (output_index+1)%100 == 0 or output_index+1 == len(selected):
                print(f"Rendered {output_index+1}/{len(selected)} frames", flush=True)
    except Exception:
        for encoder in encoders.values():
            encoder.kill()
            encoder.wait()
        raise
    finally:
        for capture in captures:
            capture.release()
    for name, encoder in encoders.items():
        encoder.stdin.close()
        error = encoder.stderr.read().decode(errors="replace")
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg {name}: {error}")
    return {"fps": fps, "video_frames": len(selected), "stride": stride,
            "resolution": [PANEL_WIDTH*4,PANEL_HEIGHT],
            "unreadable_video_frames": unreadable}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence")
    parser.add_argument("--mode", default="global_3d")
    parser.add_argument("--fused", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data-out", type=Path,
                        help="Keep shared_embeddings.npz and summary.json here")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--prefix", help="Prefix for video filenames (default: mode name)")
    args = parser.parse_args()
    fused = args.fused or OUTPUT_ROOT/"samples"/args.sequence/args.mode/"fused.npz"
    out = args.out or OUTPUT_ROOT/"plots/videos"/args.sequence
    prefix = args.prefix if args.prefix is not None else f"{visual_mode_name(args.mode)}_"
    data_out = args.data_out or fused.parent/"trajectory"
    frames, times, matrices, missing = load_matrices(fused)
    out.mkdir(parents=True, exist_ok=True)
    data_out.mkdir(parents=True, exist_ok=True)
    embedding_path = data_out/"shared_embeddings.npz"
    if (embedding_path.exists() and
            embedding_path.stat().st_mtime >= fused.stat().st_mtime):
        with np.load(embedding_path) as saved:
            if not np.array_equal(saved["frames"], frames):
                raise ValueError("Saved embedding frame count differs from fusion")
            embeddings = {name: saved[name].copy() for name in METHODS}
        centered = matrices.reshape(-1, matrices.shape[-1])
        singular = np.linalg.svd(centered-centered.mean(0), compute_uv=False)
        explained = (singular[:3]**2 / np.sum(singular**2)).tolist()
    else:
        embeddings, explained = embed_all(matrices)
        np.savez_compressed(embedding_path, frames=frames, time_s=times,
                            sources=np.array(SOURCES), **embeddings)
    metadata = render(embeddings, frames, times, video_paths(args.sequence), out,
                      args.stride, args.max_frames, prefix)
    summary = {"sequence":args.sequence,"mode":args.mode,"fused":str(fused),
               "videos_dir":str(out),"visual_prefix":prefix,"data_dir":str(data_out),
               "sources":list(SOURCES),"missing_coordinates_interpolated":missing,
               "pca_explained_variance_ratio":explained,"gradients":PALETTE,
               "panel_order":["trajectory","camera1","camera2","camera3"],
               **metadata}
    (data_out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({"output":str(out),**summary},indent=2))


if __name__ == "__main__":
    main()
