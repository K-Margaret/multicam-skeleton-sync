"""Show each camera's 2D pose and the other cameras' projected 3D poses."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np

from src.pipeline.multicam_config import OUTPUT_ROOT, video_paths
from src.registration.fit_camera_transforms import MODES
from src.analysis.plot_multicam_quality import (load_npz, project_to_camera,
                                      quality_filename, transforms_for_mode,
                                      visual_mode_name)


CAMERAS = ("camera1", "camera2", "camera3")
BODY_EDGES = ((11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
              (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
              (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
              (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32))
# OpenCV colors are BGR. A source camera keeps the same color in both views.
SOURCE_COLORS = {"camera1": (235, 190, 45),  # cyan
                 "camera2": (55, 175, 245),  # amber
                 "camera3": (210, 80, 225)}  # magenta
OBSERVED_COLOR = (245, 245, 245)
HEADER_HEIGHT = 82


def visible_pixels(uv: np.ndarray, valid: np.ndarray, width: int,
                   height: int) -> np.ndarray:
    good = valid & np.isfinite(uv).all(1)
    good &= (uv[:, 0] >= 0) & (uv[:, 0] < width)
    good &= (uv[:, 1] >= 0) & (uv[:, 1] < height)
    good[:11] = False
    return good


def draw_skeleton(canvas: np.ndarray, uv: np.ndarray, valid: np.ndarray,
                  color: tuple[int, int, int], scale: float) -> None:
    points = np.rint(np.where(valid[:, None], uv, 0.) * scale).astype(np.int32)
    for first, second in BODY_EDGES:
        if valid[first] and valid[second]:
            cv2.line(canvas, tuple(points[first]), tuple(points[second]),
                     color, 2, cv2.LINE_AA)
    for joint in np.flatnonzero(valid):
        point = tuple(points[joint])
        cv2.circle(canvas, point, 5, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(canvas, point, 3, color, -1, cv2.LINE_AA)


def draw_panel(image: np.ndarray, camera: str, index: int, frame: int,
               time_s: float, pose: dict, fused: dict, projected: dict,
               depth_valid: dict, width: int, sequence: str, mode: str) -> np.ndarray:
    native_height, native_width = image.shape[:2]
    height = round(native_height * width / native_width)
    panel = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    scale = width / native_width
    observed = pose[f"{camera}_uv"][index]
    observed_valid = visible_pixels(
        observed, fused[f"{camera}_weight"][index] > 0,
        native_width, native_height)
    sources = [source for source in CAMERAS if source != camera]
    # Draw projections first, then the original 2D detection as white markers.
    errors = {}
    for source in sources:
        uv = projected[source, camera][index]
        good = visible_pixels(
            uv, depth_valid[source, camera][index]
            & (fused[f"{source}_weight"][index] > 0),
            native_width, native_height)
        draw_skeleton(panel, uv, good, SOURCE_COLORS[source], scale)
        common = good & observed_valid
        errors[source] = (float(np.median(np.linalg.norm(
            uv[common] - observed[common], axis=1))) if common.any() else None)
    draw_skeleton(panel, observed, observed_valid, OBSERVED_COLOR, scale)
    header = np.full((HEADER_HEIGHT, width, 3), 24, np.uint8)
    cv2.putText(header, f"{sequence} | {mode} | CAMERA {camera[-1]} | frame {frame} | {time_s:.2f} s",
                (16, 29), cv2.FONT_HERSHEY_SIMPLEX, .62, (245, 245, 245), 2,
                cv2.LINE_AA)
    cv2.circle(header, (23, 57), 6, OBSERVED_COLOR, -1, cv2.LINE_AA)
    cv2.putText(header, "2D observed", (38, 63), cv2.FONT_HERSHEY_SIMPLEX,
                .46, OBSERVED_COLOR, 1, cv2.LINE_AA)
    for position, source in zip((240, 570), sources):
        color = SOURCE_COLORS[source]
        cv2.circle(header, (position, 57), 6, color, -1, cv2.LINE_AA)
        detail = (f"{errors[source]:.0f} px" if errors[source] is not None
                  else "no shared joints")
        cv2.putText(header, f"C{source[-1]} 3D -> C{camera[-1]}: {detail}",
                    (position+15, 63), cv2.FONT_HERSHEY_SIMPLEX, .44,
                    color, 1, cv2.LINE_AA)
    return np.vstack((header, panel))


def open_encoder(path: Path, width: int, height: int, fps: float):
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", f"{fps:.8f}", "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", "-threads", "2", str(path)]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def pad_to_height(panel: np.ndarray, height: int) -> np.ndarray:
    """Keep the source aspect ratio when camera video sizes differ."""
    if panel.shape[0] > height:
        raise ValueError("Panel exceeds the common output height")
    return cv2.copyMakeBorder(panel, 0, height - panel.shape[0], 0, 0,
                              cv2.BORDER_CONSTANT, value=(24, 24, 24))


def render(sequence: str, mode: str, root: Path, out: Path, preview: Path,
           stride: int, max_frames: int | None, width: int,
           display_label: str | None = None,
           fused_path: Path | None = None,
           transform_path: Path | None = None,
           pose_path: Path | None = None) -> dict:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required")
    pose_source = pose_path or root / "poses" / f"{sequence}.npz"
    pose = load_npz(pose_source)
    fused = load_npz(fused_path or root / "samples" / sequence / mode / "fused.npz")
    frames, times = fused["frames"], fused["time_s"]
    if not np.array_equal(frames, pose["frames"]):
        raise ValueError("Pose and fusion frames differ")
    end = len(frames) if max_frames is None else min(len(frames), max_frames)
    selected = np.arange(0, end, stride)
    if len(selected) < 2:
        raise ValueError("Need at least two selected frames")
    fps = 1 / float(np.median(np.diff(times[selected])))
    transforms = transforms_for_mode(mode, sequence, root, len(frames),
                                     transform_path)
    projected, depth_valid = {}, {}
    for target in CAMERAS:
        matrix = np.load(root / "calibration" / f"{target}_K.npy")
        distortion = np.load(root / "calibration" / f"{target}_dist.npy")
        for source in CAMERAS:
            if source == target:
                continue
            uv, good = project_to_camera(
                fused[f"{source}_aligned_xyz"], target, transforms,
                matrix, distortion)
            projected[source, target] = uv
            depth_valid[source, target] = good
    paths = video_paths(sequence)
    captures = {camera: cv2.VideoCapture(str(paths[camera])) for camera in CAMERAS}
    if not all(capture.isOpened() for capture in captures.values()):
        raise FileNotFoundError("Could not open all three raw videos")
    native_sizes = {camera: (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                             int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                    for camera, capture in captures.items()}
    positions = {camera: 0 for camera in CAMERAS}
    last_images = {}
    unreadable = {camera: [] for camera in CAMERAS}
    out.parent.mkdir(parents=True, exist_ok=True)
    preview.parent.mkdir(parents=True, exist_ok=True)
    panel_height = max(round(height * width / native_width) + HEADER_HEIGHT
                       for native_width, height in native_sizes.values())
    panel_height += panel_height % 2
    encoder = open_encoder(out, 3 * width, panel_height, fps)
    try:
        for output_index, index in enumerate(selected):
            frame = int(frames[index])
            panels = []
            for camera in CAMERAS:
                capture = captures[camera]
                while positions[camera] < frame:
                    if not capture.grab():
                        break
                    positions[camera] += 1
                ok, image = capture.read() if positions[camera] == frame else (False, None)
                positions[camera] = frame + 1
                if not ok:
                    capture.release()
                    capture = cv2.VideoCapture(str(paths[camera]))
                    captures[camera] = capture
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = capture.read()
                if not ok:
                    unreadable[camera].append(frame)
                    image = last_images.get(camera)
                    if image is None:
                        frame_width, frame_height = native_sizes[camera]
                        image = np.full((frame_height, frame_width, 3), 24, np.uint8)
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame+1)
                else:
                    last_images[camera] = image
                panels.append(pad_to_height(draw_panel(
                    image, camera, int(index), frame, float(times[index]),
                    pose, fused, projected, depth_valid, width, sequence,
                    display_label or mode), panel_height))
            composed = np.hstack(panels)
            if output_index == 0 and not cv2.imwrite(str(preview), composed):
                raise RuntimeError(f"Cannot save preview {preview}")
            encoder.stdin.write(composed.tobytes())
            if (output_index+1) % 50 == 0 or output_index+1 == len(selected):
                print(f"Rendered {output_index+1}/{len(selected)} frames", flush=True)
    except Exception:
        encoder.kill()
        encoder.wait()
        raise
    finally:
        for capture in captures.values():
            capture.release()
    encoder.stdin.close()
    error = encoder.stderr.read().decode(errors="replace")
    if encoder.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {error}")
    return {"sequence": sequence, "mode": mode,
            "display_label": display_label or mode, "output": str(out),
            "preview": str(preview), "fps": fps, "stride": stride,
            "fused_input": str(fused_path or root / "samples" / sequence / mode / "fused.npz"),
            "pose_input": str(pose_source),
            "transform_input": str(transform_path) if transform_path else None,
            "video_frames": len(selected), "panel_order": list(CAMERAS),
            "colors_bgr": {"observed_2d": OBSERVED_COLOR, **SOURCE_COLORS},
            "unreadable_source_frames": unreadable,
            "description": "White = target MediaPipe 2D; cyan/amber/magenta = camera 1/2/3 3D projected into target view"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", nargs="?", default="J")
    parser.add_argument("--mode", choices=MODES, default="global_3d")
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--display-label", help="Label shown in each video panel")
    parser.add_argument("--fused", type=Path, help="Use a separately fused skeleton NPZ")
    parser.add_argument("--transforms", type=Path, help="Use a specific R/T NPZ")
    parser.add_argument("--pose", type=Path, help="Use a specific pose NPZ")
    args = parser.parse_args()
    if args.stride < 1 or args.width < 320 or args.width % 2:
        parser.error("--stride must be positive and --width must be even and at least 320")
    out = args.out or (args.root / "plots/videos" / args.sequence
                       / f"{visual_mode_name(args.mode)}_cross_camera_3d_to_2d_overlay.mp4")
    preview = args.preview or (args.root / "plots/quality" / args.sequence
                               / quality_filename(args.mode, "cross_camera_overlay_preview"))
    summary = render(args.sequence, args.mode, args.root, out, preview,
                     args.stride, args.max_frames, args.width,
                     args.display_label, args.fused, args.transforms, args.pose)
    summary_path = ((args.fused.parent if args.fused else
                     args.root / "samples" / args.sequence / args.mode)
                    / "cross_camera_overlay_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
