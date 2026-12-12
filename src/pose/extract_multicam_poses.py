"""Extract synchronized MediaPipe 3D poses from any configured camera triplet."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.pose.extract_binned_mediapipe import cache_to_arrays, extract_mode
from src.pipeline.multicam_config import (CAMERAS, LAYOUT, MODEL_PATH, OUTPUT_ROOT, RECORDINGS,
                             VIDEO_MANIFEST, video_paths)
from src.pose.project_independent_skeletons import video_info
from src.pose.cpu_pose_landmarker import CPUPoseLandmarker


def valid_body(arrays: dict, camera: str, visibility: float) -> np.ndarray:
    xyz = arrays[f"{camera}_camera_xyz"]
    good = ((arrays[f"{camera}_visibility"] >= visibility)
            & np.isfinite(xyz).all(2) & (xyz[:, :, 2] > 0)
            & np.isfinite(arrays[f"{camera}_uv"]).all(2))
    good[:, :11] = False
    return good


def extract_cpu(video: Path, count: int, width: int,
                model_path: Path | None = None) -> dict:
    """Run bundled MediaPipe detector and landmarker with LiteRT CPU."""
    capture = cv2.VideoCapture(str(video))
    native_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    native_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    model = CPUPoseLandmarker(model_path or MODEL_PATH)
    cache = {"landmarks_2d": {}, "landmarks_world": {},
             "frame_indices": list(range(count)),
             "video_size": (native_width, native_height), "decode_failures": []}
    scale = min(1., width / native_width)
    shape = (round(native_width * scale), round(native_height * scale))
    for frame in range(count):
        ok, image = capture.read()
        if not ok:
            print(f"Unreadable {video.name} frame {frame}; retaining a missing pose", flush=True)
            cache["landmarks_2d"][frame] = None
            cache["landmarks_world"][frame] = None
            cache["decode_failures"].append(frame)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame + 1)
            continue
        if scale < 1:
            image = cv2.resize(image, shape, interpolation=cv2.INTER_AREA)
        detected = model.detect(image)
        if detected is None:
            cache["landmarks_2d"][frame] = None
            cache["landmarks_world"][frame] = None
        else:
            xy, xyz, vis = detected
            cache["landmarks_2d"][frame] = [
                {"x": float(x), "y": float(y), "z": 0., "visibility": float(v)}
                for (x, y), v in zip(xy, vis)]
            cache["landmarks_world"][frame] = [
                {"x": float(x), "y": float(y), "z": float(z)} for x, y, z in xyz]
        if (frame + 1) % 100 == 0 or frame + 1 == count:
            print(f"{video.name}: inferred {frame + 1}/{count}", flush=True)
    capture.release()
    return cache


def extract_sequence(sequence: str, calibration: Path, out: Path,
                     inference_width: int, visibility: float,
                     max_frames: int | None = None, backend: str = "cpu",
                     placement: str = "translation_only",
                     videos: dict[str, Path] | None = None,
                     model_path: Path | None = None) -> dict:
    videos = videos or video_paths(sequence)
    metadata = {camera: video_info(video) for camera, video in videos.items()}
    fps = metadata["camera1"][0]
    if any(abs(info[0] - fps) > .005 * fps for info in metadata.values()):
        raise ValueError(f"Frame-rate mismatch in {sequence}: {metadata}")
    counts = {}
    for camera, video in videos.items():
        capture = cv2.VideoCapture(str(video))
        counts[camera] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
    count = min(counts.values())
    if max_frames is not None:
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        count = min(count, max_frames)
    arrays = {"frames": np.arange(count), "fps": np.array(fps)}
    summary = {"sequence": sequence,
               "video_paths": {camera: str(video) for camera, video in videos.items()},
               "original_frame_counts": counts, "processed_frames": count,
               "fps": fps, "inference_width": inference_width,
               "visibility_threshold": visibility, "backend": backend,
               "pose_placement": placement, "cameras": {}}
    for camera, video in videos.items():
        matrix = np.load(calibration / f"{camera}_K.npy")
        distortion = np.load(calibration / f"{camera}_dist.npy")
        cache = (extract_cpu(video, count, inference_width, model_path) if backend == "cpu"
                 else extract_mode(video, mode="continuous", frame_count=count, fps=fps,
                                   width=inference_width, bins=[(0, count)]))
        converted = cache_to_arrays(cache, matrix, distortion, visibility,
                                    placement=placement)
        arrays.update({f"{camera}_{key}": value for key, value in converted.items()})
        valid = valid_body(arrays, camera, visibility)
        error_key = "placement_error_px" if placement == "translation_only" else "pnp_error_px"
        error = converted[error_key]
        summary["cameras"][camera] = {
            "unreadable_video_frames": cache.get("decode_failures", []),
            "detected_frames": int(np.isfinite(converted["world_xyz"][:, 11, 0]).sum()),
            "placement_solved_frames": int(np.isfinite(error).sum()),
            "median_placement_error_px": (float(np.nanmedian(error))
                                           if np.isfinite(error).any() else None),
            "visible_body_joint_observations": int(valid.sum())}
        print(f"{sequence} {camera}: "
              f"{summary['cameras'][camera]['placement_solved_frames']}/{count} placed frames",
              flush=True)
    for camera in ("camera2", "camera3"):
        mask = valid_body(arrays, "camera1", visibility) & valid_body(arrays, camera, visibility)
        arrays[f"fit_mask_1{camera[-1]}"] = mask
        summary[f"paired_body_joints_1{camera[-1]}"] = int(mask.sum())
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(out), **summary}, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", help="Sequence key in the selected video layout")
    parser.add_argument("--calibration", type=Path,
                        default=OUTPUT_ROOT / "calibration")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--inference-width", type=int, default=640)
    parser.add_argument("--visibility", type=float, default=.5)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--backend", choices=("cpu", "mediapipe"), default="cpu")
    parser.add_argument("--placement", choices=("rotation_translation", "translation_only"),
                        default="translation_only")
    parser.add_argument("--layout", choices=("recording02", "camera_directories", "manifest"),
                        default=LAYOUT)
    parser.add_argument("--recordings", type=Path, default=RECORDINGS)
    parser.add_argument("--video-manifest", type=Path,
                        default=Path(VIDEO_MANIFEST) if VIDEO_MANIFEST else None)
    parser.add_argument("--model", type=Path,
                        default=MODEL_PATH)
    for camera in CAMERAS:
        parser.add_argument(f"--{camera}-video", type=Path)
    args = parser.parse_args()
    if args.inference_width < 16 or not 0 <= args.visibility <= 1:
        parser.error("Invalid inference width or visibility threshold")
    explicit = {camera: getattr(args, f"{camera}_video") for camera in CAMERAS}
    if any(path is not None for path in explicit.values()):
        if not all(path is not None for path in explicit.values()):
            parser.error("Specify all three --cameraN-video paths together")
        videos = explicit
    else:
        videos = video_paths(args.sequence, layout=args.layout,
                             recordings=args.recordings,
                             manifest=args.video_manifest)
    out = args.out or OUTPUT_ROOT / "poses" / f"{args.sequence}.npz"
    extract_sequence(args.sequence, args.calibration, out, args.inference_width,
                     args.visibility, args.max_frames, args.backend,
                     args.placement, videos, args.model)


if __name__ == "__main__":
    main()
