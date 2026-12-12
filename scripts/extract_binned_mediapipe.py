"""Extract comparable fresh MediaPipe skeletons with or without video history.

VIDEO-continuous uses one tracker per recording. VIDEO-reset creates a tracker
for each nonoverlapping time bin. IMAGE performs independent per-frame detection.
All modes decode the same original frames at the same inference resolution.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mediapipe_pose import (  # noqa: E402
    extract_all_poses, initialize_pose_model_new, mp_cache_to_camera_coords,
)
from project_independent_skeletons import (  # noqa: E402
    load_intrinsics, observed_pixels, video_info,
)

CAMERAS = ("camera1", "camera2")
JOINTS = 33


def frame_bins(frame_count: int, fps: float, seconds: float) -> list[tuple[int, int]]:
    """Partition original frame indices into nonoverlapping [start, stop) bins."""
    if frame_count < 1 or fps <= 0 or seconds <= 0:
        raise ValueError("Frame count, FPS, and bin duration must be positive")
    width = int(round(fps * seconds))
    if width < 1:
        raise ValueError("Bin duration is shorter than one frame")
    return [(start, min(start + width, frame_count))
            for start in range(0, frame_count, width)]


def extract_mode(video: Path, *, mode: str, frame_count: int, fps: float,
                 width: int, bins: list[tuple[int, int]]) -> dict:
    combined = {"landmarks_2d": {}, "landmarks_world": {},
                "frame_indices": [], "video_size": None}
    intervals = bins if mode == "reset" else [(0, frame_count)]
    for bin_index, (start, stop) in enumerate(intervals):
        landmarker = initialize_pose_model_new(1, is_video=(mode != "image"))
        try:
            cache = extract_all_poses(video, landmarker, target_fps=fps,
                                      target_width=width, max_frames=frame_count,
                                      start_frame=start, stop_frame=stop,
                                      independent_images=(mode == "image"))
        finally:
            landmarker.close()
        if cache["frame_indices"] != list(range(start, stop)):
            raise RuntimeError(f"Missing or duplicate frames in {video}, bin {start}:{stop}")
        for key in ("landmarks_2d", "landmarks_world"):
            combined[key].update(cache[key])
        combined["frame_indices"].extend(cache["frame_indices"])
        combined["video_size"] = cache["video_size"]
        print(f"{video.name} {mode}: completed segment {bin_index + 1}/{len(intervals)}",
              flush=True)
    if combined["frame_indices"] != list(range(frame_count)):
        raise RuntimeError(f"Incomplete frame coverage for {video}")
    return combined


def cache_to_arrays(cache: dict, matrix: np.ndarray, distortion: np.ndarray,
                    visibility_threshold: float,
                    placement: str = "rotation_translation") -> dict:
    count = len(cache["frame_indices"])
    pixels = np.full((count, JOINTS, 2), np.nan)
    world = np.full((count, JOINTS, 3), np.nan)
    camera_xyz = np.full((count, JOINTS, 3), np.nan)
    visibility = np.full((count, JOINTS), np.nan)
    coords, pnp_error_by_frame = mp_cache_to_camera_coords(
        cache, matrix, distortion, visibility_threshold, exclude_face=True,
        placement=placement)
    pnp_error = np.full(count, np.nan)
    for frame in cache["frame_indices"]:
        landmarks = cache["landmarks_2d"].get(frame)
        world_landmarks = cache["landmarks_world"].get(frame)
        if landmarks is not None and len(landmarks) == JOINTS:
            pixels[frame], _ = observed_pixels(cache, frame)
            visibility[frame] = [landmark["visibility"] for landmark in landmarks]
        if world_landmarks is not None and len(world_landmarks) == JOINTS:
            world[frame] = [[point[axis] for axis in ("x", "y", "z")]
                            for point in world_landmarks]
        if coords[frame] is not None:
            camera_xyz[frame] = coords[frame]
        pnp_error[frame] = pnp_error_by_frame[frame]
    error_key = "placement_error_px" if placement == "translation_only" else "pnp_error_px"
    return {"uv": pixels, "world_xyz": world, "camera_xyz": camera_xyz,
            "visibility": visibility, error_key: pnp_error}


def main() -> None:
    """Decode paired videos, extract one inference mode, and cache every frame."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("continuous", "reset", "image"), required=True)
    parser.add_argument("--bin-seconds", type=float, choices=(2., 5.),
                        help="Required for reset mode; bins have no overlap")
    parser.add_argument("--recordings", type=Path, default=ROOT / "assets/recordings")
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "outputs/video_camera_calibration")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/binned_pose")
    parser.add_argument("--inference-width", type=int, default=640)
    parser.add_argument("--visibility", type=float, default=.5)
    parser.add_argument("--camera2-calibration-width", type=int, default=1214)
    parser.add_argument("--max-frames", type=int, default=None,
                        help="For smoke tests; normal analysis uses all source frames")
    args = parser.parse_args()
    if args.mode == "reset" and args.bin_seconds is None:
        parser.error("--bin-seconds is required in reset mode")
    if args.mode != "reset" and args.bin_seconds is not None:
        parser.error("--bin-seconds applies only to reset mode")
    if args.inference_width < 16 or not 0 <= args.visibility <= 1:
        parser.error("Invalid inference width or visibility threshold")
    info = {camera: video_info(args.recordings / f"{camera}.mov")
            for camera in CAMERAS}
    fps = info["camera1"][0]
    if abs(fps - info["camera2"][0]) > .001 * fps:
        raise ValueError("Recordings must have matching frame rates")
    import cv2
    counts = {}
    for camera in CAMERAS:
        capture = cv2.VideoCapture(str(args.recordings / f"{camera}.mov"))
        counts[camera] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
    count = min(counts.values())
    if args.max_frames is not None:
        if args.max_frames < 1:
            parser.error("--max-frames must be positive")
        count = min(count, args.max_frames)
    # Reset mode starts a new MediaPipe VIDEO tracker at each bin boundary.
    bins = frame_bins(count, fps, args.bin_seconds) if args.mode == "reset" else [(0, count)]
    matrices, distortion = load_intrinsics(args.calibration,
                                           args.camera2_calibration_width,
                                           info["camera2"][1])
    arrays = {"frames": np.arange(count), "fps": np.array(fps),
              "bin_seconds": np.array(args.bin_seconds or 0.)}
    summary = {"mode": args.mode, "bin_seconds": args.bin_seconds,
               "fps": fps, "frames": count,
               "segments": [{"start_frame": start, "stop_frame_exclusive": stop}
                            for start, stop in bins],
               "inference_width": args.inference_width,
               "visibility_threshold": args.visibility,
               "cameras": {}}
    # Each camera contributes (F, 33, 2) pixel UV and (F, 33, 3) camera XYZ.
    for camera in CAMERAS:
        cache = extract_mode(args.recordings / f"{camera}.mov", mode=args.mode,
                             frame_count=count, fps=fps, width=args.inference_width,
                             bins=bins)
        converted = cache_to_arrays(cache, matrices[camera], distortion[camera],
                                    args.visibility)
        arrays.update({f"{camera}_{key}": value for key, value in converted.items()})
        summary["cameras"][camera] = {
            "detected_frames": int(np.isfinite(converted["world_xyz"][:, 11, 0]).sum()),
            "pnp_solved_frames": int(np.isfinite(converted["pnp_error_px"]).sum()),
            "mean_pnp_error_px": float(np.nanmean(converted["pnp_error_px"])),
        }
    # fit_mask is (F, 33), paired body joints only, shared by both cameras.
    visible = ((arrays["camera1_visibility"] >= args.visibility)
               & (arrays["camera2_visibility"] >= args.visibility))
    visible[:, :11] = False
    for camera in CAMERAS:
        visible &= np.isfinite(arrays[f"{camera}_camera_xyz"]).all(2)
        visible &= np.isfinite(arrays[f"{camera}_uv"]).all(2)
        visible &= arrays[f"{camera}_camera_xyz"][:, :, 2] > 0
    arrays["fit_mask"] = visible
    summary["paired_body_joints"] = int(visible.sum())
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = f"reset_{int(args.bin_seconds)}s" if args.mode == "reset" else args.mode
    np.savez_compressed(args.out / f"{suffix}_pose.npz", **arrays)
    (args.out / f"{suffix}_extraction.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
