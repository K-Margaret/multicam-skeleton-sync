"""Fuse synchronized MediaPipe skeletons in camera 1 coordinates.

Saved R,t map camera 1 to camera 2: x2 = x1 @ R.T + t. The inverse
places camera 2 joints in camera 1 before visibility-weighted averaging.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMPARISON = ROOT / "outputs/binned_pose/analysis/four_pose_comparison"
MODES = ("global_3d", "filtered_global_3d", "frame_3d", "bin_3d",
         "sift", "bin_2d_sift")


def load_transforms(path: Path, mode: str, cache: dict,
                    bin_seconds: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a camera 1 to 2 rigid transform for every original frame."""
    frames = cache["frames"]
    count = len(frames)
    if mode != "bin_2d_sift":
        with np.load(path) as data:
            if not np.array_equal(data["frames"], frames):
                raise ValueError("Pose and transform frame indices differ")
            if not np.isclose(float(data["fps"]), float(cache["fps"])):
                raise ValueError("Pose and transform FPS differ")
            rotation = data[f"{mode}_R_12_per_frame"].copy()
            translation = data[f"{mode}_t_12_per_frame"].copy()
    else:
        bin_path = path
        with np.load(bin_path) as data:
            starts = data["bin_start_frames"]
            stops = data["bin_stop_frames_exclusive"]
            bin_rotations = data["bin_2d_sift_R_12"]
            units = data["bin_2d_sift_t_unit_12"]
        if (len(starts) != len(stops) or len(starts) != len(bin_rotations)
                or starts[0] != 0 or stops[-1] != count
                or not np.array_equal(starts[1:], stops[:-1])):
            raise ValueError("2D SIFT bins do not cover the pose cache exactly")
        rotation = np.full((count, 3, 3), np.nan)
        translation = np.full((count, 3), np.nan)
        source = cache["camera1_camera_xyz"]
        target = cache["camera2_camera_xyz"]
        mask = cache["fit_mask"]
        for start, stop, matrix, unit in zip(starts, stops, bin_rotations, units):
            unit = unit / np.linalg.norm(unit)
            pairs = mask[start:stop]
            if not pairs.any():
                raise ValueError(f"No paired body joints in bin {start}:{stop}")
            displacement = target[start:stop][pairs] - source[start:stop][pairs] @ matrix.T
            scale = float(np.median(displacement @ unit))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Nonpositive metric stereo scale in bin {start}:{stop}")
            rotation[start:stop] = matrix
            translation[start:stop] = scale * unit
    if rotation.shape != (count, 3, 3) or translation.shape != (count, 3):
        raise ValueError("Expected one (3,3) rotation and (3,) translation per frame")
    return rotation, translation


def fuse(cache: dict, rotation: np.ndarray, translation: np.ndarray,
         min_visibility: float = .5, include_face: bool = False) -> dict:
    """Average each joint using its two independent visibility scores.

    A joint seen by only one camera keeps that camera's coordinate. A joint
    seen by neither remains NaN. Invalid per-frame transforms also leave the
    camera 1 observation usable.
    """
    camera1 = np.asarray(cache["camera1_camera_xyz"], dtype=float)
    camera2 = np.asarray(cache["camera2_camera_xyz"], dtype=float)
    if camera1.shape != camera2.shape or camera1.ndim != 3 or camera1.shape[2] != 3:
        raise ValueError("Expected paired (frames, joints, 3) camera XYZ arrays")
    count, joints, _ = camera1.shape
    if rotation.shape != (count, 3, 3) or translation.shape != (count, 3):
        raise ValueError("Invalid per-frame transform dimensions")
    if not 0 <= min_visibility <= 1:
        raise ValueError("min_visibility must be between 0 and 1")
    valid_pose = np.isfinite(rotation).all((1, 2)) & np.isfinite(translation).all(1)
    aligned2 = np.full_like(camera2, np.nan)
    aligned2[valid_pose] = ((camera2[valid_pose] - translation[valid_pose, None, :])
                            @ rotation[valid_pose])
    weights = []
    for xyz, aligned, camera in ((camera1, camera1, "camera1"),
                                  (camera2, aligned2, "camera2")):
        visibility = np.asarray(cache[f"{camera}_visibility"], dtype=float)
        if visibility.shape != (count, joints):
            raise ValueError(f"Invalid {camera} visibility dimensions")
        usable = (np.isfinite(xyz).all(2) & np.isfinite(aligned).all(2)
                  & (xyz[:, :, 2] > 0) & np.isfinite(visibility)
                  & (visibility >= min_visibility))
        if not include_face:
            usable[:, :11] = False
        weights.append(np.where(usable, np.clip(visibility, 0., 1.), 0.))
    w1, w2 = weights
    total = w1 + w2
    fused = np.full_like(camera1, np.nan)
    numerator = w1[:, :, None] * np.where(np.isfinite(camera1), camera1, 0.)
    numerator += w2[:, :, None] * np.where(np.isfinite(aligned2), aligned2, 0.)
    np.divide(numerator, total[:, :, None], out=fused, where=total[:, :, None] > 0)
    residual = np.full((count, joints), np.nan)
    paired = (w1 > 0) & (w2 > 0)
    residual[paired] = np.linalg.norm(camera1[paired] - aligned2[paired], axis=1)
    return {"fused_xyz": fused, "camera1_xyz": camera1,
            "camera2_aligned_xyz": aligned2, "camera1_weight": w1,
            "camera2_weight": w2, "observation_count": (w1 > 0).astype(np.uint8)
            + (w2 > 0).astype(np.uint8), "paired_residual_m": residual,
            "R_12_per_frame": rotation, "t_12_per_frame": translation}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-mode", choices=("continuous", "reset_2s", "reset_5s", "image"),
                        default="continuous")
    parser.add_argument("--mode", choices=MODES, default="global_3d")
    parser.add_argument("--bin-seconds", type=int, choices=(2, 5),
                        help="Bin duration for bin_2d_sift")
    parser.add_argument("--pose", type=Path, help="Override pose cache .npz")
    parser.add_argument("--transforms", type=Path,
                        help="Override saved comparison transforms .npz")
    parser.add_argument("--out", type=Path, help="Output .npz path")
    parser.add_argument("--min-visibility", type=float, default=.5)
    parser.add_argument("--include-face", action="store_true")
    args = parser.parse_args()
    pose = args.pose or ROOT / f"outputs/binned_pose/{args.pose_mode}_pose.npz"
    bin_seconds = args.bin_seconds or (5 if args.pose_mode == "reset_5s" else 2)
    comparison_mode = {"reset_2s": "reset", "reset_5s": "reset"}.get(args.pose_mode,
                                                                  args.pose_mode)
    if args.pose_mode == "reset_5s" and args.mode not in ("global_3d", "bin_3d", "bin_2d_sift"):
        parser.error("reset_5s has saved 5 s global/bin 3D and bin 2D transforms only")
    transform_path = args.transforms or (
        ROOT / f"outputs/binned_pose/analysis/{bin_seconds}s_bin_transforms.npz"
        if args.mode == "bin_2d_sift" else
        ROOT / "outputs/binned_pose/analysis/5s_all_frame_3d_transforms.npz"
        if args.pose_mode == "reset_5s" else
        COMPARISON / f"{comparison_mode}_transforms.npz")
    label = f"{args.pose_mode}_{args.mode}"
    if args.mode == "bin_2d_sift":
        label += f"_{bin_seconds}s"
    out = args.out or ROOT / "outputs/fused_skeletons" / f"{label}.npz"
    with np.load(pose) as data:
        cache = {key: data[key].copy() for key in data.files}
    if args.pose_mode == "reset_5s" and args.mode != "bin_2d_sift":
        with np.load(transform_path) as data:
            suffix = "global_all_frame" if args.mode == "global_3d" else "bin_all_frame"
            rotation = data[f"reset_{suffix}_R_12"].copy()
            translation = data[f"reset_{suffix}_t_12"].copy()
            if rotation.ndim == 3:
                starts, stops = data["bin_start_frames"], data["bin_stop_frames_exclusive"]
                rotation = np.repeat(rotation, stops - starts, axis=0)
                translation = np.repeat(translation, stops - starts, axis=0)
            else:
                rotation = np.repeat(rotation[None], len(cache["frames"]), axis=0)
                translation = np.repeat(translation[None], len(cache["frames"]), axis=0)
    else:
        rotation, translation = load_transforms(transform_path, args.mode, cache,
                                                 bin_seconds)
    result = fuse(cache, rotation, translation, args.min_visibility,
                  args.include_face)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, frames=cache["frames"], fps=cache["fps"],
                        time_s=cache["frames"] / float(cache["fps"]),
                        mode=np.array(args.mode), pose_mode=np.array(args.pose_mode),
                        **result)
    selected_count = result["observation_count"] if args.include_face else result["observation_count"][:, 11:]
    counts = np.bincount(selected_count.ravel(), minlength=3)
    paired = result["paired_residual_m"]
    summary = {"pose": str(pose), "transforms": str(transform_path),
               "mode": args.mode, "pose_mode": args.pose_mode,
               "coordinate_frame": "camera1", "units": "metres",
               "min_visibility": args.min_visibility, "include_face": args.include_face,
               "frames": len(cache["frames"]), "joint_count": selected_count.shape[1],
               "joint_observations_by_camera_count": counts.tolist(),
               "paired_median_disagreement_m": float(np.nanmedian(paired)) if np.isfinite(paired).any() else None}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(out), **summary}, indent=2))


if __name__ == "__main__":
    main()
