"""Fit camera1-to-camera2/3 transforms from synchronized recording02 poses.

2D essential-matrix fits get their metric translation scale from 3D pose pairs.
Bin and frame modes are diagnostic pose-dependent registrations; global modes
represent the fixed physical camera arrangement.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rigid_registration import fit_rigid_ransac, mean_inlier_frame_poses  # noqa: E402
from estimate_stereo_pose_2d import fit_essential_pose  # noqa: E402
from evaluate_stereo_pose_projection import fit_translation_scale  # noqa: E402

MODES = ("global_3d", "filtered_global_3d", "bin_3d", "frame_3d",
         "global_2d", "bin_2d", "frame_2d", "global_2d_sift")


def _fit_2d(data, camera, selected, mask, calibration, iterations):
    matrices = {"camera1": np.load(calibration / "camera1_K.npy"),
                "camera2": np.load(calibration / f"{camera}_K.npy")}
    distortion = {"camera1": np.load(calibration / "camera1_dist.npy"),
                  "camera2": np.load(calibration / f"{camera}_dist.npy")}
    pairs = {"camera1": data["camera1_uv"][selected],
             "camera2": data[f"{camera}_uv"][selected]}
    good = mask[selected]
    if good.sum() < 8:
        raise ValueError("Too few paired 2D body joints")
    pairs = {key: value[good] for key, value in pairs.items()}
    result = fit_essential_pose(pairs, np.ones(len(pairs["camera1"]), bool),
                                matrices, distortion, threshold_px=12.,
                                max_iters=iterations)
    source = data["camera1_camera_xyz"][selected]
    target = data[f"{camera}_camera_xyz"][selected]
    scale = fit_translation_scale(source, target, good, result["rotation"],
                                  result["translation_unit"])
    return result["rotation"], scale * result["translation_unit"]


def fit_pair(data, camera, calibration, bin_frames=48):
    source = data["camera1_camera_xyz"]
    target = data[f"{camera}_camera_xyz"]
    count = len(source)
    mask = data[f"fit_mask_1{camera[-1]}"]
    if mask.sum() < 6:
        raise ValueError(f"Insufficient paired body poses for {camera}")
    poses = {mode: {"R": np.full((count, 3, 3), np.nan),
                    "t": np.full((count, 3), np.nan)} for mode in MODES}
    details = {}

    global_fit = fit_rigid_ransac(source[mask], target[mask],
                                  threshold_m=.15, iterations=600)
    for key, value in (("R", global_fit["rotation"]),
                       ("t", global_fit["translation"])):
        poses["global_3d"][key][:] = value
    details["global_3d"] = {"inliers": int(global_fit["inliers"].sum()),
                             "pairs": int(mask.sum()),
                             "inlier_rms_m": global_fit["inlier_rms_m"]}
    for start in range(0, count, bin_frames):
        stop = min(start + bin_frames, count)
        local = mask[start:stop]
        try:
            fit = fit_rigid_ransac(source[start:stop][local], target[start:stop][local],
                                   threshold_m=.15, iterations=250, seed=start)
            poses["bin_3d"]["R"][start:stop] = fit["rotation"]
            poses["bin_3d"]["t"][start:stop] = fit["translation"]
        except ValueError:
            poses["bin_3d"]["R"][start:stop] = global_fit["rotation"]
            poses["bin_3d"]["t"][start:stop] = global_fit["translation"]
    for frame in range(count):
        try:
            fit = fit_rigid_ransac(source[frame, mask[frame]],
                                   target[frame, mask[frame]],
                                   threshold_m=.15, iterations=50, seed=frame)
            poses["frame_3d"]["R"][frame] = fit["rotation"]
            poses["frame_3d"]["t"][frame] = fit["translation"]
        except ValueError:
            poses["frame_3d"]["R"][frame] = poses["bin_3d"]["R"][frame]
            poses["frame_3d"]["t"][frame] = poses["bin_3d"]["t"][frame]
    try:
        filtered = mean_inlier_frame_poses(poses["frame_3d"]["R"],
                                           poses["frame_3d"]["t"])
        poses["filtered_global_3d"]["R"][:] = filtered["rotation"]
        poses["filtered_global_3d"]["t"][:] = filtered["translation"]
        details["filtered_global_3d"] = {"accepted_frames": int(filtered["accepted_frames"].sum())}
    except ValueError:
        poses["filtered_global_3d"]["R"][:] = global_fit["rotation"]
        poses["filtered_global_3d"]["t"][:] = global_fit["translation"]
        details["filtered_global_3d"] = {"fallback": "global_3d"}

    selected = np.ones(count, bool)
    try:
        rotation, translation = _fit_2d(data, camera, selected, mask, calibration, 2000)
        details["global_2d"] = {"metric_scale_m": float(np.linalg.norm(translation))}
    except ValueError as exc:
        rotation, translation = global_fit["rotation"], global_fit["translation"]
        details["global_2d"] = {"fallback": "global_3d", "reason": str(exc)}
    poses["global_2d"]["R"][:] = rotation
    poses["global_2d"]["t"][:] = translation
    # SIFT is fitted separately from raw RT frames; this placeholder only
    # keeps local sample diagnostics complete. Fusion takes the RT SIFT pose.
    poses["global_2d_sift"]["R"][:] = rotation
    poses["global_2d_sift"]["t"][:] = translation
    details["global_2d_sift"] = {"fallback": "global_2d until RT SIFT fit is added"}
    for start in range(0, count, bin_frames):
        stop = min(start + bin_frames, count)
        chosen = np.zeros(count, bool)
        chosen[start:stop] = True
        try:
            rotation, translation = _fit_2d(data, camera, chosen, mask, calibration, 750)
        except ValueError:
            rotation = poses["global_2d"]["R"][0]
            translation = poses["global_2d"]["t"][0]
        poses["bin_2d"]["R"][start:stop] = rotation
        poses["bin_2d"]["t"][start:stop] = translation
    for frame in range(count):
        chosen = np.zeros(count, bool)
        chosen[frame] = True
        try:
            rotation, translation = _fit_2d(data, camera, chosen, mask, calibration, 250)
        except ValueError:
            rotation = poses["bin_2d"]["R"][frame]
            translation = poses["bin_2d"]["t"][frame]
        poses["frame_2d"]["R"][frame] = rotation
        poses["frame_2d"]["t"][frame] = translation
        if (frame + 1) % 100 == 0:
            print(f"{camera}: fitted {frame + 1}/{count} frames", flush=True)
    for mode in MODES:
        fitted = poses[mode]
        residual = np.linalg.norm(np.einsum("fij,fkj->fki", fitted["R"], source)
                                  + fitted["t"][:, None] - target, axis=2)
        values = residual[mask & np.isfinite(residual)]
        details.setdefault(mode, {})["paired_median_residual_m"] = (
            float(np.median(values)) if len(values) else None)
    return poses, details


def fit_file(cache: Path, calibration: Path, out: Path, bin_seconds=2.):
    with np.load(cache) as loaded:
        data = {key: loaded[key] for key in loaded.files}
    fps = float(data["fps"])
    bin_frames = max(1, round(bin_seconds * fps))
    arrays = {"fps": np.array(fps), "frames": data["frames"],
              "bin_frames": np.array(bin_frames)}
    summary = {"pose_cache": str(cache), "calibration": str(calibration),
               "fps": fps, "frames": len(data["frames"]),
               "bin_seconds": bin_seconds, "camera_pairs": {}}
    for camera in ("camera2", "camera3"):
        poses, details = fit_pair(data, camera, calibration, bin_frames)
        summary["camera_pairs"][f"camera1_to_{camera}"] = details
        for mode, fitted in poses.items():
            arrays[f"{camera}_{mode}_R"] = fitted["R"]
            arrays[f"{camera}_{mode}_t"] = fitted["t"]
        print(f"{camera} metrics: {json.dumps(details)}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs/recording02/poses/rt.npz")
    parser.add_argument("--calibration", type=Path, default=ROOT / "outputs/recording02/calibration")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/recording02/transforms/rt.npz")
    parser.add_argument("--bin-seconds", type=float, default=2.)
    args = parser.parse_args()
    fit_file(args.cache, args.calibration, args.out, args.bin_seconds)


if __name__ == "__main__":
    main()
