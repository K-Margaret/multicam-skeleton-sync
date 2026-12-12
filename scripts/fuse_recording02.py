"""Fuse three synchronized skeletons in camera 1 coordinates for every pose mode."""

import argparse
import json
from pathlib import Path

import numpy as np

from extract_recording02_poses import ROOT, SEQUENCES
from fit_recording02_transforms import MODES, fit_file


def fuse_three(cache, transforms, mode, visibility=.5):
    frames = cache["frames"]
    count = len(frames)
    aligned = []
    weights = []
    for camera in ("camera1", "camera2", "camera3"):
        xyz = cache[f"{camera}_camera_xyz"].astype(float)
        if camera != "camera1":
            rotation = transforms[f"{camera}_{mode}_R"]
            translation = transforms[f"{camera}_{mode}_t"]
            if len(rotation) != count:
                # RT global estimates are constant for an arbitrary sample length.
                rotation = np.repeat(rotation[:1], count, axis=0)
                translation = np.repeat(translation[:1], count, axis=0)
            xyz = np.einsum("fji,fkj->fki", rotation,
                            xyz - translation[:, None, :])
        vis = cache[f"{camera}_visibility"]
        original = cache[f"{camera}_camera_xyz"]
        good = (np.isfinite(xyz).all(2) & np.isfinite(original).all(2)
                & (original[:, :, 2] > 0) & np.isfinite(vis) & (vis >= visibility))
        good[:, :11] = False
        aligned.append(xyz)
        weights.append(np.where(good, vis, 0.))
    stacked = np.stack(aligned)
    stacked_weights = np.stack(weights)
    numerator = (np.where(np.isfinite(stacked), stacked, 0.)
                 * stacked_weights[:, :, :, None]).sum(0)
    total = stacked_weights.sum(0)
    fused = np.divide(numerator, total[:, :, None],
                      out=np.full_like(numerator, np.nan), where=total[:, :, None] > 0)
    result = {"frames": frames, "fps": cache["fps"],
              "time_s": frames / float(cache["fps"]),
              "fused_xyz": fused, "observation_count": (stacked_weights > 0).sum(0)}
    for index, camera in enumerate(("camera1", "camera2", "camera3")):
        result[f"{camera}_aligned_xyz"] = aligned[index]
        result[f"{camera}_weight"] = weights[index]
    return result


def process_sample(sequence, pose_root, rt_transforms, out_root,
                   calibration, visibility=.5):
    pose_path = pose_root / f"{sequence}.npz"
    with np.load(pose_path) as loaded:
        cache = {key: loaded[key] for key in loaded.files}
    with np.load(rt_transforms) as loaded:
        rt = {key: loaded[key] for key in loaded.files}
    sample_dir = out_root / sequence
    local_path = sample_dir / "local_transforms.npz"
    if not local_path.exists():
        fit_file(pose_path, calibration, local_path)
    with np.load(local_path) as loaded:
        local = {key: loaded[key] for key in loaded.files}
    summary = {"sequence": sequence, "frames": len(cache["frames"]),
               "fixed_camera_transform_source": str(rt_transforms),
               "local_pose_transform_source": str(local_path),
               "modes": {}}
    for mode in MODES:
        source = rt if mode in ("global_3d", "filtered_global_3d", "global_2d",
                                "global_2d_sift") else local
        result = fuse_three(cache, source, mode, visibility)
        out = sample_dir / mode / "fused.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **result)
        counts = np.bincount(result["observation_count"][:, 11:].ravel(), minlength=4)
        disagreements = []
        for first, second in (("camera1", "camera2"), ("camera1", "camera3"),
                              ("camera2", "camera3")):
            both = (result[f"{first}_weight"] > 0) & (result[f"{second}_weight"] > 0)
            differences = np.linalg.norm(result[f"{first}_aligned_xyz"]
                                         - result[f"{second}_aligned_xyz"], axis=2)
            disagreements.append(float(np.median(differences[both])) if both.any() else None)
        summary["modes"][mode] = {"fused_path": str(out),
                                   "observation_counts_0_to_3": counts.tolist(),
                                   "median_pairwise_disagreement_m_12_13_23": disagreements,
                                   "complete_body_frames": int(np.isfinite(
                                       result["fused_xyz"][:, 11:]).all((1, 2)).sum())}
        print(f"{sequence} {mode}: {summary['modes'][mode]}", flush=True)
    (sample_dir / "fusion_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", choices=SEQUENCES[1:])
    parser.add_argument("--pose-root", type=Path, default=ROOT / "outputs/recording02/poses")
    parser.add_argument("--rt-transforms", type=Path,
                        help="Defaults to J's translation-only R/T for J, standard R/T otherwise")
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "outputs/recording02/calibration")
    parser.add_argument("--out-root", type=Path,
                        default=ROOT / "outputs/recording02/samples")
    parser.add_argument("--visibility", type=float, default=.5)
    args = parser.parse_args()
    rt_transforms = args.rt_transforms or (
        ROOT / "outputs/recording02/placement_comparison/translation_only/transforms/rt.npz"
        if args.sequence == "J" else
        ROOT / "outputs/recording02/transforms/rt.npz")
    process_sample(args.sequence, args.pose_root, rt_transforms,
                   args.out_root, args.calibration, args.visibility)


if __name__ == "__main__":
    main()
