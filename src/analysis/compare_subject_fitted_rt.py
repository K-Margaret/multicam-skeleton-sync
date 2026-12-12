"""Compare a subject-fitted global camera R/T with the reference fit."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline.multicam_config import OUTPUT_ROOT
from src.fusion.fuse_multicam import default_fixed_transforms, fuse_three
from src.registration.multicam_fit import fit_global_camera_transforms, paired_body_mask
from src.analysis.plot_multicam_quality import (calculate_errors, load_npz,
                                      save_error_plot, transforms_for_mode)


from src.registration.rigid_registration import fit_rigid_ransac, rotation_angle_deg

CAMERAS = ("camera1", "camera2", "camera3")
PAIRS = (("camera1", "camera2"), ("camera1", "camera3"),
         ("camera2", "camera3"))


def fit_on_subject(pose: dict, pose_path: Path,
                   out: Path) -> tuple[dict, dict]:
    arrays, details = fit_global_camera_transforms(pose)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    out.with_suffix(".json").write_text(json.dumps({
        "pose_source": str(pose_path),
        "method": "global rigid 3D RANSAC on synchronized body landmarks",
        "threshold_m": .15, "iterations": 600, "camera_pairs": details},
        indent=2) + "\n")
    return arrays, details


def disagreement(fused: dict) -> dict:
    values = {}
    for first, second in PAIRS:
        valid = ((fused[f"{first}_weight"] > 0)
                 & (fused[f"{second}_weight"] > 0))
        distance = np.linalg.norm(fused[f"{first}_aligned_xyz"]
                                  - fused[f"{second}_aligned_xyz"], axis=2)
        values[f"{first}_to_{second}"] = float(np.nanmedian(distance[valid]))
    return values


def comparison_plot(old_error: dict, new_error: dict, path: Path,
                    sequence: str) -> None:
    keys = list(old_error)
    old = [np.nanmedian(old_error[key]["all_joint_px"]) for key in keys]
    new = [np.nanmedian(new_error[key]["all_joint_px"]) for key in keys]
    labels = [key.replace("camera", "C").replace("_to_", "→")
              .replace("_mean", " mean").replace("_", " ") for key in keys]
    locations = np.arange(len(keys))
    fig, axis = plt.subplots(figsize=(13, 7), constrained_layout=True)
    axis.barh(locations - .19, old, height=.38, color="#7b8fa8",
              label="R/T-recording global fit")
    axis.barh(locations + .19, new, height=.38, color="#d58a45",
              label=f"{sequence}-derived global fit")
    axis.set_yticks(locations, labels)
    axis.invert_yaxis()
    axis.set_xlabel(f"Median cross-camera pixel error on {sequence}")
    axis.set_title(f"{sequence} · cross-camera projection with two global camera R/T fits")
    axis.grid(axis="x", alpha=.22)
    axis.set_axisbelow(True)
    axis.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def temporal_holdout(pose: dict, baseline_error: dict,
                     calibration: Path) -> dict:
    """Fit on one half and evaluate cross-camera pixels on the other."""
    count = len(pose["frames"])
    midpoint = count // 2
    selections = {
        "first_half_fit_second_half_test": (np.arange(count) < midpoint,
                                            np.arange(count) >= midpoint),
        "second_half_fit_first_half_test": (np.arange(count) >= midpoint,
                                            np.arange(count) < midpoint)}
    results = {}
    fits = {}
    for label, (train, test) in selections.items():
        arrays = {}
        for camera in CAMERAS[1:]:
            mask = paired_body_mask(pose, camera) & train[:, None]
            fit = fit_rigid_ransac(
                pose["camera1_camera_xyz"][mask],
                pose[f"{camera}_camera_xyz"][mask],
                threshold_m=.15, iterations=600)
            arrays[f"{camera}_global_3d_R"] = fit["rotation"][None]
            arrays[f"{camera}_global_3d_t"] = fit["translation"][None]
        fits[label] = arrays
        fused = fuse_three(pose, arrays, "global_3d")
        transforms = {
            camera: (np.repeat(arrays[f"{camera}_global_3d_R"], count, axis=0),
                     np.repeat(arrays[f"{camera}_global_3d_t"], count, axis=0))
            for camera in CAMERAS[1:]}
        error = calculate_errors(pose, fused, transforms, calibration)
        results[label] = {
            "train_frames": int(train.sum()), "test_frames": int(test.sum()),
            "cross_camera_pixel_error": {key: {
                "rt_recording_median_px": float(np.nanmedian(
                    baseline_error[key]["all_joint_px"][test])),
                "j_half_fit_median_px": float(np.nanmedian(
                    error[key]["all_joint_px"][test]))}
                for key in error}}
    first, second = fits.values()
    results["between_half_fit_change"] = {
        camera: {
            "rotation_difference_deg": rotation_angle_deg(
                first[f"{camera}_global_3d_R"][0],
                second[f"{camera}_global_3d_R"][0]),
            "translation_vector_difference_m": float(np.linalg.norm(
                first[f"{camera}_global_3d_t"][0]
                - second[f"{camera}_global_3d_t"][0]))}
        for camera in CAMERAS[1:]}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", nargs="?", default="J")
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--pose", type=Path)
    parser.add_argument("--baseline-fused", type=Path)
    parser.add_argument("--baseline-transforms", type=Path)
    parser.add_argument("--fit-label", default="subject_fitted",
                        help="Name used for fitted outputs (for example j_fitted)")
    args = parser.parse_args()
    root = args.root
    sequence = args.sequence
    calibration = root / "calibration"
    pose_path = args.pose or root / "poses" / f"{sequence}.npz"
    pose = load_npz(pose_path)
    label = args.fit_label
    out = root / "samples" / sequence / f"{label}_global_3d"
    transforms_path = out / "transforms.npz"
    rt_subject, fit_details = fit_on_subject(pose, pose_path, transforms_path)
    fused_subject = fuse_three(pose, rt_subject, "global_3d")
    fused_path = out / "fused.npz"
    np.savez_compressed(fused_path, **fused_subject)
    transforms_subject = transforms_for_mode(
        "global_3d", sequence, root, len(pose["frames"]), transforms_path)
    error_subject = calculate_errors(pose, fused_subject,
                                     transforms_subject, calibration)
    quality = root / "plots/quality" / sequence
    quality_plot = quality / f"3d_global_{label}_cross_camera_pixel_error.png"
    save_error_plot(sequence, f"global_3d · {sequence}-fitted R/T",
                    fused_subject, error_subject,
                    quality_plot, out / "cross_camera_pixel_error.csv")

    fused_rt = load_npz(args.baseline_fused or
                        root / "samples" / sequence / "global_3d/fused.npz")
    transforms_rt = transforms_for_mode(
        "global_3d", sequence, root, len(pose["frames"]), args.baseline_transforms)
    error_rt = calculate_errors(pose, fused_rt, transforms_rt, calibration)
    comparison = quality / f"3d_global_{label}_vs_rt_recording_comparison.png"
    comparison_plot(error_rt, error_subject, comparison, sequence)
    transform_change = {}
    for camera in CAMERAS[1:]:
        rotation_rt = transforms_rt[camera][0][0]
        translation_rt = transforms_rt[camera][1][0]
        rotation_subject = rt_subject[f"{camera}_global_3d_R"][0]
        translation_subject = rt_subject[f"{camera}_global_3d_t"][0]
        transform_change[camera] = {
            "rotation_difference_deg": rotation_angle_deg(rotation_rt, rotation_subject),
            "translation_vector_difference_m": float(np.linalg.norm(
                translation_rt - translation_subject))}
    cross = {key: {
        "rt_recording_median_px": float(np.nanmedian(error_rt[key]["all_joint_px"])),
        "subject_fitted_median_px": float(np.nanmedian(error_subject[key]["all_joint_px"]))}
        for key in error_rt}
    summary = {"sequence": sequence,
               "fit_source": str(pose_path),
               "baseline_transform_source": str(args.baseline_transforms or
                   default_fixed_transforms(root / "poses", root, sequence)),
               "subject_transform_source": str(transforms_path),
               "subject_fit": fit_details, "transform_change": transform_change,
               "cross_camera_pixel_error": cross,
               "temporal_holdout": temporal_holdout(pose, error_rt, calibration),
               "median_3d_joint_separation_m": {
                   "rt_recording": disagreement(fused_rt),
                   "subject_fitted": disagreement(fused_subject)},
               "fused": str(fused_path), "quality_plot": str(quality_plot),
               "comparison_plot": str(comparison),
               "interpretation_limit": "Subject-derived R/T is fitted and evaluated on the same poses; lower error does not by itself prove the cameras moved."}
    (out / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
