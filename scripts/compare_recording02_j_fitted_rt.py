"""Fit global camera R/T on J poses and compare with the RT-recording fit."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from extract_recording02_poses import ROOT
from fuse_recording02 import fuse_three
from plot_recording02_quality import (calculate_errors, load_npz,
                                      save_error_plot, transforms_for_mode)


sys.path.insert(0, str(ROOT / "src"))
from rigid_registration import fit_rigid_ransac, rotation_angle_deg  # noqa: E402

CAMERAS = ("camera1", "camera2", "camera3")
PAIRS = (("camera1", "camera2"), ("camera1", "camera3"),
         ("camera2", "camera3"))


def fit_on_j(pose: dict, out: Path) -> tuple[dict, dict]:
    arrays = {"frames": pose["frames"], "fps": pose["fps"]}
    details = {}
    source = pose["camera1_camera_xyz"]
    for camera in CAMERAS[1:]:
        mask = pose[f"fit_mask_1{camera[-1]}"]
        fit = fit_rigid_ransac(source[mask],
                               pose[f"{camera}_camera_xyz"][mask],
                               threshold_m=.15, iterations=600)
        arrays[f"{camera}_global_3d_R"] = fit["rotation"][None]
        arrays[f"{camera}_global_3d_t"] = fit["translation"][None]
        details[camera] = {"paired_joints": int(mask.sum()),
                           "inliers": int(fit["inliers"].sum()),
                           "inlier_rms_m": float(fit["inlier_rms_m"])}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    out.with_suffix(".json").write_text(json.dumps({
        "pose_source": str(ROOT / "outputs/recording02/poses/J.npz"),
        "method": "global rigid 3D RANSAC on synchronized J body landmarks",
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


def comparison_plot(old_error: dict, new_error: dict, path: Path) -> None:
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
              label="J-derived global fit")
    axis.set_yticks(locations, labels)
    axis.invert_yaxis()
    axis.set_xlabel("Median cross-camera pixel error on J")
    axis.set_title("J · cross-camera projection with two global camera R/T fits")
    axis.grid(axis="x", alpha=.22)
    axis.set_axisbelow(True)
    axis.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def temporal_holdout(pose: dict, baseline_error: dict,
                     calibration: Path) -> dict:
    """Fit on one half of J and evaluate cross-camera pixels on the other."""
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
            mask = pose[f"fit_mask_1{camera[-1]}"] & train[:, None]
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
    root = ROOT / "outputs/recording02"
    calibration = root / "calibration"
    pose = load_npz(root / "poses/J.npz")
    out = root / "samples/J/j_fitted_global_3d"
    transforms_path = out / "transforms.npz"
    rt_j, fit_details = fit_on_j(pose, transforms_path)
    fused_j = fuse_three(pose, rt_j, "global_3d")
    fused_path = out / "fused.npz"
    np.savez_compressed(fused_path, **fused_j)
    transforms_j = transforms_for_mode(
        "global_3d", "J", root, len(pose["frames"]), transforms_path)
    error_j = calculate_errors(pose, fused_j, transforms_j, calibration)
    quality = root / "plots/quality/J"
    quality_plot = quality / "3d_global_j_fitted_cross_camera_pixel_error.png"
    save_error_plot("J", "global_3d · J-fitted R/T", fused_j, error_j,
                    quality_plot, out / "cross_camera_pixel_error.csv")

    fused_rt = load_npz(root / "samples/J/global_3d/fused.npz")
    transforms_rt = transforms_for_mode("global_3d", "J", root, len(pose["frames"]))
    error_rt = calculate_errors(pose, fused_rt, transforms_rt, calibration)
    comparison = quality / "3d_global_j_fitted_vs_rt_recording_comparison.png"
    comparison_plot(error_rt, error_j, comparison)
    rt_arrays = load_npz(root / "placement_comparison/translation_only/transforms/rt.npz")
    transform_change = {}
    for camera in CAMERAS[1:]:
        rotation_rt = rt_arrays[f"{camera}_global_3d_R"][0]
        translation_rt = rt_arrays[f"{camera}_global_3d_t"][0]
        rotation_j = rt_j[f"{camera}_global_3d_R"][0]
        translation_j = rt_j[f"{camera}_global_3d_t"][0]
        transform_change[camera] = {
            "rotation_difference_deg": rotation_angle_deg(rotation_rt, rotation_j),
            "translation_vector_difference_m": float(np.linalg.norm(
                translation_rt - translation_j))}
    cross = {key: {
        "rt_recording_median_px": float(np.nanmedian(error_rt[key]["all_joint_px"])),
        "j_fitted_median_px": float(np.nanmedian(error_j[key]["all_joint_px"]))}
        for key in error_rt}
    summary = {"sequence": "J", "pose_placement": "translation_only",
               "fit_source": str(root / "poses/J.npz"),
               "baseline_transform_source": str(root / "placement_comparison/translation_only/transforms/rt.npz"),
               "j_transform_source": str(transforms_path),
               "j_fit": fit_details, "transform_change": transform_change,
               "cross_camera_pixel_error": cross,
               "temporal_holdout": temporal_holdout(pose, error_rt, calibration),
               "median_3d_joint_separation_m": {
                   "rt_recording": disagreement(fused_rt),
                   "j_fitted": disagreement(fused_j)},
               "fused": str(fused_path), "quality_plot": str(quality_plot),
               "comparison_plot": str(comparison),
               "interpretation_limit": "J-derived R/T is fitted and evaluated on the same J poses; lower error does not by itself prove the cameras moved."}
    (out / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
