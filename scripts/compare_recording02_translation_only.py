"""Compare per-frame PnP R+t with camera-aligned, translation-only placement.

Reuses saved MediaPipe world/2D landmarks, so no video inference is repeated.
The alternative is stored separately and never overwrites the original poses.
"""

import argparse
import csv
import json
from pathlib import Path
import shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from extract_recording02_poses import ROOT
from fuse_recording02 import fuse_three
from plot_recording02_quality import (calculate_errors, load_npz,
                                      quality_filename, save_error_plot)


CAMERAS = ("camera1", "camera2", "camera3")
SAMPLES = ("J", "K", "M", "Y", "J-Dance")


def project(xyz: np.ndarray, matrix: np.ndarray,
            distortion: np.ndarray) -> np.ndarray:
    image, _ = cv2.projectPoints(xyz.reshape(-1, 1, 3), np.zeros(3),
                                 np.zeros(3), matrix, distortion)
    return image.reshape(-1, 2)


def place_translation_only(pose: dict, camera: str, matrix: np.ndarray,
                           distortion: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fit only t per frame, with MediaPipe world's rotation fixed to identity."""
    world = pose[f"{camera}_world_xyz"]
    observed = pose[f"{camera}_uv"]
    visibility = pose[f"{camera}_visibility"]
    original = pose[f"{camera}_camera_xyz"]
    placed = np.full_like(original, np.nan)
    old_error, new_error = [], []
    for frame in range(len(world)):
        good = (np.isfinite(world[frame]).all(1)
                & np.isfinite(observed[frame]).all(1)
                & (visibility[frame] > .5))
        good[:11] = False
        if good.sum() < 6 or not np.isfinite(original[frame]).all():
            continue
        xyz, uv = world[frame, good], observed[frame, good]
        old_error.extend(np.linalg.norm(
            project(original[frame, good], matrix, distortion) - uv, axis=1))
        initial = np.mean(original[frame, 23:25] - world[frame, 23:25], axis=0)
        min_depth = max(.01, -float(np.min(xyz[:, 2])) + .01)
        initial[2] = max(initial[2], min_depth + .01)

        def residual(translation):
            return (project(xyz + translation, matrix, distortion) - uv).ravel()

        fit = least_squares(
            residual, initial,
            bounds=([-np.inf, -np.inf, min_depth], [np.inf] * 3),
            loss="soft_l1", f_scale=15., max_nfev=100)
        placed[frame] = world[frame] + fit.x
        new_error.extend(np.linalg.norm(
            project(placed[frame, good], matrix, distortion) - uv, axis=1))

    def second_difference_m(xyz):
        # A high-frequency motion proxy, not a pure measurement-noise estimate.
        values = np.linalg.norm(
            xyz[2:, 11:] - 2*xyz[1:-1, 11:] + xyz[:-2, 11:], axis=2)
        return float(np.nanmedian(values))

    metrics = {"solved_frames": int(np.isfinite(placed[:, 0, 0]).sum()),
               "own_view_median_error_px": {
                   "rotation_and_translation": float(np.median(old_error)),
                   "translation_only": float(np.median(new_error))},
               "body_joint_second_difference_m": {
                   "rotation_and_translation": second_difference_m(original),
                   "translation_only": second_difference_m(placed)}}
    return placed, metrics


def alternative_pose(source: Path, destination: Path,
                     calibration: Path) -> tuple[dict, dict]:
    pose = load_npz(source)
    metrics = {}
    for camera in CAMERAS:
        matrix = np.load(calibration / f"{camera}_K.npy")
        distortion = np.load(calibration / f"{camera}_dist.npy")
        pose[f"{camera}_camera_xyz"], metrics[camera] = place_translation_only(
            pose, camera, matrix, distortion)
        placed = pose[f"{camera}_camera_xyz"]
        observed = pose[f"{camera}_uv"]
        visible = pose[f"{camera}_visibility"] > .5
        visible[:, :11] = False
        error = np.full(len(placed), np.nan)
        for frame in range(len(placed)):
            good = (visible[frame] & np.isfinite(placed[frame]).all(1)
                    & np.isfinite(observed[frame]).all(1))
            if good.any():
                error[frame] = float(np.mean(np.linalg.norm(
                    project(placed[frame, good], matrix, distortion)
                    - observed[frame, good], axis=1)))
        pose.pop(f"{camera}_pnp_error_px", None)
        pose[f"{camera}_placement_error_px"] = error
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **pose)
    return pose, metrics


def valid_pair(pose: dict, first: str, second: str) -> np.ndarray:
    good = np.ones(pose[f"{first}_camera_xyz"].shape[:2], bool)
    for camera in (first, second):
        xyz = pose[f"{camera}_camera_xyz"]
        good &= (np.isfinite(xyz).all(2) & (xyz[:, :, 2] > 0)
                 & np.isfinite(pose[f"{camera}_uv"]).all(2)
                 & (pose[f"{camera}_visibility"] >= .5))
    good[:, :11] = False
    return good


def fit_rt_global(pose: dict, destination: Path) -> tuple[dict, dict]:
    from sys import path as python_path
    python_path.insert(0, str(ROOT / "src"))
    from rigid_registration import fit_rigid_ransac

    arrays = {"frames": pose["frames"], "fps": pose["fps"]}
    summary = {}
    source = pose["camera1_camera_xyz"]
    for camera in CAMERAS[1:]:
        mask = valid_pair(pose, "camera1", camera)
        fit = fit_rigid_ransac(source[mask],
                               pose[f"{camera}_camera_xyz"][mask],
                               threshold_m=.15, iterations=600)
        arrays[f"{camera}_global_3d_R"] = np.repeat(
            fit["rotation"][None], len(source), axis=0)
        arrays[f"{camera}_global_3d_t"] = np.repeat(
            fit["translation"][None], len(source), axis=0)
        summary[camera] = {"paired_joints": int(mask.sum()),
                           "inliers": int(fit["inliers"].sum()),
                           "inlier_rms_m": fit["inlier_rms_m"]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    return arrays, summary


def save_comparison_plot(comparison: dict, path: Path) -> None:
    samples = list(comparison["samples"])
    old, new = [], []
    for metric in ("own_view_median_error_px", "body_joint_second_difference_m",
                   "cross_camera_median_px"):
        old_row, new_row = [], []
        for sample in samples:
            details = comparison["samples"][sample]
            if metric == "cross_camera_median_px":
                values = [value for key, value in details[metric].items()
                          if "_mean_to_" not in key]
            else:
                values = [value[metric] for value in details["placement"].values()]
            old_row.append(float(np.median(
                [value["rotation_and_translation"] for value in values])))
            new_row.append(float(np.median(
                [value["translation_only"] for value in values])))
        old.append(old_row)
        new.append(new_row)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    titles = ("Own-view reprojection", "Body-joint second difference",
              "Cross-camera reprojection")
    units = ("Median pixel error", "Median second difference (m)",
             "Median pixel error")
    x = np.arange(len(samples))
    for index, axis in enumerate(axes):
        axis.bar(x-.18, old[index], width=.36, color="#5279a9", label="R+t PnP")
        axis.bar(x+.18, new[index], width=.36, color="#d58a45",
                 label="Translation only")
        axis.set_xticks(x, samples)
        axis.set_title(titles[index])
        axis.set_ylabel(units[index])
        axis.grid(axis="y", alpha=.22)
        axis.set_axisbelow(True)
    axes[0].legend(loc="upper left")
    fig.suptitle("Pose placement comparison · global 3D R/T refitted for each method")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/recording02")
    parser.add_argument("--samples", nargs="+", choices=SAMPLES, default=SAMPLES)
    args = parser.parse_args()
    root = args.root
    alternative = root / "placement_comparison/translation_only"
    calibration = root / "calibration"
    (alternative / "calibration").mkdir(parents=True, exist_ok=True)
    for camera in CAMERAS:
        for suffix in ("K", "dist"):
            shutil.copy2(calibration / f"{camera}_{suffix}.npy",
                         alternative / "calibration" / f"{camera}_{suffix}.npy")
    rt_pose, rt_placement = alternative_pose(
        root / "poses/rt.npz", alternative / "poses/rt.npz", calibration)
    rt_transforms, rt_fit = fit_rt_global(
        rt_pose, alternative / "comparison_transforms/rt.npz")
    comparison = {"method": {
        "baseline": "Per-frame R+t from solvePnPRansac and iterative refinement",
        "alternative": "Per-frame t only; MediaPipe world rotation fixed to identity; soft-L1 15 px",
        "camera_alignment": "Global 3D R+t refitted on RT recording for each placement method",
        "jitter_metric": "Median norm of frame-to-frame second difference across body joints (m); includes real motion",
        "cross_camera_metric": "Median Euclidean pixel error over visible body joints on J/K/M/Y/J-Dance"},
        "rt_placement": rt_placement, "rt_global_fit": rt_fit, "samples": {}}
    rows = []
    for sample in args.samples:
        old_pose_path = root / "placement_comparison/rotation_translation/poses" / f"{sample}.npz"
        if not old_pose_path.exists():
            old_pose_path = root / "poses" / f"{sample}.npz"
        old_fused_path = root / "placement_comparison/rotation_translation/samples" / sample / "global_3d/fused.npz"
        if not old_fused_path.exists():
            old_fused_path = root / "samples" / sample / "global_3d/fused.npz"
        old_pose = load_npz(old_pose_path)
        new_pose, placement = alternative_pose(
            old_pose_path,
            alternative / "poses" / f"{sample}.npz", calibration)
        old_fused = load_npz(old_fused_path)
        new_fused = fuse_three(new_pose, rt_transforms, "global_3d")
        new_fused_path = alternative / "samples" / sample / "global_3d/fused.npz"
        new_fused_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(new_fused_path, **new_fused)
        baseline_rt = load_npz(root / "transforms/rt.npz")
        frame_count = len(old_pose["frames"])
        baseline_transforms = {
            camera: (np.repeat(baseline_rt[f"{camera}_global_3d_R"][:1],
                               frame_count, axis=0),
                     np.repeat(baseline_rt[f"{camera}_global_3d_t"][:1],
                               frame_count, axis=0))
            for camera in CAMERAS[1:]}
        original_error = calculate_errors(
            old_pose, old_fused, baseline_transforms, calibration)
        alternative_transforms = {
            camera: (np.repeat(rt_transforms[f"{camera}_global_3d_R"][:1],
                               len(new_pose["frames"]), axis=0),
                     np.repeat(rt_transforms[f"{camera}_global_3d_t"][:1],
                               len(new_pose["frames"]), axis=0))
            for camera in CAMERAS[1:]}
        alternative_error = calculate_errors(
            new_pose, new_fused, alternative_transforms, calibration)
        cross = {key: {
            "rotation_and_translation": float(np.nanmedian(original_error[key]["all_joint_px"])),
            "translation_only": float(np.nanmedian(alternative_error[key]["all_joint_px"]))}
            for key in original_error}
        save_error_plot(
            sample, "translation_only_global_3d", new_fused, alternative_error,
            root / "plots/quality" / sample
                 / quality_filename("translation_only_global_3d",
                                    "cross_camera_pixel_error"),
            alternative / "samples" / sample / "global_3d/cross_camera_pixel_error.csv")
        comparison["samples"][sample] = {"placement": placement,
                                           "cross_camera_median_px": cross,
                                           "alternative_fused": str(new_fused_path)}
        for camera, details in placement.items():
            rows.append([sample, camera, "own_view_median_px",
                         *details["own_view_median_error_px"].values()])
            rows.append([sample, camera, "body_joint_second_difference_m",
                         *details["body_joint_second_difference_m"].values()])
        for key, values in cross.items():
            rows.append([sample, key, "cross_camera_median_px", *values.values()])
        print(f"Compared {sample}: {sum(v['translation_only'] < v['rotation_and_translation'] for v in cross.values())}/9 cross-camera errors improved", flush=True)
    destination = root / "placement_comparison"
    (destination / "summary.json").write_text(json.dumps(comparison, indent=2) + "\n")
    with (destination / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample", "camera_or_direction", "metric",
                         "rotation_and_translation", "translation_only"))
        writer.writerows(rows)
    save_comparison_plot(
        comparison, root / "plots/quality/pose_placement_translation_only_comparison.png")
    print(f"Saved {destination / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
