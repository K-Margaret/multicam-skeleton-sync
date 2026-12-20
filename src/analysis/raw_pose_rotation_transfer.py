"""Transfer raw MediaPipe poses by a framewise robust rotation and target placement.

For synchronized hip-centred world poses W_a and W_b, fit only R_ab in each
frame, then project R_ab W_a + p_b with camera b's intrinsics. The target's
own translation-only placement is p_b = camera_xyz_b - world_xyz_b. This is
an in-sample pose-transfer diagnostic, not an independent stereo calibration.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline.multicam_config import OUTPUT_ROOT
from src.registration.rigid_registration import rotation_angle_deg


CAMERAS = ("camera1", "camera2", "camera3")
PAIRS = (("camera1", "camera2"), ("camera1", "camera3"),
         ("camera2", "camera3"))


def fit_origin_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes with fixed hip origin and no fitted translation."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("Source and target must be matching (N, 3) arrays")
    if len(source) < 3 or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("At least three finite joints are required")
    if np.linalg.matrix_rank(source) < 2 or np.linalg.matrix_rank(target) < 2:
        raise ValueError("Joints must span at least a plane")
    u, _, vt = np.linalg.svd(source.T @ target)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ correction @ u.T


def fit_origin_rotation_ransac(source: np.ndarray, target: np.ndarray, *,
                               threshold_m: float = .15, iterations: int = 100,
                               min_inliers: int = 6, seed: int = 0) -> dict:
    """Origin-constrained RANSAC; SVD solves each candidate and the inlier refit."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError('Source and target must be matching (N, 3) arrays')
    if len(source) < min_inliers or min_inliers < 3 or threshold_m <= 0 or iterations < 1:
        raise ValueError('Invalid RANSAC sample count or settings')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('RANSAC inputs must be finite')
    rng = np.random.default_rng(seed)
    best_mask = None
    best_score = (-1, -np.inf)
    for _ in range(iterations):
        sample = rng.choice(len(source), 3, replace=False)
        try:
            rotation = fit_origin_rotation(source[sample], target[sample])
        except ValueError:
            continue
        residual = np.linalg.norm(source @ rotation.T - target, axis=1)
        inliers = residual <= threshold_m
        if inliers.sum() < min_inliers:
            continue
        score = (int(inliers.sum()), -float(np.mean(residual[inliers] ** 2)))
        if score > best_score:
            best_mask, best_score = inliers, score
    if best_mask is None:
        raise ValueError('No origin-constrained rotation has enough inliers')
    for _ in range(3):
        rotation = fit_origin_rotation(source[best_mask], target[best_mask])
        residual = np.linalg.norm(source @ rotation.T - target, axis=1)
        updated = residual <= threshold_m
        if updated.sum() < min_inliers or np.array_equal(updated, best_mask):
            break
        best_mask = updated
    rotation = fit_origin_rotation(source[best_mask], target[best_mask])
    residual = np.linalg.norm(source @ rotation.T - target, axis=1)
    return {'rotation': rotation, 'inliers': best_mask, 'residual_m': residual}


def placement_translation(world: np.ndarray, placed: np.ndarray,
                          valid: np.ndarray) -> np.ndarray:
    """Recover a translation-only placement, rejecting an R+t pose cache."""
    if valid.sum() < 3:
        raise ValueError("Too few valid target joints for placement")
    differences = placed[valid] - world[valid]
    translation = np.median(differences, axis=0)
    if np.max(np.linalg.norm(differences - translation, axis=1)) > 1e-4:
        raise ValueError("Pose cache is not translation-only placed")
    return translation


def evaluate(pose: dict, calibration: Path, visibility: float = .5, *,
             ransac_threshold_m: float = .15,
             ransac_iterations: int = 100) -> dict:
    count = len(pose["frames"])
    world = {c: np.asarray(pose[f"{c}_world_xyz"], float) for c in CAMERAS}
    placed = {c: np.asarray(pose[f"{c}_camera_xyz"], float) for c in CAMERAS}
    observed = {c: np.asarray(pose[f"{c}_uv"], float) for c in CAMERAS}
    visible = {c: np.asarray(pose[f"{c}_visibility"], float) for c in CAMERAS}
    matrices = {c: np.load(calibration / f"{c}_K.npy") for c in CAMERAS}
    distortions = {c: np.load(calibration / f"{c}_dist.npy") for c in CAMERAS}
    placements = {c: np.full((count, 3), np.nan) for c in CAMERAS}
    for c in CAMERAS:
        for frame in range(count):
            valid = (np.isfinite(world[c][frame]).all(1)
                     & np.isfinite(placed[c][frame]).all(1)
                     & (visible[c][frame] >= visibility))
            valid[:11] = False
            if valid.sum() >= 3:
                placements[c][frame] = placement_translation(
                    world[c][frame], placed[c][frame], valid)
    result = {"frames": pose["frames"], "fps": pose["fps"]}
    for c in CAMERAS:
        result[f"{c}_placement_t"] = placements[c]
    for pair_index, (first, second) in enumerate(PAIRS):
        key = f"{first}_to_{second}"
        rotations = np.full((count, 3, 3), np.nan)
        residual = np.full(count, np.nan)
        fit_counts = np.zeros(count, int)
        inlier_counts = np.zeros(count, int)
        for frame in range(count):
            good = (np.isfinite(world[first][frame]).all(1)
                    & np.isfinite(world[second][frame]).all(1)
                    & (visible[first][frame] >= visibility)
                    & (visible[second][frame] >= visibility))
            good[:11] = False
            fit_counts[frame] = good.sum()
            if good.sum() < 6:
                continue
            try:
                fitted = fit_origin_rotation_ransac(
                    world[first][frame, good], world[second][frame, good],
                    threshold_m=ransac_threshold_m, iterations=ransac_iterations,
                    seed=pair_index * 100000 + frame)
            except ValueError:
                continue
            rotation = fitted['rotation']
            rotations[frame] = rotation
            inlier_counts[frame] = int(fitted['inliers'].sum())
            residual[frame] = float(np.median(fitted['residual_m'][fitted['inliers']]))
        result[f"{key}_R"] = rotations
        result[f"{key}_raw_3d_median_residual_m"] = residual
        result[f"{key}_fit_joint_count"] = fit_counts
        result[f"{key}_inlier_joint_count"] = inlier_counts
        for source, target, rotation_series in (
                (first, second, rotations),
                (second, first, rotations.transpose(0, 2, 1))):
            direction = f"{source}_to_{target}"
            errors = np.full((count, 33), np.nan)
            projected = np.full((count, 33, 2), np.nan)
            for frame in range(count):
                if (not np.isfinite(rotation_series[frame]).all()
                        or not np.isfinite(placements[target][frame]).all()):
                    continue
                xyz = world[source][frame] @ rotation_series[frame].T
                xyz += placements[target][frame]
                good = (np.isfinite(xyz).all(1) & (xyz[:, 2] > 0)
                        & np.isfinite(observed[target][frame]).all(1)
                        & (visible[source][frame] >= visibility)
                        & (visible[target][frame] >= visibility))
                good[:11] = False
                if good.any():
                    image, _ = cv2.projectPoints(
                        xyz[good].reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                        matrices[target], distortions[target])
                    projected[frame, good] = image.reshape(-1, 2)
                    errors[frame, good] = np.linalg.norm(
                        projected[frame, good] - observed[target][frame, good], axis=1)
            result[f"{direction}_joint_error_px"] = errors
            result[f"{direction}_projected_uv"] = projected
            result[f"{direction}_median_px"] = np.array([
                np.median(row[np.isfinite(row)]) if np.isfinite(row).any()
                else np.nan for row in errors])
            result[f"{direction}_joint_count"] = np.isfinite(errors).sum(1)
    return result


def summarize(result: dict, sequence: str) -> dict:
    directions = [f"{a}_to_{b}" for a, b in PAIRS for a, b in ((a, b), (b, a))]
    summary = {"sequence": sequence, "frames": len(result["frames"]),
               "method": "framewise origin-constrained raw MediaPipe 3D RANSAC rotation, then target-camera placement and projection",
               "limitation": "The target placement and rotation use the evaluated frame and joints. Errors are in-sample agreement with MediaPipe 2D detections, not calibrated camera accuracy.",
               "directions": {}, "pairs": {}}
    for direction in directions:
        x = result[f"{direction}_joint_error_px"]
        valid = np.isfinite(x)
        summary["directions"][direction] = {
            "median_joint_error_px": float(np.median(x[valid])) if valid.any() else None,
            "scored_joints": int(valid.sum()),
            "scored_frames": int(valid.any(1).sum())}
    values = [v["median_joint_error_px"] for v in summary["directions"].values()
              if v["median_joint_error_px"] is not None]
    summary["mean_of_six_directional_medians_px"] = (
        float(np.mean(values)) if len(values) == 6 else None)
    for first, second in PAIRS:
        key = f"{first}_to_{second}"
        rotations = result[f"{key}_R"]
        valid = np.isfinite(rotations).all((1, 2))
        adjacent = [rotation_angle_deg(rotations[i - 1], rotations[i])
                    for i in range(1, len(rotations)) if valid[i - 1] and valid[i]]
        summary["pairs"][key] = {
            "fitted_frames": int(valid.sum()),
            "median_inlier_joints": float(np.median(result[f"{key}_inlier_joint_count"][valid])) if valid.any() else None,
            "median_raw_3d_residual_m": float(np.nanmedian(result[f"{key}_raw_3d_median_residual_m"])) if valid.any() else None,
            "median_adjacent_rotation_change_deg": float(np.median(adjacent)) if adjacent else None}
    return summary


def save(result: dict, summary: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "raw_pose_rotation_transfer.npz", **result)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    directions = list(summary["directions"])
    with (out / "frame_errors.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "time_s", *[f"{d}_median_px" for d in directions]])
        for i, frame in enumerate(result["frames"]):
            writer.writerow([int(frame), float(frame / result["fps"]),
                             *[result[f"{d}_median_px"][i] for d in directions]])
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for axis, (first, second) in zip(axes, PAIRS):
        for direction in (f"{first}_to_{second}", f"{second}_to_{first}"):
            axis.plot(result["frames"] / result["fps"],
                      result[f"{direction}_median_px"], label=direction, lw=.9)
        axis.set_ylabel("Median joint error (px)")
        axis.legend(fontsize=8)
        axis.grid(alpha=.2)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Framewise raw-pose rotation + target placement: cross-view error")
    fig.tight_layout()
    fig.savefig(out / "cross_view_error.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", help="Pose-cache sequence, e.g. J or K")
    parser.add_argument("--pose-root", type=Path, default=OUTPUT_ROOT / "poses")
    parser.add_argument("--pose", type=Path, help="Explicit translation-only pose NPZ")
    parser.add_argument("--calibration", type=Path, default=OUTPUT_ROOT / "calibration")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--visibility", type=float, default=.5)
    parser.add_argument("--ransac-threshold-m", type=float, default=.15)
    parser.add_argument("--ransac-iterations", type=int, default=100)
    args = parser.parse_args()
    if not 0 <= args.visibility <= 1:
        parser.error("--visibility must lie in [0, 1]")
    pose_path = args.pose or args.pose_root / f"{args.sequence}.npz"
    if args.pose is None:
        meta_path = args.pose_root / f"{args.sequence}.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if meta.get("pose_placement") != "translation_only":
            alternative = (OUTPUT_ROOT / "placement_comparison/translation_only/poses"
                           / f"{args.sequence}.npz")
            if not alternative.exists():
                parser.error("No translation-only pose cache is available")
            pose_path = alternative
    with np.load(pose_path) as loaded:
        pose = {key: loaded[key] for key in loaded.files}
    result = evaluate(pose, args.calibration, args.visibility,
                      ransac_threshold_m=args.ransac_threshold_m,
                      ransac_iterations=args.ransac_iterations)
    summary = summarize(result, args.sequence)
    summary['ransac_threshold_m'] = args.ransac_threshold_m
    summary['ransac_iterations_per_frame_pair'] = args.ransac_iterations
    summary["pose_source"] = str(pose_path)
    save(result, summary, args.out or OUTPUT_ROOT / "raw_pose_rotation_transfer" / args.sequence)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
