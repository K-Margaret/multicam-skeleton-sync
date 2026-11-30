"""Fit one camera R,T by RANSAC over all frame-local body-part 3D matches.

Corresponding joint numbers first give a global RANSAC initialization. Within
each synchronized frame, mutual nearest neighbors are then found only inside
the same body part. A second RANSAC robustly fits one shared transform from
all those 3D pairs. A held-out-frame comparison precedes the all-frame fit.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from rigid_registration import fit_rigid_ransac, normalize_skeleton_scale_per_frame  # noqa: E402
from fit_body_part_icp import PARTS, projected_errors, summarize_errors  # noqa: E402
from project_independent_skeletons import load_intrinsics, video_info  # noqa: E402
from project_independent_skeletons_icp import render_videos, frame_rms  # noqa: E402

CAMERAS = ("camera1", "camera2")


def match_within_parts(source: np.ndarray, target: np.ndarray, mask: np.ndarray,
                       rotation: np.ndarray, translation: np.ndarray,
                       max_distance_m: float) -> dict:
    """Return mutual 3D neighbors within the same frame and named body part."""
    if (source.shape != target.shape or source.ndim != 3 or source.shape[2] != 3
            or mask.shape != source.shape[:2] or rotation.shape != (3, 3)
            or translation.shape != (3,) or max_distance_m <= 0):
        raise ValueError("Invalid 3D point clouds, mask, transform, or match radius")
    source_pairs, target_pairs = [], []
    source_joints, target_joints = [], []
    frame_indices, part_indices, distances = [], [], []
    for frame in range(len(source)):
        for part_index, indices in enumerate(PARTS.values()):
            source_ids = np.array([joint for joint in indices
                                   if mask[frame, joint]
                                   and np.isfinite(source[frame, joint]).all()], dtype=int)
            target_ids = np.array([joint for joint in indices
                                   if mask[frame, joint]
                                   and np.isfinite(target[frame, joint]).all()], dtype=int)
            if not len(source_ids) or not len(target_ids):
                continue
            source_points = source[frame, source_ids]
            target_points = target[frame, target_ids]
            transformed = source_points @ rotation.T + translation
            squared = ((transformed[:, None, :] - target_points[None, :, :]) ** 2).sum(axis=2)
            nearest_target = squared.argmin(axis=1)
            nearest_source = squared.argmin(axis=0)
            source_index = np.arange(len(source_ids))
            distance = np.sqrt(squared[source_index, nearest_target])
            keep = ((nearest_source[nearest_target] == source_index)
                    & (distance <= max_distance_m))
            if not np.any(keep):
                continue
            source_pairs.append(source_points[keep])
            target_pairs.append(target_points[nearest_target[keep]])
            source_joints.append(source_ids[keep])
            target_joints.append(target_ids[nearest_target[keep]])
            frame_indices.append(np.full(keep.sum(), frame, dtype=int))
            part_indices.append(np.full(keep.sum(), part_index, dtype=int))
            distances.append(distance[keep])
    if not source_pairs:
        raise ValueError("No mutual 3D matches within body parts")
    return {
        "source": np.concatenate(source_pairs),
        "target": np.concatenate(target_pairs),
        "source_joint": np.concatenate(source_joints),
        "target_joint": np.concatenate(target_joints),
        "frame_index": np.concatenate(frame_indices),
        "part_index": np.concatenate(part_indices),
        "distance_m": np.concatenate(distances),
    }


def fit_methods(source: np.ndarray, target: np.ndarray, mask: np.ndarray,
                selected: np.ndarray, initial_threshold_m: float,
                matched_threshold_m: float, max_distance_m: float,
                ransac_iters: int, matching_rounds: int) -> dict:
    source_fit, target_fit, mask_fit = source[selected], target[selected], mask[selected]
    labeled = fit_rigid_ransac(source_fit[mask_fit], target_fit[mask_fit],
                               threshold_m=initial_threshold_m,
                               iterations=ransac_iters)
    rotation, translation = labeled["rotation"], labeled["translation"]
    matched = None
    grouped = None
    for round_number in range(matching_rounds):
        matched = match_within_parts(source_fit, target_fit, mask_fit,
                                     rotation, translation, max_distance_m)
        grouped = fit_rigid_ransac(matched["source"], matched["target"],
                                   threshold_m=matched_threshold_m,
                                   iterations=ransac_iters)
        rotation, translation = grouped["rotation"], grouped["translation"]
        print(f"Match/RANSAC round {round_number + 1}: {len(matched['source'])} "
              f"part-restricted pairs, {int(grouped['inliers'].sum())} inliers",
              flush=True)
    return {"labeled_ransac": labeled, "grouped_ransac": grouped,
            "matched": matched}


def save_error_plot(out: Path, frames: np.ndarray, fps: float,
                    labeled: dict, grouped: dict) -> None:
    time_s = frames / fps
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, sharey=True)
    for axis, camera in zip(axes, CAMERAS):
        axis.plot(time_s, frame_rms(labeled["errors"][camera]),
                  label="Labeled-joint RANSAC", color="#6b7280", linewidth=1.1)
        axis.plot(time_s, frame_rms(grouped["errors"][camera]),
                  label="Part-matched global RANSAC", color="#2563eb", linewidth=1.1)
        axis.set_ylabel(f"{camera} body RMS (px)")
        axis.grid(alpha=0.3)
        axis.legend()
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("One global 3D R,T fitted by RANSAC across body parts and frames")
    fig.tight_layout()
    fig.savefig(out / "error_over_time.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=PROJECT / "outputs/independent_3d_fit_no_face/cross_camera_joints.npz")
    parser.add_argument("--recordings", type=Path, default=PROJECT / "assets/recordings")
    parser.add_argument("--calibration", type=Path,
                        default=PROJECT / "outputs/video_camera_calibration")
    parser.add_argument("--out", type=Path,
                        default=PROJECT / "outputs/body_part_global_ransac_pnp_no_face")
    parser.add_argument("--per-frame-scale", action="store_true")
    parser.add_argument("--holdout-modulo", type=int, default=5)
    parser.add_argument("--camera2-calibration-width", type=int, default=1214)
    parser.add_argument("--output-width", type=int, default=1280)
    parser.add_argument("--initial-threshold-m", type=float, default=0.15)
    parser.add_argument("--matched-threshold-m", type=float, default=0.10)
    parser.add_argument("--max-distance-m", type=float, default=0.20)
    parser.add_argument("--ransac-iters", type=int, default=2000)
    parser.add_argument("--matching-rounds", type=int, default=2)
    args = parser.parse_args()
    if (args.holdout_modulo < 3 or args.output_width < 2
            or args.initial_threshold_m <= 0 or args.matched_threshold_m <= 0
            or args.max_distance_m <= 0 or args.ransac_iters < 1
            or args.matching_rounds < 1):
        parser.error("Invalid RANSAC, matching, holdout, or output parameters")
    with np.load(args.input) as data:
        frames = data["frames"].astype(int)
        source = data["camera1_xyz"].copy()
        target = data["camera2_xyz"].copy()
        observed = {camera: data[f"{camera}_uv"].copy() for camera in CAMERAS}
        mask = data["fit_mask"].copy()
        if "pnp_face_excluded" not in data or not bool(data["pnp_face_excluded"]):
            raise ValueError("Input must be generated with --no-face at PnP stage")
    if len(frames) < args.holdout_modulo or np.any(np.diff(frames) <= 0):
        raise ValueError("Need sorted frames spanning the holdout split")
    if mask[:, :11].any() or mask.sum() < 6:
        raise ValueError("Only paired body joints 11-32 may enter the fit")
    info = {camera: video_info(args.recordings / f"{camera}.mov")
            for camera in CAMERAS}
    sizes = {camera: info[camera][1:] for camera in CAMERAS}
    matrices, distortion = load_intrinsics(
        args.calibration, args.camera2_calibration_width, sizes["camera2"][0])
    scales = np.ones(len(frames))
    centers = np.zeros((len(frames), 3))
    if args.per_frame_scale:
        normalized = normalize_skeleton_scale_per_frame(source, target, mask)
        source = normalized["normalized"]
        scales = normalized["scales"]
        centers = normalized["centers"]
    training = np.arange(len(frames)) % args.holdout_modulo != 0
    validation = ~training
    print(f"Fitting {training.sum()} frames; holding out {validation.sum()} frames",
          flush=True)
    kwargs = {"initial_threshold_m": args.initial_threshold_m,
              "matched_threshold_m": args.matched_threshold_m,
              "max_distance_m": args.max_distance_m,
              "ransac_iters": args.ransac_iters,
              "matching_rounds": args.matching_rounds}
    train_fit = fit_methods(source, target, mask, training, **kwargs)
    train_errors = {method: projected_errors(
        source, target, observed, mask, train_fit, method,
        scales, centers, matrices, distortion)
        for method in ("labeled_ransac", "grouped_ransac")}
    validation_metrics = {method: summarize_errors(result["errors"], validation)
                          for method, result in train_errors.items()}
    print("Held-out body RMS (px): " + json.dumps({
        method: {camera: values[camera]["body_rms_px"] for camera in CAMERAS}
        for method, values in validation_metrics.items()}), flush=True)

    print("Refitting one R,T on all frames", flush=True)
    final_fit = fit_methods(source, target, mask,
                            np.ones(len(frames), dtype=bool), **kwargs)
    final_errors = {method: projected_errors(
        source, target, observed, mask, final_fit, method,
        scales, centers, matrices, distortion)
        for method in ("labeled_ransac", "grouped_ransac")}
    final_metrics = {method: summarize_errors(result["errors"],
                                                np.ones(len(frames), dtype=bool))
                     for method, result in final_errors.items()}
    matched = final_fit["matched"]
    grouped = final_fit["grouped_ransac"]
    summary = {
        "method": "one global rigid R,T; within-body-part mutual-neighbor 3D matches; RANSAC over all paired frames",
        "frames": len(frames),
        "train_frames": int(training.sum()),
        "validation_frames": int(validation.sum()),
        "holdout_rule": f"every {args.holdout_modulo}th frame",
        "per_frame_scale": args.per_frame_scale,
        "pnp_face_excluded": True,
        "body_parts": PARTS,
        "parameters": {"initial_threshold_m": args.initial_threshold_m,
                       "matched_threshold_m": args.matched_threshold_m,
                       "max_distance_m": args.max_distance_m,
                       "ransac_iters": args.ransac_iters,
                       "matching_rounds": args.matching_rounds},
        "initial_labeled_correspondences": int(mask.sum()),
        "initial_labeled_inliers": int(final_fit["labeled_ransac"]["inliers"].sum()),
        "matched_pairs": int(len(matched["source"])),
        "matched_pairs_per_part": {
            name: int((matched["part_index"] == index).sum())
            for index, name in enumerate(PARTS)},
        "matched_ransac_inliers": int(grouped["inliers"].sum()),
        "matched_ransac_inlier_rms_m": grouped["inlier_rms_m"],
        "validation_fit_metrics": validation_metrics,
        "all_frame_refit_metrics": final_metrics,
        "rotation_camera1_to_camera2": grouped["rotation"].tolist(),
        "translation_camera1_to_camera2": grouped["translation"].tolist(),
        "interpretation": "The final grouped RANSAC uses matches from all frames and yields one shared camera R,T. Validation fits omit every fifth frame, but temporally adjacent frames remain correlated. Per-frame scaling, when enabled, is a diagnostic normalization rather than physical camera calibration. Pixel errors use MediaPipe 2D detections as reference.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    save_error_plot(args.out, frames, info["camera1"][0],
                    final_errors["labeled_ransac"], final_errors["grouped_ransac"])
    arrays = {"frames": frames, "camera1_xyz_fit": source,
              "camera2_xyz": target, "part_names": np.array(list(PARTS)),
              "matched_source_xyz": matched["source"],
              "matched_target_xyz": matched["target"],
              "matched_source_joint": matched["source_joint"],
              "matched_target_joint": matched["target_joint"],
              "matched_frame_index": matched["frame_index"],
              "matched_part_index": matched["part_index"],
              "matched_ransac_inliers": grouped["inliers"],
              "R_12": grouped["rotation"], "t_12": grouped["translation"],
              "scale_factors_camera1_to_camera2": scales,
              "camera1_body_centers": centers}
    for camera in CAMERAS:
        arrays[f"{camera}_uv"] = observed[camera]
        arrays[f"{camera}_projected"] = final_errors["grouped_ransac"]["projected"][camera]
        arrays[f"{camera}_error_px"] = final_errors["grouped_ransac"]["errors"][camera]
        arrays[f"{camera}_valid"] = final_errors["grouped_ransac"]["valid"][camera]
    np.savez_compressed(args.out / "cross_camera_joints.npz", **arrays)
    step = float(np.median(np.diff(frames))) if len(frames) > 1 else 1.0
    render_videos(args.recordings, args.out, frames, info["camera1"][0] / step,
                  sizes, observed, final_errors["grouped_ransac"]["projected"],
                  final_errors["grouped_ransac"]["valid"], args.output_width,
                  method_label="part-matched global RANSAC",
                  file_suffix="grouped_ransac")
    print(f"Saved global grouped-RANSAC results in {args.out}", flush=True)


if __name__ == "__main__":
    main()
