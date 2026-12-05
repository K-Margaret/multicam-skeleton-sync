"""Test whether still, nonoverlapping time bins yield stabler stereo 3D fits.

RANSAC estimates one camera1-to-camera2 rigid R,T from training frames in
each bin. One global R,T is fitted from the union of those training frames.
Both are scored on the same held-out frames and paired body joints. Continuous
VIDEO, tracker-reset VIDEO, and independent IMAGE detections use a common mask.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rigid_registration import fit_rigid_ransac  # noqa: E402
from extract_binned_mediapipe import frame_bins  # noqa: E402
from estimate_stereo_pose_2d import load_camera_matrices  # noqa: E402

CAMERAS = ("camera1", "camera2")
LEG_BONES = ((23, 25), (25, 27), (24, 26), (26, 28))
MODES = ("continuous", "reset", "image")


def load_cache(path: Path) -> dict:
    with np.load(path) as data:
        result = {key: data[key].copy() for key in data.files}
    frames = result["frames"]
    if not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError(f"Expected every original frame in {path}")
    if result["fit_mask"].shape != (len(frames), 33):
        raise ValueError(f"Invalid paired joint mask in {path}")
    return result


def rotation_angle_deg(rotation: np.ndarray, reference: np.ndarray) -> float:
    cosine = np.clip((np.trace(rotation @ reference.T) - 1.) / 2., -1., 1.)
    return float(np.degrees(np.arccos(cosine)))


def torso_length_px(uv: np.ndarray) -> np.ndarray:
    shoulder = np.mean(uv[:, [11, 12]], axis=1)
    hip = np.mean(uv[:, [23, 24]], axis=1)
    return np.linalg.norm(shoulder - hip, axis=1)


def motion_series(cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """Use 2D movement per second in apparent torso lengths, not 3D poses."""
    count = len(cache["frames"])
    fps = float(cache["fps"])
    body = np.full((2, count), np.nan)
    legs = np.full((2, count), np.nan)
    for camera_index, camera in enumerate(CAMERAS):
        uv = cache[f"{camera}_uv"]
        visibility = cache[f"{camera}_visibility"]
        length = torso_length_px(uv)
        for frame in range(1, count):
            if not np.isfinite(length[frame]) or length[frame] <= 1:
                continue
            displacement = np.linalg.norm(uv[frame] - uv[frame - 1], axis=1)
            valid = (np.isfinite(displacement)
                     & (visibility[frame] >= .5) & (visibility[frame - 1] >= .5))
            for output, joints in ((body, np.arange(11, 33)),
                                   (legs, np.arange(25, 33))):
                selected = joints[valid[joints]]
                if len(selected) >= 3:
                    output[camera_index, frame] = float(
                        np.median(displacement[selected]) * fps / length[frame])
    def camera_mean(values: np.ndarray) -> np.ndarray:
        finite = np.isfinite(values)
        count = finite.sum(axis=0)
        mean = np.full(values.shape[1], np.nan)
        available = count > 0
        mean[available] = np.nansum(values[:, available], axis=0) / count[available]
        return mean

    return camera_mean(body), camera_mean(legs)


def hip_depth_motion_series(cache: dict) -> np.ndarray:
    """Diagnostic from PnP 3D; it does not determine the still/moving labels."""
    count = len(cache["frames"])
    fps = float(cache["fps"])
    rates = np.full((2, count), np.nan)
    for index, camera in enumerate(CAMERAS):
        depth = np.mean(cache[f"{camera}_camera_xyz"][:, [23, 24], 2], axis=1)
        rates[index, 1:] = np.abs(np.diff(depth)) * fps
    finite = np.isfinite(rates)
    observations = finite.sum(axis=0)
    result = np.full(count, np.nan)
    valid = observations > 0
    result[valid] = np.nansum(rates[:, valid], axis=0) / observations[valid]
    return result


def leg_quality(cache: dict, start: int, stop: int) -> dict:
    lengths = {}
    relative_deviations = []
    for camera in CAMERAS:
        xyz = cache[f"{camera}_world_xyz"]
        length = np.column_stack([
            np.linalg.norm(xyz[:, first] - xyz[:, second], axis=1)
            for first, second in LEG_BONES])
        length[~np.isfinite(length)] = np.nan
        reference = np.nanmedian(length, axis=0)
        relative = np.abs(length[start:stop] / reference - 1.)
        relative_deviations.append(relative)
        lengths[camera] = length[start:stop]
    one, two = lengths["camera1"], lengths["camera2"]
    with np.errstate(divide="ignore", invalid="ignore"):
        disagreement = 2 * np.abs(one - two) / (one + two)
    return {
        "leg_bone_deviation_from_camera_median_pct": float(
            100 * np.nanmedian(np.concatenate(relative_deviations))),
        "leg_bone_between_camera_disagreement_pct": float(
            100 * np.nanmedian(disagreement)),
    }


def project_pose(cache: dict, frames: np.ndarray, rotation: np.ndarray,
                 translation: np.ndarray, matrices: dict,
                 distortion: dict) -> tuple[dict, dict]:
    source = cache["camera1_camera_xyz"][frames]
    target = cache["camera2_camera_xyz"][frames]
    transformed = {"camera1": (target - translation) @ rotation,
                   "camera2": source @ rotation.T + translation}
    projected, positive = {}, {}
    for camera in CAMERAS:
        xyz = transformed[camera]
        pixels = np.full(xyz.shape[:2] + (2,), np.nan)
        good = np.isfinite(xyz).all(2) & (xyz[:, :, 2] > 0)
        if good.any():
            uv, _ = cv2.projectPoints(xyz[good], np.zeros(3), np.zeros(3),
                                      matrices[camera], distortion[camera])
            pixels[good] = uv.reshape(-1, 2)
        projected[camera], positive[camera] = pixels, good
    return projected, positive


def compare_poses(cache: dict, reference: dict, frames: np.ndarray,
                  mask: np.ndarray, local: dict, global_fit: dict,
                  matrices: dict, distortion: dict) -> dict:
    local_uv, local_good = project_pose(cache, frames, local["rotation"],
                                        local["translation"], matrices, distortion)
    global_uv, global_good = project_pose(cache, frames, global_fit["rotation"],
                                          global_fit["translation"], matrices, distortion)
    scores = {}
    for label, uv_reference in (("own", cache), ("continuous", reference)):
        for camera in CAMERAS:
            observed = uv_reference[f"{camera}_uv"][frames]
            valid = (mask[frames] & local_good[camera] & global_good[camera]
                     & np.isfinite(observed).all(2))
            if not valid.any():
                raise ValueError(f"No common held-out body joints for {camera}")
            for name, prediction in (("local", local_uv), ("global", global_uv)):
                residual = np.linalg.norm(prediction[camera][valid] - observed[valid], axis=1)
                scores[f"{name}_{label}_{camera}_rms_px"] = float(
                    np.sqrt(np.mean(residual ** 2)))
            scores[f"{label}_{camera}_observations"] = int(valid.sum())
        for name in ("local", "global"):
            totals = [(scores[f"{name}_{label}_{camera}_rms_px"] ** 2,
                       scores[f"{label}_{camera}_observations"])
                      for camera in CAMERAS]
            scores[f"{name}_{label}_combined_rms_px"] = float(np.sqrt(
                sum(rms2 * count for rms2, count in totals)
                / sum(count for _, count in totals)))
    source = cache["camera1_camera_xyz"][frames]
    target = cache["camera2_camera_xyz"][frames]
    for name, pose in (("local", local), ("global", global_fit)):
        residual = np.linalg.norm(source @ pose["rotation"].T
                                  + pose["translation"] - target, axis=2)
        scores[f"{name}_holdout_3d_rms_m"] = float(np.sqrt(
            np.mean(residual[mask[frames]] ** 2)))
    return scores


def mode_delta(cache: dict, reference: dict, start: int, stop: int,
               mask: np.ndarray) -> dict:
    metrics = {}
    for camera in CAMERAS:
        selected = mask[start:stop]
        uv_diff = np.linalg.norm(
            cache[f"{camera}_uv"][start:stop]
            - reference[f"{camera}_uv"][start:stop], axis=2)
        world_diff = np.linalg.norm(
            cache[f"{camera}_world_xyz"][start:stop]
            - reference[f"{camera}_world_xyz"][start:stop], axis=2)
        metrics[f"{camera}_uv_change_from_continuous_median_px"] = float(
            np.median(uv_diff[selected]))
        metrics[f"{camera}_world_change_from_continuous_median_m"] = float(
            np.median(world_diff[selected]))
    return metrics


def quartile_labels(scores: np.ndarray) -> list[str]:
    if not np.isfinite(scores).all() or len(scores) < 4:
        raise ValueError("Need at least four finite bin motion scores")
    count = max(1, int(np.ceil(len(scores) / 4)))
    order = np.argsort(scores)
    labels = ["middle"] * len(scores)
    for index in order[:count]:
        labels[index] = "still"
    for index in order[-count:]:
        labels[index] = "moving"
    return labels


def median_or_none(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def summarize_rows(rows: list[dict], modes: tuple[str, ...]) -> dict:
    summary = {}
    for mode in modes:
        subset = [row for row in rows if row["mode"] == mode]
        classes = {}
        for label in ("still", "middle", "moving"):
            selected = [row for row in subset if row["motion_class"] == label]
            classes[label] = {key: median_or_none([row[key] for row in selected])
                              for key in ("local_own_combined_rms_px",
                                          "global_own_combined_rms_px",
                                          "local_continuous_combined_rms_px",
                                          "rotation_to_feature_deg",
                                          "rotation_to_board_deg",
                                          "hip_depth_motion_m_per_s",
                                          "leg_bone_between_camera_disagreement_pct",
                                          "leg_bone_deviation_from_camera_median_pct")}
            classes[label]["bins"] = len(selected)
        summary[mode] = {"motion_classes": classes,
                         "median_local_own_rms_px": float(np.median(
                             [row["local_own_combined_rms_px"] for row in subset])),
                         "median_rotation_to_feature_deg": float(np.median(
                             [row["rotation_to_feature_deg"] for row in subset]))}
        for metric in ("local_own_combined_rms_px", "rotation_to_feature_deg",
                       "leg_bone_between_camera_disagreement_pct"):
            rho, p = spearmanr([row["body_motion_torso_lengths_per_s"] for row in subset],
                               [row[metric] for row in subset])
            summary[mode][f"motion_vs_{metric}_spearman"] = {
                "rho": float(rho), "p_exploratory": float(p)}
    return summary


def save_figures(out: Path, seconds: int, rows: list[dict],
                 bins: list[tuple[int, int]], fps: float) -> None:
    centers = np.array([(start + stop - 1) / (2 * fps) for start, stop in bins])
    continuous = [row for row in rows if row["mode"] == "continuous"]
    labels = [row["motion_class"] for row in continuous]
    colors = {"still": "#2563eb", "middle": "#9ca3af", "moving": "#ea580c"}
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    axes[0].bar(centers, [row["body_motion_torso_lengths_per_s"] for row in continuous],
                width=seconds * .78, color=[colors[label] for label in labels])
    axes[0].set_ylabel("2D body motion\n(torso lengths/s)")
    for mode, color in (("continuous", "#374151"), ("reset", "#059669"),
                        ("image", "#7c3aed")):
        selected = [row for row in rows if row["mode"] == mode]
        axes[1].plot(centers, [row["rotation_to_feature_deg"] for row in selected],
                     marker="o", color=color, label=mode)
        axes[2].plot(centers, [row["local_continuous_combined_rms_px"] for row in selected],
                     marker="o", color=color, label=mode)
        axes[3].plot(centers, [row["leg_bone_between_camera_disagreement_pct"]
                               for row in selected], marker="o", color=color, label=mode)
    axes[1].set_ylabel("Bin R vs feature R\n(degrees)")
    axes[2].set_ylabel("Held-out body RMS\n(common 2D reference, px)")
    axes[3].set_ylabel("Leg bone disagreement\nbetween cameras (%)")
    axes[3].set_xlabel("Time (s), nonoverlapping bins")
    for axis in axes:
        axis.grid(alpha=.3)
    axes[1].legend(ncol=3, fontsize=9)
    fig.suptitle(f"{seconds}s bins: motion, rotation and skeleton quality")
    fig.tight_layout()
    fig.savefig(out / f"{seconds}s_bin_diagnostics.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, sharey=True)
    for axis, mode in zip(axes, MODES):
        selected = [row for row in rows if row["mode"] == mode]
        axis.plot(centers, [row["global_own_combined_rms_px"] for row in selected],
                  marker="o", label="one global R,T", color="#6b7280")
        axis.plot(centers, [row["local_own_combined_rms_px"] for row in selected],
                  marker="o", label="one R,T per bin", color="#2563eb")
        for center, label in zip(centers, labels):
            if label == "still":
                axis.axvline(center, color="#2563eb", alpha=.14, linewidth=8)
            elif label == "moving":
                axis.axvline(center, color="#ea580c", alpha=.14, linewidth=8)
        axis.set_ylabel(f"{mode}\nheld-out RMS (px)")
        axis.grid(alpha=.3)
        axis.legend(fontsize=9)
    axes[-1].set_xlabel("Time (s), nonoverlapping bins")
    fig.suptitle(f"{seconds}s bins: global versus local 3D R,T on held-out frames")
    fig.tight_layout()
    fig.savefig(out / f"{seconds}s_global_vs_bin_error.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs/binned_pose")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/binned_pose/analysis")
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "outputs/video_camera_calibration")
    parser.add_argument("--feature-pose", type=Path,
                        default=ROOT / "outputs/stereo_pose_2d/features_R_12.npy")
    parser.add_argument("--board-pose", type=Path,
                        default=ROOT.parent / "final_proj/outputs/all_frames_stereo/all_frames_joints.npz")
    parser.add_argument("--camera2-calibration-width", type=int, default=1214)
    parser.add_argument("--camera2-video-width", type=int, default=3840)
    parser.add_argument("--threshold-m", type=float, default=.15)
    parser.add_argument("--ransac-iters", type=int, default=2000)
    parser.add_argument("--holdout-fraction", type=float, default=.2)
    args = parser.parse_args()
    if args.threshold_m <= 0 or args.ransac_iters < 1 or not 0 < args.holdout_fraction < .5:
        parser.error("Invalid RANSAC or holdout settings")
    continuous = load_cache(args.cache / "continuous_pose.npz")
    image = load_cache(args.cache / "image_pose.npz")
    fps = float(continuous["fps"])
    frame_count = len(continuous["frames"])
    if not np.array_equal(image["frames"], continuous["frames"]):
        raise ValueError("IMAGE and VIDEO caches have different frames")
    body_motion, leg_motion = motion_series(continuous)
    hip_depth_motion = hip_depth_motion_series(continuous)
    feature_r = np.load(args.feature_pose)
    with np.load(args.board_pose) as data:
        board_r = data["R_12"]
    matrices, distortion = load_camera_matrices(args.calibration,
                                                 args.camera2_calibration_width,
                                                 args.camera2_video_width)
    args.out.mkdir(parents=True, exist_ok=True)
    for seconds in (2, 5):
        reset = load_cache(args.cache / f"reset_{seconds}s_pose.npz")
        modes = {"continuous": continuous, "reset": reset, "image": image}
        if any(not np.array_equal(cache["frames"], continuous["frames"])
               for cache in modes.values()):
            raise ValueError("Frame numbers differ among extraction modes")
        bins = frame_bins(frame_count, fps, seconds)
        common_mask = np.logical_and.reduce([cache["fit_mask"] for cache in modes.values()])
        bin_motion = np.array([np.nanmedian(body_motion[start + 1:stop])
                               for start, stop in bins])
        bin_leg_motion = np.array([np.nanmedian(leg_motion[start + 1:stop])
                                   for start, stop in bins])
        labels = quartile_labels(bin_motion)
        train = np.zeros(frame_count, bool)
        holdouts = []
        for start, stop in bins:
            held = max(1, int(np.ceil((stop - start) * args.holdout_fraction)))
            train[start:stop - held] = True
            holdouts.append(np.arange(stop - held, stop))
        rows = []
        transforms = {}
        global_fits = {}
        for mode, cache in modes.items():
            fit_mask = common_mask & train[:, None]
            if fit_mask.sum() < 6:
                raise ValueError(f"Insufficient global training pairs for {mode}")
            global_fits[mode] = fit_rigid_ransac(
                cache["camera1_camera_xyz"][fit_mask],
                cache["camera2_camera_xyz"][fit_mask],
                threshold_m=args.threshold_m, iterations=args.ransac_iters)
            rotations = np.full((len(bins), 3, 3), np.nan)
            translations = np.full((len(bins), 3), np.nan)
            for index, ((start, stop), test_frames) in enumerate(zip(bins, holdouts)):
                selected = common_mask[start:stop] & train[start:stop, None]
                source = cache["camera1_camera_xyz"][start:stop][selected]
                target = cache["camera2_camera_xyz"][start:stop][selected]
                if len(source) < 6 or common_mask[test_frames].sum() < 6:
                    raise ValueError(f"Insufficient train/test pairs: {mode}, {seconds}s bin {index}")
                fitted = fit_rigid_ransac(source, target,
                                           threshold_m=args.threshold_m,
                                           iterations=args.ransac_iters, seed=index)
                rotations[index] = fitted["rotation"]
                translations[index] = fitted["translation"]
                scores = compare_poses(cache, continuous, test_frames,
                                       common_mask, fitted, global_fits[mode],
                                       matrices, distortion)
                quality = leg_quality(cache, start, stop)
                row = {
                    "mode": mode, "bin_seconds": seconds, "bin_index": index,
                    "start_frame": start, "stop_frame_exclusive": stop,
                    "start_s": start / fps, "stop_s": stop / fps,
                    "frame_count": stop - start, "motion_class": labels[index],
                    "body_motion_torso_lengths_per_s": float(bin_motion[index]),
                    "leg_motion_torso_lengths_per_s": float(bin_leg_motion[index]),
                    "hip_depth_motion_m_per_s": float(np.nanmedian(
                        hip_depth_motion[start + 1:stop])),
                    "training_joint_pairs": int(len(source)),
                    "heldout_joint_pairs": int(common_mask[test_frames].sum()),
                    "ransac_inlier_ratio": float(fitted["inliers"].mean()),
                    "rotation_to_feature_deg": rotation_angle_deg(
                        fitted["rotation"], feature_r),
                    "rotation_to_board_deg": rotation_angle_deg(
                        fitted["rotation"], board_r),
                    "rotation_to_mode_global_deg": rotation_angle_deg(
                        fitted["rotation"], global_fits[mode]["rotation"]),
                    "camera1_pnp_mean_px": float(np.nanmean(
                        cache["camera1_pnp_error_px"][start:stop])),
                    "camera2_pnp_mean_px": float(np.nanmean(
                        cache["camera2_pnp_error_px"][start:stop])),
                }
                row.update(quality)
                row.update(mode_delta(cache, continuous, start, stop, common_mask))
                row.update(scores)
                rows.append(row)
            transforms[mode] = (rotations, translations)
            print(f"Analyzed {seconds}s {mode}: {len(bins)} bins", flush=True)
        figure_root = args.out
        save_figures(figure_root, seconds, rows, bins, fps)
        csv_path = args.out / f"{seconds}s_bins.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        transform_arrays = {"bin_start_frames": np.array([start for start, _ in bins]),
                            "bin_stop_frames_exclusive": np.array([stop for _, stop in bins]),
                            "common_body_mask": common_mask}
        for mode, (rotations, translations) in transforms.items():
            transform_arrays[f"{mode}_R_12_by_bin"] = rotations
            transform_arrays[f"{mode}_t_12_by_bin"] = translations
            transform_arrays[f"{mode}_global_R_12"] = global_fits[mode]["rotation"]
            transform_arrays[f"{mode}_global_t_12"] = global_fits[mode]["translation"]
        np.savez_compressed(args.out / f"{seconds}s_bin_transforms.npz", **transform_arrays)
        summary = {"bin_seconds": seconds, "fps": fps, "frames": frame_count,
                   "bins": len(bins), "last_bin_frames": bins[-1][1] - bins[-1][0],
                   "common_body_joint_observations": int(common_mask.sum()),
                   "motion_classes": {label: labels.count(label)
                                      for label in ("still", "middle", "moving")},
                   "fit": {"threshold_m": args.threshold_m,
                           "ransac_iterations": args.ransac_iters,
                           "holdout_fraction": args.holdout_fraction,
                           "holdout_policy": "final contiguous fraction of each bin",
                           "training_joint_mask": "intersection of continuous VIDEO, reset VIDEO and IMAGE valid body joints"},
                   "reference_rotations": {"feature_based_2d": str(args.feature_pose),
                                           "first_frame_board": str(args.board_pose),
                                           "note": "Neither reference is ground-truth camera calibration"},
                   "groups": summarize_rows(rows, MODES),
                   "interpretation": "Stillness labels come only from continuous VIDEO 2D joint displacement. Held-out pixel errors use MediaPipe 2D detections, not manually annotated ground truth. The same decoded frames, original frame numbers, intrinsics, 3D RANSAC settings and paired body mask are used in each extraction mode."}
        (args.out / f"{seconds}s_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Saved {seconds}s analysis: {json.dumps(summary['groups'], indent=2)}", flush=True)


if __name__ == "__main__":
    main()
