"""Compare global and binned camera rotations from 2D SIFT and MediaPipe 3D.

Each method trains on the first 80% of each nonoverlapping bin and validates
on the final 20%. SIFT uses an essential matrix and gives translation direction
only; MediaPipe 3D gives rigid metric R,T and cross-projected body pixel errors.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rigid_registration import fit_rigid_ransac, rotation_angle_deg  # noqa: E402
from camera_calibration import load_intrinsics  # noqa: E402
from extract_binned_mediapipe import frame_bins  # noqa: E402
from estimate_stereo_pose_2d import (  # noqa: E402
    feature_correspondences, fit_essential_pose,
    sampson_errors_px,
)
from evaluate_stereo_pose_projection import cross_project  # noqa: E402

CAMERAS = ("camera1", "camera2")
LEG_BONES = ((23, 25), (25, 27), (24, 26), (26, 28))
MODES = ("continuous", "reset", "image")


def load_cache(path: Path) -> dict:
    """Read F synchronized MediaPipe frames and validate their joint mask.

    Per camera: ``uv`` (F, 33, 2) native pixels; ``world_xyz`` and
    ``camera_xyz`` (F, 33, 3) metres; ``visibility`` (F, 33);
    ``pnp_error_px`` (F,). Shared ``fit_mask`` is (F, 33) bool.
    """
    with np.load(path) as data:
        result = {key: data[key].copy() for key in data.files}
    frames = result["frames"]
    if not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError(f"Expected every original frame in {path}")
    if result["fit_mask"].shape != (len(frames), 33):
        raise ValueError(f"Invalid paired joint mask in {path}")
    return result


def load_or_extract_sift(cache_path: Path, recordings: Path, frame_count: int,
                         *, stride: int, width: int, max_features: int,
                         ratio: float, max_matches_per_frame: int) -> dict:
    """Load or save one .npz cache of SIFT matches for 2 s and 5 s analyses.

    The result has (N, 2) native-pixel coordinates per camera and (N,)
    frame indices/descriptor distances. Scalar extraction settings are saved
    alongside the pairs to invalidate a cache made with different settings.
    """
    settings = {"frame_count": frame_count, "stride": stride, "width": width,
                "max_features": max_features, "ratio": ratio,
                "max_matches_per_frame": max_matches_per_frame}
    if cache_path.exists():
        with np.load(cache_path) as data:
            if all(key in data and data[key].item() == value
                   for key, value in settings.items()):
                return {key: data[key].copy() for key in
                        ("camera1", "camera2", "frame", "descriptor_distance")}
    pairs = feature_correspondences(
        recordings, stride=stride, width=width, max_features=max_features,
        ratio=ratio, max_matches_per_frame=max_matches_per_frame)
    if np.max(pairs["frame"]) >= frame_count:
        keep = pairs["frame"] < frame_count
        pairs = {key: value[keep] for key, value in pairs.items()}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **pairs, **settings)  # .npz, not .npy
    return pairs


def fit_sift_by_bin(pairs: dict, bins: list[tuple[int, int]],
                    train_frames: np.ndarray, matrices: dict, distortion: dict,
                    *, threshold_px: float, ransac_iters: int) -> tuple[dict, list[dict]]:
    """Fit one global and one per-bin 2D SIFT pose on matching training frames."""
    frame_ids = pairs["frame"]
    global_selected = train_frames[frame_ids]
    global_fit = fit_essential_pose(pairs, global_selected, matrices, distortion,
                                    threshold_px, ransac_iters)
    global_errors = sampson_errors_px(pairs, global_fit, matrices, distortion)
    rows = []
    for index, (start, stop) in enumerate(bins):
        inside = (frame_ids >= start) & (frame_ids < stop)
        selected = inside & train_frames[frame_ids]
        heldout = inside & ~train_frames[frame_ids]
        if selected.sum() < 8 or heldout.sum() < 8:
            raise ValueError(f"Too few SIFT matches in {start}:{stop}; "
                             "reduce --sift-stride")
        fit = fit_essential_pose(pairs, selected, matrices, distortion,
                                 threshold_px, ransac_iters)
        errors = sampson_errors_px(pairs, fit, matrices, distortion)
        rows.append({
            "bin_index": index, "start_frame": start, "stop_frame_exclusive": stop,
            "train_matches": int(selected.sum()), "heldout_matches": int(heldout.sum()),
            "ransac_inliers": fit["ransac_inliers"],
            "positive_depth_inliers": fit["positive_depth"],
            "bin_R_vs_global_2d_sift_R_deg": rotation_angle_deg(
                fit["rotation"], global_fit["rotation"]),
            "bin_heldout_sampson_median_px": float(np.median(errors[heldout])),
            "global_heldout_sampson_median_px": float(np.median(global_errors[heldout])),
            "bin_heldout_sampson_p90_px": float(np.percentile(errors[heldout], 90)),
            "R_12": fit["rotation"], "t_unit_12": fit["translation_unit"],
        })
    return global_fit, rows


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


def compare_poses(cache: dict, reference: dict, frames: np.ndarray,
                  mask: np.ndarray, local: dict, global_fit: dict,
                  matrices: dict, distortion: dict) -> dict:
    """Score local and global R,t on identical body joints in both cameras.

    ``frames`` indexes the selected frames; ``mask`` is (F, 33). Each fit
    contains one (3, 3) camera-1-to-camera-2 rotation and (3,) translation.
    Pixel scores compare cross-projections with detected (F, 33, 2) UV.
    """
    source = cache["camera1_camera_xyz"][frames]  # (selected frames, 33, 3)
    target = cache["camera2_camera_xyz"][frames]
    local_uv, local_good = cross_project(source, target, local["rotation"],
                                         local["translation"], matrices, distortion)
    global_uv, global_good = cross_project(source, target, global_fit["rotation"],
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
    for name, pose in (("local", local), ("global", global_fit)):
        residual = np.linalg.norm(source @ pose["rotation"].T
                                  + pose["translation"] - target, axis=2)
        scores[f"{name}_holdout_3d_rms_m"] = float(np.sqrt(
            np.mean(residual[mask[frames]] ** 2)))
    return scores


def fit_and_score_all_frames(cache: dict, reference: dict,
                             mask: np.ndarray, bins: list[tuple[int, int]],
                             matrices: dict, distortion: dict, *,
                             threshold_m: float, iterations: int,
                             mode: str, seconds: int) -> tuple[dict, list[dict], np.ndarray, np.ndarray]:
    """Refit global/bin 3D R,T using every frame, then score those same frames."""
    source = cache["camera1_camera_xyz"]
    target = cache["camera2_camera_xyz"]
    if mask.sum() < 6:
        raise ValueError(f"Too few all-frame 3D pairs for {mode}")
    global_fit = fit_rigid_ransac(source[mask], target[mask],
                                  threshold_m=threshold_m, iterations=iterations)
    rotations = np.full((len(bins), 3, 3), np.nan)
    translations = np.full((len(bins), 3), np.nan)
    rows = []
    for index, (start, stop) in enumerate(bins):
        selected = mask[start:stop]
        if selected.sum() < 6:
            raise ValueError(f"Too few all-frame 3D pairs for {mode} bin {index}")
        fitted = fit_rigid_ransac(source[start:stop][selected],
                                   target[start:stop][selected],
                                   threshold_m=threshold_m, iterations=iterations,
                                   seed=index)
        rotations[index] = fitted["rotation"]
        translations[index] = fitted["translation"]
        scores = compare_poses(cache, reference, np.arange(start, stop), mask,
                               fitted, global_fit, matrices, distortion)
        rows.append({
            "mode": mode, "bin_seconds": seconds, "bin_index": index,
            "start_frame": start, "stop_frame_exclusive": stop,
            "frames_fitted_and_scored": stop - start,
            "joint_pairs_used_for_bin_fit": int(selected.sum()),
            "bin_ransac_inlier_ratio": float(fitted["inliers"].mean()),
            "global_all_frame_own_rms_px": scores["global_own_combined_rms_px"],
            "bin_all_frame_own_rms_px": scores["local_own_combined_rms_px"],
            "global_all_frame_continuous_reference_rms_px":
                scores["global_continuous_combined_rms_px"],
            "bin_all_frame_continuous_reference_rms_px":
                scores["local_continuous_combined_rms_px"],
            "camera1_joints_scored": scores["own_camera1_observations"],
            "camera2_joints_scored": scores["own_camera2_observations"],
            "global_all_frame_3d_rms_m": scores["global_holdout_3d_rms_m"],
            "bin_all_frame_3d_rms_m": scores["local_holdout_3d_rms_m"],
        })
    return global_fit, rows, rotations, translations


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
                                          "bin_3d_mediapipe_R_vs_global_2d_sift_R_deg",
                                          "bin_3d_mediapipe_R_vs_bin_2d_sift_R_deg",
                                          "bin_3d_mediapipe_R_vs_board_R_deg",
                                          "hip_depth_motion_m_per_s",
                                          "leg_bone_between_camera_disagreement_pct",
                                          "leg_bone_deviation_from_camera_median_pct")}
            classes[label]["bins"] = len(selected)
        summary[mode] = {"motion_classes": classes,
                         "median_local_own_rms_px": float(np.median(
                             [row["local_own_combined_rms_px"] for row in subset])),
                         "median_bin_3d_mediapipe_R_vs_global_2d_sift_R_deg": float(np.median(
                             [row["bin_3d_mediapipe_R_vs_global_2d_sift_R_deg"]
                              for row in subset]))}
        for metric in ("local_own_combined_rms_px",
                       "bin_3d_mediapipe_R_vs_global_2d_sift_R_deg",
                       "leg_bone_between_camera_disagreement_pct"):
            rho, p = spearmanr([row["body_motion_torso_lengths_per_s"] for row in subset],
                               [row[metric] for row in subset])
            summary[mode][f"motion_vs_{metric}_spearman"] = {
                "rho": float(rho), "p_exploratory": float(p)}
    return summary


def save_figures(out: Path, seconds: int, rows: list[dict],
                 sift_rows: list[dict], transforms: dict,
                 all_frame_rows: list[dict],
                 bins: list[tuple[int, int]], fps: float) -> None:
    centers = np.array([(start + stop - 1) / (2 * fps) for start, stop in bins])
    continuous = [row for row in rows if row["mode"] == "continuous"]
    labels = [row["motion_class"] for row in continuous]
    colors = {"still": "#2563eb", "middle": "#9ca3af", "moving": "#ea580c"}
    fig, axes = plt.subplots(7, 1, figsize=(15, 21), sharex=True)
    axes[0].bar(centers, [row["body_motion_torso_lengths_per_s"] for row in continuous],
                width=seconds * .78, color=[colors[label] for label in labels])
    axes[0].set_title("A. How much the detected body moves in the image", loc="left")
    axes[0].set_ylabel("Movement\n(torso lengths/s)")
    axes[0].legend(handles=[Patch(color=colors[name], label=meaning) for name, meaning in
                            (("still", "least 2D movement"),
                             ("middle", "middle"),
                             ("moving", "most 2D movement"))],
                   ncol=3, fontsize=8)
    mode_colors = {"continuous": "#374151", "reset": "#059669", "image": "#7c3aed"}
    mode_labels = {"continuous": "continuous VIDEO tracker",
                   "reset": "VIDEO tracker restarted each bin",
                   "image": "independent IMAGE detection"}
    for mode, color in (("continuous", "#374151"), ("reset", "#059669"),
                        ("image", "#7c3aed")):
        selected = [row for row in rows if row["mode"] == mode]
        axes[1].plot(centers, [row["bin_3d_mediapipe_R_vs_global_2d_sift_R_deg"]
                               for row in selected], marker="o", color=color,
                     label=f"3D joints: {mode_labels[mode]}")
        axes[2].plot(centers, [row["bin_3d_mediapipe_R_vs_bin_2d_sift_R_deg"]
                               for row in selected], marker="o", color=color,
                     label=mode_labels[mode])
        axes[4].plot(centers, [row["local_continuous_combined_rms_px"] for row in selected],
                     marker="o", color=color, label=mode_labels[mode])
        axes[6].plot(centers, [row["leg_bone_between_camera_disagreement_pct"]
                               for row in selected], marker="o", color=color,
                     label=mode_labels[mode])
    axes[1].plot(centers, [row["bin_R_vs_global_2d_sift_R_deg"] for row in sift_rows],
                 marker="s", color="#dc2626", linestyle="--",
                 label="2D SIFT features: rotation from this bin")
    axes[1].set_title("B. How different is each bin's rotation from the global 2D SIFT rotation?",
                      loc="left")
    axes[1].set_ylabel("Angular difference\n(degrees)")
    axes[2].set_title("C. Same bin: how different are the 3D-joint and 2D-SIFT rotations?",
                      loc="left")
    axes[2].set_ylabel("Angular difference\n(degrees)")
    continuous_r = transforms["continuous"][0]
    reset_r = transforms["reset"][0]
    image_r = transforms["image"][0]
    for rotation, reference, label, color in (
            (reset_r, continuous_r, "restarted VIDEO vs continuous VIDEO",
             mode_colors["reset"]),
            (image_r, continuous_r, "independent IMAGE vs continuous VIDEO",
             mode_colors["image"]),
            (image_r, reset_r, "independent IMAGE vs restarted VIDEO", "#d97706")):
        axes[3].plot(centers, [rotation_angle_deg(a, b)
                               for a, b in zip(rotation, reference)],
                     marker="o", color=color, label=label)
    axes[3].set_title("D. How much does the MediaPipe mode change the 3D rotation?",
                      loc="left")
    axes[3].set_ylabel("Angular difference\n(degrees)")
    axes[4].set_title("E. Cross-camera projection: how far do 3D joints miss the detected 2D joints?",
                      loc="left")
    axes[4].set_ylabel("RMS pixel error\n(lower is better)")
    base = np.array([row["local_continuous_combined_rms_px"] for row in continuous])
    axes[5].axhline(0, color="#374151", linewidth=1)
    for mode in ("reset", "image"):
        selected = [row for row in rows if row["mode"] == mode]
        delta = np.array([row["local_continuous_combined_rms_px"]
                          for row in selected]) - base
        axes[5].plot(centers, delta, marker="o", color=mode_colors[mode],
                     label=f"{mode_labels[mode]} minus continuous VIDEO")
    axes[5].set_title("F. Change in projection error relative to continuous VIDEO",
                      loc="left")
    axes[5].set_ylabel("Pixel-error change\n(negative is better)")
    axes[6].set_title("G. How different are the estimated leg-bone lengths between cameras?",
                      loc="left")
    axes[6].set_ylabel("Median difference\n(percent)")
    axes[6].set_xlabel(f"Video time (seconds); each point covers one nonoverlapping {seconds}s bin")
    for axis in axes:
        axis.grid(alpha=.3)
    for index in (1, 2, 3, 4, 5):
        axes[index].legend(ncol=2, fontsize=7.5)
    fig.suptitle(f"Camera alignment, {seconds}-second bins: what changes with movement and inference mode?",
                 fontsize=16)
    fig.text(.06, .015,
             "R = camera 1 to camera 2 rotation. SIFT = matched image features; 3D joints = MediaPipe skeletons. "
             "Angles measure disagreement, not ground-truth error.\n"
             "Global = one fit across all bins' training frames; bin = one fit in that bin. "
             "Fits use the first 80% of each bin; pixel errors use the final 20% and the same continuous-mode 2D reference.",
             fontsize=9, va="bottom")
    fig.tight_layout(rect=(0, .055, 1, .975), h_pad=1.8)
    fig.savefig(out / f"{seconds}s_bin_diagnostics.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(13, 4))
    axis.plot(centers, [row["bin_heldout_sampson_median_px"] for row in sift_rows],
              marker="o", label="bin R from 2D SIFT", color="#dc2626")
    axis.plot(centers, [row["global_heldout_sampson_median_px"] for row in sift_rows],
              marker="o", label="global R from 2D SIFT", color="#374151")
    axis.set(xlabel="Time (s), nonoverlapping bins",
             ylabel="Held-out SIFT median Sampson error (px)",
             title=f"{seconds}s bins: 2D feature geometry on unseen frames")
    axis.grid(alpha=.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(out / f"{seconds}s_sift_heldout_epipolar.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, sharey=True)
    for axis, mode in zip(axes, MODES):
        selected = [row for row in all_frame_rows if row["mode"] == mode]
        axis.plot(centers, [row["global_all_frame_own_rms_px"] for row in selected],
                  marker="o", label="gray: global 3D R,T (all frames)", color="#6b7280")
        axis.plot(centers, [row["bin_all_frame_own_rms_px"] for row in selected],
                  marker="o", label="blue: 3D R,T fitted in each bin", color="#2563eb")
        for (start, stop), label in zip(bins, labels):
            if label == "still":
                axis.axvspan(start / fps, stop / fps, color="#2563eb", alpha=.08)
            elif label == "moving":
                axis.axvspan(start / fps, stop / fps, color="#ea580c", alpha=.08)
        axis.set_ylabel(f"{mode}\nall-frame RMS (px)")
        axis.grid(alpha=.3)
        axis.legend(handles=[*axis.get_lines(),
                             Patch(facecolor="#2563eb", alpha=.22,
                                   label="blue shading: low 2D movement"),
                             Patch(facecolor="#ea580c", alpha=.22,
                                   label="orange shading: high 2D movement")],
                    ncol=2, fontsize=8)
    axes[-1].set_xlabel("Time (s), nonoverlapping bins")
    fig.suptitle(f"{seconds}s bins: MediaPipe 3D skeleton fits, all-frame in-sample error")
    fig.text(.05, .02,
             "Each bin R,T uses body joints valid in all three modes on every frame of that bin; "
             "the global R,T uses the same joint rule across every frame. "
             "Both are scored on the same frames used for fitting.\n"
             "SIFT does not fit either curve. RMS is the cross-projected 3D joint distance to MediaPipe's own 2D detections, "
             "combined across both cameras; it is not independent anatomical ground truth.",
             fontsize=9, va="bottom")
    fig.tight_layout(rect=(0, .07, 1, .95))
    fig.savefig(out / f"{seconds}s_global_vs_bin_error.png", dpi=160)
    plt.close(fig)


def main() -> None:
    """Fit and compare global/bin SIFT and MediaPipe poses for 2 s and 5 s."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs/binned_pose")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/binned_pose/analysis")
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "outputs/video_camera_calibration")
    parser.add_argument("--recordings", type=Path, default=ROOT / "assets/recordings")
    parser.add_argument("--feature-pose", type=Path,
                        default=ROOT / "outputs/stereo_pose_2d/features_R_12.npy",
                        help="Previous global 2D SIFT R, reported for comparison")
    parser.add_argument("--sift-cache", type=Path,
                        default=ROOT / "outputs/binned_pose/sift_pairs_stride8.npz")
    parser.add_argument("--sift-stride", type=int, default=8)
    parser.add_argument("--sift-width", type=int, default=1280)
    parser.add_argument("--sift-max-features", type=int, default=2000)
    parser.add_argument("--sift-max-matches-per-frame", type=int, default=300)
    parser.add_argument("--sift-knn-ratio", type=float, default=.75)
    parser.add_argument("--sift-threshold-px", type=float, default=3.)
    parser.add_argument("--sift-ransac-iters", type=int, default=3000)
    parser.add_argument("--board-pose", type=Path,
                        default=ROOT.parent / "final_proj/outputs/all_frames_stereo/all_frames_joints.npz")
    parser.add_argument("--camera2-calibration-width", type=int, default=1214)
    parser.add_argument("--camera2-video-width", type=int, default=3840)
    parser.add_argument("--threshold-m", type=float, default=.15)
    parser.add_argument("--ransac-iters", type=int, default=2000)
    parser.add_argument("--holdout-fraction", type=float, default=.2)
    args = parser.parse_args()
    if (args.threshold_m <= 0 or args.ransac_iters < 1
            or not 0 < args.holdout_fraction < .5 or args.sift_stride < 1
            or args.sift_width < 16 or args.sift_max_features < 8
            or args.sift_max_matches_per_frame < 8
            or not 0 < args.sift_knn_ratio < 1
            or args.sift_threshold_px <= 0 or args.sift_ransac_iters < 1):
        parser.error("Invalid RANSAC or holdout settings")
    # Each cache has F frames, (F, 33, 2) UV, and (F, 33, 3) camera XYZ.
    continuous = load_cache(args.cache / "continuous_pose.npz")
    image = load_cache(args.cache / "image_pose.npz")
    fps = float(continuous["fps"])
    frame_count = len(continuous["frames"])
    if not np.array_equal(image["frames"], continuous["frames"]):
        raise ValueError("IMAGE and VIDEO caches have different frames")
    body_motion, leg_motion = motion_series(continuous)
    hip_depth_motion = hip_depth_motion_series(continuous)
    previous_global_2d_sift_r = np.load(args.feature_pose)
    with np.load(args.board_pose) as data:
        board_r = data["R_12"]
    matrices, distortion = load_intrinsics(args.calibration,
                                                 args.camera2_calibration_width,
                                                 args.camera2_video_width)
    # Matched SIFT points are (N, 2) per camera, tagged with (N,) frame IDs.
    sift_pairs = load_or_extract_sift(
        args.sift_cache, args.recordings, frame_count,
        stride=args.sift_stride, width=args.sift_width,
        max_features=args.sift_max_features, ratio=args.sift_knn_ratio,
        max_matches_per_frame=args.sift_max_matches_per_frame)
    args.out.mkdir(parents=True, exist_ok=True)
    for seconds in (2, 5):
        reset = load_cache(args.cache / f"reset_{seconds}s_pose.npz")
        modes = {"continuous": continuous, "reset": reset, "image": image}
        if any(not np.array_equal(cache["frames"], continuous["frames"])
               for cache in modes.values()):
            raise ValueError("Frame numbers differ among extraction modes")
        bins = frame_bins(frame_count, fps, seconds)
        # (F, 33) shared body-joint validity makes the three modes comparable.
        common_mask = np.logical_and.reduce([cache["fit_mask"] for cache in modes.values()])
        bin_motion = np.array([np.nanmedian(body_motion[start + 1:stop])
                               for start, stop in bins])
        bin_leg_motion = np.array([np.nanmedian(leg_motion[start + 1:stop])
                                   for start, stop in bins])
        labels = quartile_labels(bin_motion)
        # Time split within each bin: first 80% train, final 20% held out.
        train = np.zeros(frame_count, bool)
        holdouts = []
        for start, stop in bins:
            held = max(1, int(np.ceil((stop - start) * args.holdout_fraction)))
            train[start:stop - held] = True
            holdouts.append(np.arange(stop - held, stop))
        global_sift_fit, sift_rows = fit_sift_by_bin(
            sift_pairs, bins, train, matrices, distortion,
            threshold_px=args.sift_threshold_px,
            ransac_iters=args.sift_ransac_iters)
        for sift_row in sift_rows:
            sift_row["bin_R_vs_previous_global_2d_sift_R_deg"] = rotation_angle_deg(
                sift_row["R_12"], previous_global_2d_sift_r)
            sift_row["bin_R_vs_board_R_deg"] = rotation_angle_deg(
                sift_row["R_12"], board_r)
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
                    "bin_3d_mediapipe_R_vs_global_2d_sift_R_deg": rotation_angle_deg(
                        fitted["rotation"], global_sift_fit["rotation"]),
                    "bin_3d_mediapipe_R_vs_bin_2d_sift_R_deg": rotation_angle_deg(
                        fitted["rotation"], sift_rows[index]["R_12"]),
                    "bin_3d_mediapipe_R_vs_board_R_deg": rotation_angle_deg(
                        fitted["rotation"], board_r),
                    "bin_3d_mediapipe_R_vs_global_3d_mediapipe_R_deg": rotation_angle_deg(
                        fitted["rotation"], global_fits[mode]["rotation"]),
                    "global_3d_mediapipe_R_vs_global_2d_sift_R_deg": rotation_angle_deg(
                        global_fits[mode]["rotation"], global_sift_fit["rotation"]),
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
        all_frame_rows = []
        all_frame_arrays = {
            "bin_start_frames": np.array([start for start, _ in bins]),
            "bin_stop_frames_exclusive": np.array([stop for _, stop in bins]),
            "common_body_mask": common_mask,
        }
        for mode, cache in modes.items():
            full_global, mode_rows, full_rotations, full_translations = (
                fit_and_score_all_frames(
                    cache, continuous, common_mask, bins, matrices, distortion,
                    threshold_m=args.threshold_m, iterations=args.ransac_iters,
                    mode=mode, seconds=seconds))
            all_frame_rows.extend(mode_rows)
            all_frame_arrays[f"{mode}_global_all_frame_R_12"] = full_global["rotation"]
            all_frame_arrays[f"{mode}_global_all_frame_t_12"] = full_global["translation"]
            all_frame_arrays[f"{mode}_bin_all_frame_R_12"] = full_rotations
            all_frame_arrays[f"{mode}_bin_all_frame_t_12"] = full_translations
            print(f"Refit all frames: {seconds}s {mode}", flush=True)
        figure_root = args.out
        save_figures(figure_root, seconds, rows, sift_rows, transforms,
                     all_frame_rows, bins, fps)
        with (args.out / f"{seconds}s_all_frame_projection.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_frame_rows[0]))
            writer.writeheader()
            writer.writerows(all_frame_rows)
        np.savez_compressed(args.out / f"{seconds}s_all_frame_3d_transforms.npz",
                            **all_frame_arrays)
        csv_path = args.out / f"{seconds}s_bins.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        sift_csv_path = args.out / f"{seconds}s_sift_bins.csv"
        with sift_csv_path.open("w", newline="") as stream:
            fieldnames = [key for key in sift_rows[0] if key not in ("R_12", "t_unit_12")]
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows({key: row[key] for key in fieldnames} for row in sift_rows)
        transform_arrays = {"bin_start_frames": np.array([start for start, _ in bins]),
                            "bin_stop_frames_exclusive": np.array([stop for _, stop in bins]),
                            "common_body_mask": common_mask}
        for mode, (rotations, translations) in transforms.items():
            transform_arrays[f"{mode}_R_12_by_bin"] = rotations
            transform_arrays[f"{mode}_t_12_by_bin"] = translations
            transform_arrays[f"{mode}_global_R_12"] = global_fits[mode]["rotation"]
            transform_arrays[f"{mode}_global_t_12"] = global_fits[mode]["translation"]
            transform_arrays[f"{mode}_bin_3d_mediapipe_R_12"] = rotations
            transform_arrays[f"{mode}_global_3d_mediapipe_R_12"] = global_fits[mode]["rotation"]
        transform_arrays["bin_2d_sift_R_12"] = np.stack(
            [row["R_12"] for row in sift_rows])
        transform_arrays["bin_2d_sift_t_unit_12"] = np.stack(
            [row["t_unit_12"] for row in sift_rows])
        transform_arrays["global_2d_sift_R_12"] = global_sift_fit["rotation"]
        transform_arrays["global_2d_sift_t_unit_12"] = global_sift_fit["translation_unit"]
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
                   "rotation_names": {
                       "global_2d_sift_R": "One essential-matrix R from all SIFT training frames",
                       "bin_2d_sift_R": "One essential-matrix R from SIFT training frames in each bin",
                       "global_3d_mediapipe_R": "One rigid R from all paired 3D skeleton training frames, per inference mode",
                       "bin_3d_mediapipe_R": "One rigid R from paired 3D skeleton training frames in each bin, per inference mode"},
                   "sift": {"sample_stride_frames": args.sift_stride,
                            "sample_width_px": args.sift_width,
                            "knn_ratio": args.sift_knn_ratio,
                            "ransac_threshold_px": args.sift_threshold_px,
                            "ransac_iterations": args.sift_ransac_iters,
                            "global_2d_sift_R_vs_previous_global_deg": rotation_angle_deg(
                                global_sift_fit["rotation"], previous_global_2d_sift_r),
                            "global_2d_sift_R_vs_board_deg": rotation_angle_deg(
                                global_sift_fit["rotation"], board_r),
                            "bin_motion_classes": {label: {
                                "bins": int(sum(labels[index] == label for index in range(len(bins)))),
                                "median_bin_R_vs_global_2d_sift_R_deg": float(np.median([
                                    sift_rows[index]["bin_R_vs_global_2d_sift_R_deg"]
                                    for index in range(len(bins)) if labels[index] == label])),
                                "median_bin_heldout_sampson_px": float(np.median([
                                    sift_rows[index]["bin_heldout_sampson_median_px"]
                                    for index in range(len(bins)) if labels[index] == label]))}
                                for label in ("still", "middle", "moving")}},
                   "reference_rotations": {"previous_global_2d_sift": str(args.feature_pose),
                                           "first_frame_board": str(args.board_pose),
                                           "note": "Neither reference is ground-truth camera calibration"},
                   "all_frame_projection": {
                       "plot": f"{seconds}s_global_vs_bin_error.png",
                       "metrics": f"{seconds}s_all_frame_projection.csv",
                       "transforms": f"{seconds}s_all_frame_3d_transforms.npz",
                       "protocol": "Global and bin 3D R,T each refit from all valid paired body joints, then scored on those same frames; in-sample error, not independent validation",
                       "modes": {mode: {
                           "median_global_rms_px": float(np.median([
                               row["global_all_frame_own_rms_px"] for row in all_frame_rows
                               if row["mode"] == mode])),
                           "median_bin_rms_px": float(np.median([
                               row["bin_all_frame_own_rms_px"] for row in all_frame_rows
                               if row["mode"] == mode]))}
                           for mode in MODES}},
                   "groups": summarize_rows(rows, MODES),
                   "interpretation": "Stillness labels come only from continuous VIDEO 2D joint displacement. Held-out pixel errors use MediaPipe 2D detections, not manually annotated ground truth. The same decoded frames, original frame numbers, intrinsics, 3D RANSAC settings and paired body mask are used in each extraction mode."}
        (args.out / f"{seconds}s_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Saved {seconds}s analysis: {json.dumps(summary['groups'], indent=2)}", flush=True)


if __name__ == "__main__":
    main()
