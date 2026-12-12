"""Compare SIFT and MediaPipe pooled, frame-mean, bin, and framewise poses.

Every pose maps camera-1 3D joints into camera 2, and its inverse maps
camera-2 3D joints into camera 1. Pixel errors compare those cross-projections
with MediaPipe's 2D detections on the same frame. Both 3D fits and their pixel
scores use all frames, so these are in-sample consistency diagnostics.

SIFT provides R and a unit t direction. Its single metric t magnitude is the
median MediaPipe 3D displacement along that direction on the continuous cache;
this hybrid translation is fixed for all modes and frames.
"""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rigid_registration import (  # noqa: E402
    fit_rigid_ransac, mean_inlier_frame_poses, rotation_cosine,
    rotation_identity_distance,
)
from camera_calibration import load_intrinsics  # noqa: E402
from analyze_binned_pose_alignment import (  # noqa: E402
    load_cache, motion_series,
)
from estimate_stereo_pose_2d import fit_essential_pose, save_feature_preview  # noqa: E402
from evaluate_stereo_pose_projection import (  # noqa: E402
    cross_project_framewise, fit_translation_scale,
)
from extract_binned_mediapipe import frame_bins  # noqa: E402

METHODS = ("sift", "global_3d", "filtered_global_3d", "bin_3d", "frame_3d")
LABELS = {
    "sift": "global 2D SIFT R + fixed MP3D scale",
    "global_3d": "global MediaPipe 3D R,T",
    "filtered_global_3d": "inlier-frame mean MediaPipe 3D R,T",
    "bin_3d": "2 s bin MediaPipe 3D R,T",
    "frame_3d": "framewise MediaPipe 3D R,T",
}
COLORS = {"sift": "#dc2626", "global_3d": "#52525b",
          "filtered_global_3d": "#7c3aed", "bin_3d": "#2563eb",
          "frame_3d": "#ea580c"}


def direction_cosine(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    denominator = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    return np.divide(np.sum(first * second, axis=-1), denominator,
                     out=np.full(np.shape(denominator), np.nan, dtype=float),
                     where=denominator > 0)


def summarize(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"mean": None, "median": None, "p90": None, "count": 0}
    return {"mean": float(np.mean(finite)), "median": float(np.median(finite)),
            "p90": float(np.percentile(finite, 90)), "count": int(len(finite))}


def masked_mean(values: np.ndarray, mask: np.ndarray, axis: int) -> np.ndarray:
    selected = np.where(mask, values, 0.)
    count = mask.sum(axis=axis)
    return np.divide(selected.sum(axis=axis), count,
                     out=np.full(np.shape(count), np.nan, dtype=float),
                     where=count > 0)


def fit_3d_poses(cache: dict, mask: np.ndarray, bins: list[tuple[int, int]],
                 threshold_m: float, global_iters: int,
                 frame_iters: int) -> tuple[dict, dict, dict]:
    """Fit pooled, bin, framewise, and outlier-filtered mean 3D poses.

    Camera XYZ arrays are (F, 33, 3) in metres. Returned rotations are
    (F, 3, 3), translations (F, 3), and joint inlier masks (F, 33).
    Global and bin poses are repeated across the frames they govern. The
    filtered global pose rejects outlying frame poses, then averages the
    remaining framewise R,T. Its final R,T are constant over all frames.
    """
    source = cache["camera1_camera_xyz"]
    target = cache["camera2_camera_xyz"]
    count = len(source)
    poses = {name: {"R": np.full((count, 3, 3), np.nan),
                    "t": np.full((count, 3), np.nan)} for name in METHODS[1:]}
    inliers = {name: np.zeros(mask.shape, bool) for name in METHODS[1:]}

    global_fit = fit_rigid_ransac(source[mask], target[mask],
                                  threshold_m=threshold_m, iterations=global_iters)
    poses["global_3d"]["R"][:] = global_fit["rotation"]
    poses["global_3d"]["t"][:] = global_fit["translation"]
    inliers["global_3d"][mask] = global_fit["inliers"]
    print(f"Fitted global 3D pose: {global_fit['inliers'].sum()}/{mask.sum()} inliers", flush=True)

    for index, (start, stop) in enumerate(bins):
        local_mask = mask[start:stop]
        fit = fit_rigid_ransac(source[start:stop][local_mask],
                               target[start:stop][local_mask],
                               threshold_m=threshold_m, iterations=global_iters,
                               seed=index)
        poses["bin_3d"]["R"][start:stop] = fit["rotation"]
        poses["bin_3d"]["t"][start:stop] = fit["translation"]
        segment = inliers["bin_3d"][start:stop]
        segment[local_mask] = fit["inliers"]
        print(f"Fitted 2 s bin {index + 1}/{len(bins)}", flush=True)

    for frame in range(count):
        local_mask = mask[frame]
        try:
            fit = fit_rigid_ransac(source[frame, local_mask],
                                   target[frame, local_mask],
                                   threshold_m=threshold_m,
                                   iterations=frame_iters, seed=frame)
        except ValueError:
            continue
        poses["frame_3d"]["R"][frame] = fit["rotation"]
        poses["frame_3d"]["t"][frame] = fit["translation"]
        inliers["frame_3d"][frame, local_mask] = fit["inliers"]
        if (frame + 1) % 100 == 0 or frame + 1 == count:
            print(f"Fitted framewise 3D pose {frame + 1}/{count}", flush=True)
    filtered = mean_inlier_frame_poses(poses["frame_3d"]["R"],
                                       poses["frame_3d"]["t"])
    poses["filtered_global_3d"]["R"][:] = filtered["rotation"]
    poses["filtered_global_3d"]["t"][:] = filtered["translation"]
    residual = np.linalg.norm(source @ filtered["rotation"].T
                              + filtered["translation"] - target, axis=2)
    inliers["filtered_global_3d"] = mask & (residual <= threshold_m)
    print(f"Inlier-frame mean 3D pose: {filtered['accepted_frames'].sum()}/{count} "
          f"frames retained, det(R)={filtered['determinant']:.8f}", flush=True)
    return poses, inliers, filtered


def fit_sift_pose(pairs_path: Path, matrices: dict, distortion: dict,
                  continuous: dict, mask: np.ndarray,
                  threshold_px: float, iterations: int) -> tuple[dict, dict, dict]:
    """Fit SIFT R and t direction, then one MP3D-derived metric magnitude.

    SIFT pairs are (N, 2) native image pixels with (N,) frame indices.
    ``mask`` is (F, 33). The scale uses the continuous cache's
    (F, 33, 3) PnP camera XYZ arrays. The returned R and t are repeated
    across F frames to shapes (F, 3, 3) and (F, 3).
    """
    with np.load(pairs_path) as data:
        pairs = {key: data[key].copy() for key in
                 ("camera1", "camera2", "frame", "descriptor_distance")}
    selected = pairs["frame"] < len(continuous["frames"])  # (N,) bool
    fit = fit_essential_pose(pairs, selected, matrices, distortion,
                             threshold_px, iterations)
    magnitude = fit_translation_scale(
        continuous["camera1_camera_xyz"], continuous["camera2_camera_xyz"],
        mask, fit["rotation"], fit["translation_unit"])
    count = len(continuous["frames"])
    pose = {"R": np.repeat(fit["rotation"][None], count, axis=0),
            "t": np.repeat((magnitude * fit["translation_unit"])[None], count, axis=0)}
    details = {"feature_matches": int(selected.sum()),
               "sift_ransac_inlier_matches": int(fit["ransac_inliers"]),
               "sift_positive_depth_matches": int(fit["positive_depth"]),
               "translation_scale_m_from_continuous_mediapipe_3d": magnitude,
               "translation_is_independent_of_mediapipe": False}
    full_inliers = np.zeros(len(pairs["frame"]), bool)
    full_inliers[selected] = fit["ransac_inlier_mask"]
    return pose, details, {"pairs": pairs, "ransac_inliers": full_inliers}


def analyze(cache: dict, poses: dict, inliers: dict, mask: np.ndarray,
            matrices: dict, distortion: dict, threshold_m: float) -> tuple[dict, np.ndarray]:
    """Cross-project all methods and score one shared (F, 33) body mask.

    For each method, ``joint_px`` is (F, 33, 2): the final axis is camera 1
    and camera 2's pixel distance to their respective observed 2D joints.
    Only positive-depth projections from every method remain in ``common``.
    """
    source = cache["camera1_camera_xyz"]
    target = cache["camera2_camera_xyz"]
    count = len(source)
    predictions = {}
    positive = {}
    for method in METHODS:
        predictions[method], positive[method] = cross_project_framewise(
            source, target, poses[method]["R"], poses[method]["t"],
            matrices, distortion)
    # Use the same joint/frames for every method, in both projection directions.
    common = mask.copy()
    for method in METHODS:
        for camera in ("camera1", "camera2"):
            common &= positive[method][camera]
            common &= np.isfinite(predictions[method][camera]).all(axis=2)
    errors = {}
    for method in METHODS:
        delta1 = np.linalg.norm(predictions[method]["camera1"] - cache["camera1_uv"], axis=2)
        delta2 = np.linalg.norm(predictions[method]["camera2"] - cache["camera2_uv"], axis=2)
        stacked = np.stack((delta1, delta2), axis=-1)
        consistency = np.linalg.norm(
            source @ np.swapaxes(poses[method]["R"], -1, -2)
            + poses[method]["t"][:, None, :] - target, axis=2) <= threshold_m
        if method == "sift":
            inliers[method] = mask & consistency
        # Pooled/bin/frame fits retain joint RANSAC masks. The inlier-frame
        # mean and SIFT use a same-threshold 3D residual subset.
        errors[method] = {
            "joint_px": stacked,
            "all_mean_px": masked_mean(stacked, common[..., None] & np.ones((1, 1, 2), bool), axis=(1, 2)),
            "inlier_mean_px": masked_mean(stacked, (common & inliers[method])[..., None]
                                          & np.ones((1, 1, 2), bool), axis=(1, 2)),
            "camera1_mean_px": masked_mean(delta1, common, axis=1),
            "camera2_mean_px": masked_mean(delta2, common, axis=1),
            "all_joint_count": common.sum(axis=1),
            "inlier_joint_count": (common & inliers[method]).sum(axis=1),
        }
    if not common.any():
        raise ValueError("No body joints project with positive depth for all four methods")
    print(f"Common evaluation joints: {common.sum()}; valid frames: {(common.sum(1) > 0).sum()}/{count}",
          flush=True)
    return errors, common


def save_results(out: Path, mode: str, cache: dict, bins: list[tuple[int, int]],
                 poses: dict, inliers: dict, errors: dict, fit_mask: np.ndarray,
                 common: np.ndarray,
                 sift_details: dict, motion: np.ndarray, filtered: dict,
                 feature_previews: list[dict]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    fps = float(cache["fps"])
    count = len(cache["frames"])
    per_frame = []
    rotation_pairs = list(combinations(METHODS, 2))
    pair_values = {}
    for first, second in rotation_pairs:
        key = f"{first}_vs_{second}"
        pair_values[key] = {
            "rotation_cosine": rotation_cosine(poses[first]["R"], poses[second]["R"]),
            "relative_identity_distance": rotation_identity_distance(
                poses[first]["R"], poses[second]["R"]),
            "translation_direction_cosine": direction_cosine(
                poses[first]["t"], poses[second]["t"]),
        }
    for frame in range(count):
        row = {"frame": frame, "time_s": frame / fps,
               "bin_index": next(index for index, (start, stop) in enumerate(bins)
                                 if start <= frame < stop),
               "common_body_joints": int(common[frame].sum()),
               "observed_2d_body_motion_torso_lengths_per_s": float(motion[frame])}
        for method in METHODS:
            metrics = errors[method]
            for key in ("all_mean_px", "inlier_mean_px", "camera1_mean_px",
                        "camera2_mean_px", "inlier_joint_count"):
                value = metrics[key][frame]
                row[f"{method}_{key}"] = int(value) if key.endswith("count") else float(value)
        for name, metrics in pair_values.items():
            row[f"{name}_rotation_cosine"] = float(metrics["rotation_cosine"][frame])
            row[f"{name}_rotation_angle_deg"] = float(np.degrees(np.arccos(
                metrics["rotation_cosine"][frame])))
            row[f"{name}_relative_identity_distance"] = float(
                metrics["relative_identity_distance"][frame])
            row[f"{name}_translation_direction_cosine"] = float(
                metrics["translation_direction_cosine"][frame])
        per_frame.append(row)
    with (out / f"{mode}_per_frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=per_frame[0].keys())
        writer.writeheader()
        writer.writerows(per_frame)

    bin_rows = []
    for index, (start, stop) in enumerate(bins):
        row = {"bin_index": index, "start_frame": start, "stop_frame_exclusive": stop,
               "start_s": start / fps, "stop_s": stop / fps,
               "median_2d_body_motion_torso_lengths_per_s": float(np.nanmedian(motion[start:stop]))}
        for method in METHODS:
            row[f"{method}_mean_frame_error_all_px"] = float(np.nanmean(
                errors[method]["all_mean_px"][start:stop]))
            row[f"{method}_mean_frame_error_inlier_px"] = float(np.nanmean(
                errors[method]["inlier_mean_px"][start:stop]))
            row[f"{method}_mean_inlier_fraction"] = float(np.nanmean(
                errors[method]["inlier_joint_count"][start:stop] /
                np.maximum(errors[method]["all_joint_count"][start:stop], 1)))
        bin_rows.append(row)
    with (out / f"{mode}_per_bin.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=bin_rows[0].keys())
        writer.writeheader()
        writer.writerows(bin_rows)

    summary = {"mode": mode, "fps": fps, "frames": count, "bin_seconds": 2,
               "common_evaluation_body_joint_pairs": int(common.sum()),
               "common_evaluation_pixel_observations": int(2 * common.sum()),
               "evaluation": "In-sample cross-camera projection against MediaPipe 2D detections; no anatomical ground truth",
               "inlier_subsets": "3D RANSAC fit inliers for pooled/bin/frame poses; same-threshold 3D residual subset for inlier-frame mean and SIFT. Method-specific selection biases inlier scores.",
               "sift": sift_details, "sift_feature_previews": feature_previews,
               "filtered_global_3d": {
                   "accepted_frames": int(filtered["accepted_frames"].sum()),
                   "finite_frame_poses": int(np.isfinite(filtered["angle_deg"]).sum()),
                   "rotation_determinant": filtered["determinant"],
                   "rotation_orthogonality_error": filtered["orthogonality_error"],
                   "iterations": filtered["history"],
                   "frame_rotation_angle_deg": summarize(filtered["angle_deg"]),
                   "frame_translation_distance_m": summarize(
                       filtered["translation_distance_m"]),
               }, "methods": {}, "rotation_pairs": {}}
    pooled_t = poses["global_3d"]["t"][0]
    filtered_t = filtered["translation"]
    summary["global_3d_translation_comparison"] = {
        "pooled_global_t_m": pooled_t.tolist(),
        "inlier_frame_mean_t_m": filtered_t.tolist(),
        "euclidean_difference_m": float(np.linalg.norm(pooled_t - filtered_t)),
        "direction_cosine": float(direction_cosine(pooled_t, filtered_t)),
        "rotation_difference_deg": float(np.degrees(np.arccos(rotation_cosine(
            poses["global_3d"]["R"][0], filtered["rotation"])))),
    }
    for method in METHODS:
        metric = errors[method]
        all_joint = common[..., None] & np.ones((1, 1, 2), bool)
        inlier_joint = (common & inliers[method])[..., None] & np.ones((1, 1, 2), bool)
        frame_error = metric["all_mean_px"]
        worst = np.argsort(np.nan_to_num(frame_error, nan=-1))[-10:][::-1]
        summary["methods"][method] = {
            "label": LABELS[method],
            "all_pixel_observations": int(all_joint.sum()),
            "inlier_pixel_observations": int(inlier_joint.sum()),
            "pooled_all_pixel_error_px": summarize(metric["joint_px"][all_joint]),
            "pooled_inlier_pixel_error_px": summarize(metric["joint_px"][inlier_joint]),
            "per_frame_mean_error_all_px": summarize(frame_error),
            "per_frame_mean_error_inlier_px": summarize(metric["inlier_mean_px"]),
            "worst_frame_numbers_by_all_joint_mean": [int(frame) for frame in worst],
        }
    for name, metrics in pair_values.items():
        cosine = metrics["rotation_cosine"]
        summary["rotation_pairs"][name] = {
            "rotation_cosine": summarize(cosine),
            "rotation_angle_deg": summarize(np.degrees(np.arccos(cosine))),
            "relative_identity_distance": summarize(metrics["relative_identity_distance"]),
            "translation_direction_cosine": summarize(
                metrics["translation_direction_cosine"]),
        }
    (out / f"{mode}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    arrays = {"frames": cache["frames"], "fps": np.array(fps),
              "common_evaluation_mask": common, "body_fit_mask": fit_mask,
              "filtered_global_3d_accepted_frames": filtered["accepted_frames"],
              "filtered_global_3d_frame_rotation_angle_deg": filtered["angle_deg"],
              "filtered_global_3d_frame_translation_distance_m": filtered["translation_distance_m"],
              "bin_start_frames": np.array([start for start, _ in bins]),
              "bin_stop_frames_exclusive": np.array([stop for _, stop in bins])}
    for method in METHODS:
        arrays[f"{method}_R_12_per_frame"] = poses[method]["R"]
        arrays[f"{method}_t_12_per_frame"] = poses[method]["t"]
        arrays[f"{method}_inlier_body_mask"] = inliers[method]
    np.savez_compressed(out / f"{mode}_transforms.npz", **arrays)
    return summary


def save_figures(out: Path, mode: str, cache: dict, errors: dict,
                 poses: dict, motion: np.ndarray, filtered: dict) -> None:
    time = cache["frames"] / float(cache["fps"])
    fig, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=True)
    for method in METHODS:
        axes[0].plot(time, errors[method]["all_mean_px"], color=COLORS[method],
                     linewidth=1.2, label=LABELS[method])
        axes[1].plot(time, errors[method]["inlier_mean_px"], color=COLORS[method],
                     linewidth=1.2, label=LABELS[method])
    axes[0].set_ylabel("Mean pixel error\nall common body joints")
    axes[0].set_title("A. Same body joints, both camera directions", loc="left")
    axes[1].set_ylabel("Mean pixel error\nmethod's 3D inlier subset")
    axes[1].set_title("B. Method-specific inliers (selection favors each fitted pose)", loc="left")
    axes[2].plot(time, motion, color="#0f766e", linewidth=1)
    axes[2].set_ylabel("Observed 2D body motion\n(torso lengths/s)")
    axes[2].set_title("C. Image-plane motion proxy; depth motion may be missed", loc="left")
    axes[-1].set_xlabel("Time (s)")
    for axis in axes:
        axis.grid(alpha=.25)
    for axis in axes[:2]:
        axis.legend(ncol=2, fontsize=8)
    fig.suptitle(f"{mode}: all-frame cross-projection of five stereo poses")
    fig.text(.055, .012,
             "SIFT translation magnitude is fitted once from continuous MediaPipe 3D; all five poses are scored against MediaPipe 2D, "
             "including frames used to fit them. Lower in-sample error does not establish a more accurate physical camera pose.",
             fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .965))
    fig.savefig(out / f"{mode}_pixel_error_over_time.png", dpi=160)
    plt.close(fig)

    pairs = list(combinations(METHODS, 2))
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    for first, second in pairs:
        cosine = rotation_cosine(poses[first]["R"], poses[second]["R"])
        axis = axes[0] if first == "sift" else axes[1]
        axis.plot(time, cosine, linewidth=1.1,
                  label=f"{first} vs {second}")
    axes[0].set_title("A. Global SIFT rotation against each MediaPipe 3D rotation", loc="left")
    axes[1].set_title("B. MediaPipe 3D rotations against each other", loc="left")
    axes[0].set_ylabel("SO(3) rotation cosine\n1 = same rotation")
    axes[1].set_ylabel("SO(3) rotation cosine\n1 = same rotation")
    axes[-1].set_xlabel("Time (s)")
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend(ncol=2, fontsize=8)
    fig.suptitle(f"{mode}: pairwise rotation agreement for all five methods")
    fig.text(.055, .012, "Cosine = [trace(Ra Rb^T) - 1]/2. Agreement between fitted rotations does not identify ground truth.",
             fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    fig.savefig(out / f"{mode}_rotation_cosine_over_time.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(16, 5))
    for method in METHODS[1:]:
        distance = rotation_identity_distance(poses["sift"]["R"], poses[method]["R"])
        axis.plot(time, distance, label=f"SIFT vs {method}", color=COLORS[method],
                  linewidth=1.2)
    axis.set(xlabel="Time (s)", ylabel="Frobenius distance to identity",
             title="Relative rotation: ||R_SIFT R_3D^T - I||; zero means agreement")
    axis.legend(ncol=2)
    axis.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / f"{mode}_rotation_identity_distance_over_time.png", dpi=160)
    plt.close(fig)

    accepted = filtered["accepted_frames"]
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    for name, center in (("pooled global", "global_3d"),
                         ("inlier-frame mean", "filtered_global_3d")):
        angles = np.degrees(np.arccos(rotation_cosine(
            poses["frame_3d"]["R"], poses[center]["R"])))
        distances = np.linalg.norm(poses["frame_3d"]["t"] - poses[center]["t"], axis=1)
        color = COLORS[center]
        axes[0].plot(time, angles, color=color, linewidth=1, label=name)
        axes[1].plot(time, distances, color=color, linewidth=1, label=name)
    for axis, values in ((axes[0], filtered["angle_deg"]),
                         (axes[1], filtered["translation_distance_m"])):
        rejected = np.isfinite(values) & ~accepted
        axis.scatter(time[rejected], values[rejected], color="#dc2626", marker="x",
                     s=22, label="rejected frame")
        axis.grid(alpha=.25)
        axis.legend(ncol=3)
    axes[0].set_ylabel("Rotation difference (degrees)")
    axes[1].set_ylabel("Translation difference (m)")
    axes[1].set_xlabel("Time (s)")
    fig.suptitle(f"{mode}: framewise 3D poses compared with both global 3D fits")
    fig.tight_layout()
    fig.savefig(out / f"{mode}_frame_pose_outliers.png", dpi=160)
    plt.close(fig)


STABILITY_METHODS = (
    ("sift", "2D SIFT image features", "#dc2626"),
    ("continuous", "3D skeleton: continuous VIDEO", "#374151"),
    ("reset", "3D skeleton: tracker reset each bin", "#059669"),
    ("image", "3D skeleton: independent IMAGE", "#7c3aed"),
)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def stability_rows(analysis: Path, seconds: int) -> list[dict]:
    with np.load(analysis / f"{seconds}s_bin_transforms.npz") as data:
        rotations = {key: data[key].copy() for key in data.files if key.endswith("_R_12")}
        starts = data["bin_start_frames"].copy()
        stops = data["bin_stop_frames_exclusive"].copy()
    measurements = read_csv(analysis / f"{seconds}s_bins.csv")
    sift_measurements = read_csv(analysis / f"{seconds}s_sift_bins.csv")
    continuous = {int(row["bin_index"]): row for row in measurements
                  if row["mode"] == "continuous"}
    by_mode = {(row["mode"], int(row["bin_index"])): row
               for row in measurements}
    if len(continuous) != len(starts) or len(sift_measurements) != len(starts):
        raise ValueError(f"Incomplete {seconds}s bin metrics")
    rows = []
    for index, (start, stop) in enumerate(zip(starts, stops)):
        if int(sift_measurements[index]["bin_index"]) != index:
            raise ValueError(f"SIFT rows are out of bin order in {seconds}s data")
        reference = continuous[index]
        row = {"bin_seconds": seconds, "bin_index": index,
               "start_frame": int(start), "stop_frame_exclusive": int(stop),
               "start_s": float(reference["start_s"]),
               "stop_s": float(reference["stop_s"]),
               "motion_class": reference["motion_class"],
               "observed_2d_body_motion_torso_lengths_per_s": float(
                   reference["body_motion_torso_lengths_per_s"]),
               "mediapipe_pnp_hip_depth_motion_m_per_s": float(
                   reference["hip_depth_motion_m_per_s"]),
               "sift_training_matches": int(sift_measurements[index]["train_matches"]),
               "sift_heldout_matches": int(sift_measurements[index]["heldout_matches"])}
        for method, _, _ in STABILITY_METHODS:
            if method == "sift":
                bin_r = rotations["bin_2d_sift_R_12"][index]
                global_r = rotations["global_2d_sift_R_12"]
            else:
                bin_r = rotations[f"{method}_bin_3d_mediapipe_R_12"][index]
                global_r = rotations[f"{method}_global_3d_mediapipe_R_12"]
                row[f"{method}_3d_ransac_inlier_ratio"] = float(
                    by_mode[method, index]["ransac_inlier_ratio"])
            cosine = rotation_cosine(bin_r, global_r)
            row[f"{method}_bin_vs_global_rotation_cosine"] = cosine
            row[f"{method}_bin_vs_global_rotation_deg"] = float(
                np.degrees(np.arccos(cosine)))
        rows.append(row)
    return rows


def summarize_stability(rows: list[dict]) -> dict:
    output = {"bins": len(rows), "methods": {}}
    for method, _, _ in STABILITY_METHODS:
        key = f"{method}_bin_vs_global_rotation_cosine"
        angles = f"{method}_bin_vs_global_rotation_deg"
        values = np.array([row[key] for row in rows])
        output["methods"][method] = {
            "median_cosine": float(np.median(values)),
            "minimum_cosine": float(np.min(values)),
            "median_angle_deg": float(np.median([row[angles] for row in rows])),
            "maximum_angle_deg": float(np.max([row[angles] for row in rows])),
            "lowest_cosine_bin": int(rows[int(np.argmin(values))]["bin_index"]),
        }
    output["interpretation"] = (
        "A fixed camera pair has one true R. Bin-versus-global cosine measures "
        "fitted-rotation stability, not ground-truth accuracy. The global fit "
        "includes training frames from each bin. 2D body motion comes from "
        "MediaPipe image joints; hip-depth motion comes from MediaPipe 3D plus "
        "PnP, so neither is an independent physical depth measurement.")
    return output


def save_stability_plot(rows: list[dict], out: Path, seconds: int) -> None:
    centers = np.array([(row["start_s"] + row["stop_s"]) / 2 for row in rows])
    colors = {"still": "#2563eb", "middle": "#9ca3af", "moving": "#ea580c"}
    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True)
    for method, label, color in STABILITY_METHODS:
        axes[0].plot(centers,
                     [row[f"{method}_bin_vs_global_rotation_cosine"] for row in rows],
                     marker="o", color=color, label=label)
    axes[0].set_ylim(.80, 1.005)
    axes[0].set_ylabel("Rotation cosine\n(1 = same R)")
    axes[0].set_title("A. Is each bin's R consistent with its own method's global R?",
                      loc="left")
    axes[0].legend(ncol=2, fontsize=8)
    axes[1].bar(centers,
                [row["observed_2d_body_motion_torso_lengths_per_s"] for row in rows],
                width=seconds * .78,
                color=[colors[row["motion_class"]] for row in rows])
    axes[1].set_ylabel("2D body movement\n(torso lengths/s)")
    axes[1].set_title("B. Movement visible in the image (blue = least, orange = most)",
                      loc="left")
    axes[2].plot(centers,
                 [row["mediapipe_pnp_hip_depth_motion_m_per_s"] for row in rows],
                 marker="o", color="#a16207")
    axes[2].set_ylabel("Inferred hip-depth\nchange (m/s)")
    axes[2].set_title("C. Depth change inferred by MediaPipe + PnP (may itself be noisy)",
                      loc="left")
    for method, _, color in STABILITY_METHODS[1:]:
        axes[3].plot(centers, [row[f"{method}_3d_ransac_inlier_ratio"] for row in rows],
                     marker="o", color=color, label=method)
    axes[3].set_ylim(0, 1.05)
    axes[3].set_ylabel("3D fit inlier\nfraction")
    axes[3].set_title("D. Fraction of 3D joint pairs that agree with the bin's rigid fit",
                      loc="left")
    axes[3].legend(ncol=3, fontsize=8)
    axes[3].set_xlabel(f"Video time (seconds); one point per nonoverlapping {seconds}s bin")
    for axis in axes:
        axis.grid(alpha=.3)
    fig.suptitle(f"Camera-rotation stability across {seconds}-second bins", fontsize=15)
    fig.text(.05, .015,
             "Rotation cosine = (trace(R_bin R_global^T) - 1)/2 = cos(relative rotation angle). "
             "The SIFT and 3D curves compare each bin with a global fit from the same method.\n"
             "A lower cosine shows fitted rotations disagree; it does not identify which fit is correct. "
             "Panels B and C are motion proxies, not ground-truth depth labels.",
             fontsize=9, va="bottom")
    fig.tight_layout(rect=(0, .07, 1, .97), h_pad=1.5)
    fig.savefig(out / f"{seconds}s_rotation_stability.png", dpi=160)
    plt.close(fig)



def run_rotation_stability(analysis: Path) -> dict:
    """Regenerate the original 2 s/5 s bin stability CSVs and figures."""
    report = {}
    for seconds in (2, 5):
        rows = stability_rows(analysis, seconds)
        with (analysis / f"{seconds}s_rotation_stability.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        save_stability_plot(rows, analysis, seconds)
        report[f"{seconds}s"] = summarize_stability(rows)
    (analysis / "rotation_stability_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

def main() -> None:
    """Select a comparison, load synchronized caches, fit poses, then score."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotation-stability-only", action="store_true",
                        help="Regenerate 2 s/5 s bin-versus-global rotation reports")
    parser.add_argument("--stability-analysis", type=Path,
                        default=ROOT / "outputs/binned_pose/analysis")
    parser.add_argument("--mode", choices=("continuous", "reset", "image"),
                        default="continuous")
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs/binned_pose")
    parser.add_argument("--sift-pairs", type=Path,
                        default=ROOT / "outputs/binned_pose/sift_pairs_stride8.npz",
                        help=".npz SIFT matches produced by analyze_binned_pose_alignment.py")
    parser.add_argument("--recordings", type=Path, default=ROOT / "assets/recordings",
                        help="Synchronized videos used for SIFT match previews")
    parser.add_argument("--sift-preview-frames", type=int, default=6,
                        help="Number of evenly spaced matched frames to draw")
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "outputs/video_camera_calibration")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "outputs/binned_pose/analysis/four_pose_comparison")
    parser.add_argument("--camera2-calibration-width", type=int, default=1214)
    parser.add_argument("--camera2-video-width", type=int, default=3840)
    parser.add_argument("--threshold-m", type=float, default=.15)
    parser.add_argument("--global-ransac-iters", type=int, default=2000)
    parser.add_argument("--frame-ransac-iters", type=int, default=300)
    parser.add_argument("--sift-threshold-px", type=float, default=3.,
                        help="Essential-matrix RANSAC threshold in native pixels")
    parser.add_argument("--sift-ransac-iters", type=int, default=3000)
    args = parser.parse_args()
    if args.rotation_stability_only:
        print(json.dumps(run_rotation_stability(args.stability_analysis), indent=2))
        return
    if (args.threshold_m <= 0 or args.global_ransac_iters < 1
            or args.frame_ransac_iters < 1 or args.sift_threshold_px <= 0
            or args.sift_ransac_iters < 1 or args.sift_preview_frames < 1):
        parser.error("RANSAC thresholds and iteration counts must be positive")
    # Each cache has F synchronized frames, (F, 33, 2) image pixels,
    # (F, 33, 3) MediaPipe world XYZ and PnP camera XYZ. Camera 1 and 2
    # share frame indices. The SIFT scale below uses camera XYZ only.
    continuous = load_cache(args.cache / "continuous_pose.npz")
    cache_name = "reset_2s_pose.npz" if args.mode == "reset" else f"{args.mode}_pose.npz"
    cache = load_cache(args.cache / cache_name)
    if not np.array_equal(cache["frames"], continuous["frames"]):
        raise ValueError("Pose caches have different frame counts")
    fps = float(cache["fps"])
    bins = frame_bins(len(cache["frames"]), fps, 2)
    # Same body-joint mask for all inference modes, so mode comparisons can
    # use identical frames and body joints rather than mode-dependent detections.
    image = load_cache(args.cache / "image_pose.npz")
    reset = load_cache(args.cache / "reset_2s_pose.npz")
    mask = continuous["fit_mask"] & reset["fit_mask"] & image["fit_mask"]
    # mask: (F, 33) bool; body joints 11–32 only, valid in every inference mode.
    matrices, distortion = load_intrinsics(
        args.calibration, args.camera2_calibration_width,
        args.camera2_video_width)
    # The SIFT pose has one R and one scaled t, repeated to (F, 3, 3)/(F, 3).
    sift_pose, sift_details, sift_features = fit_sift_pose(
        args.sift_pairs, matrices, distortion, continuous, mask,
        args.sift_threshold_px, args.sift_ransac_iters)
    # Preview complete same-frame match sets, including global SIFT RANSAC outliers.
    available = np.unique(sift_features["pairs"]["frame"])
    preview_indices = np.unique(np.rint(np.linspace(
        0, len(available) - 1, min(args.sift_preview_frames, len(available)))).astype(int))
    preview_rows = [save_feature_preview(
        args.recordings, sift_features["pairs"], sift_features["ransac_inliers"],
        args.out / "sift_feature_matches" / f"frame_{int(available[index]):04d}.png",
        width=1280, frame=int(available[index])) for index in preview_indices]
    # Fit global, 2 s bin, and independent framewise 3D R,t on the same mask.
    poses, inliers, filtered = fit_3d_poses(cache, mask, bins, args.threshold_m,
                                          args.global_ransac_iters,
                                          args.frame_ransac_iters)
    poses["sift"] = sift_pose
    # common: (F, 33); exclude any joint with invalid projection in any method.
    errors, common = analyze(cache, poses, inliers, mask, matrices, distortion,
                              args.threshold_m)
    motion, _ = motion_series(continuous)
    summary = save_results(args.out, args.mode, cache, bins, poses, inliers,
                            errors, mask, common, sift_details, motion, filtered,
                            preview_rows)
    save_figures(args.out, args.mode, cache, errors, poses, motion, filtered)
    print(json.dumps({"mode": args.mode,
                      "summary": str(args.out / f"{args.mode}_summary.json"),
                      "mean_pixel_error_all": {
                          method: summary["methods"][method]["pooled_all_pixel_error_px"]["mean"]
                          for method in METHODS}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
