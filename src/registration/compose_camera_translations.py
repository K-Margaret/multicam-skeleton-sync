"""Estimate pairwise camera translations by composing own-view pose translations.

For synchronized hip-centered MediaPipe poses, X_i = W_i + T_i. Holding an
existing camera rotation R_ij fixed gives a per-frame camera translation
t_ij = T_j - R_ij T_i. A robust temporal median makes one global t_ij.
"""

import argparse
import csv
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.compare_scale_normalized_rt import default_reference_pose
from src.analysis.plot_multicam_quality import (
    PAIRS as DIRECTED_PAIRS, calculate_errors, frame_median, load_npz,
    project_direct_pair, save_error_plot)
from src.fusion.fuse_multicam import default_fixed_transforms, fuse_three
from src.pipeline.multicam_config import OUTPUT_ROOT
from src.registration.scale_normalized_rt import CAMERAS


PAIRS = (("camera1", "camera2"), ("camera1", "camera3"),
         ("camera2", "camera3"))


def own_view_translations(pose: dict, camera: str, visibility: float = .5,
                          min_body_joints: int = 8) -> tuple[np.ndarray, dict]:
    """Recover each frame's fitted T from camera_xyz = world_xyz + T."""
    world = np.asarray(pose[f"{camera}_world_xyz"], dtype=float)
    camera_xyz = np.asarray(pose[f"{camera}_camera_xyz"], dtype=float)
    vis = np.asarray(pose[f"{camera}_visibility"], dtype=float)
    if world.shape != camera_xyz.shape or world.shape[1:] != (33, 3):
        raise ValueError(f"Unexpected pose shape for {camera}")
    valid = (np.isfinite(world).all(2) & np.isfinite(camera_xyz).all(2)
             & (camera_xyz[:, :, 2] > 0) & np.isfinite(vis)
             & (vis >= visibility))
    valid[:, :11] = False
    counts = valid.sum(axis=1)
    translations = np.full((len(world), 3), np.nan)
    deviations = []
    for frame in np.flatnonzero(counts >= min_body_joints):
        differences = camera_xyz[frame, valid[frame]] - world[frame, valid[frame]]
        estimate = np.median(differences, axis=0)
        deviation = float(np.max(np.linalg.norm(differences - estimate, axis=1)))
        # A nonzero spread means this was not a translation-only placement.
        if deviation > 1e-4:
            raise ValueError(f"{camera} frame {frame} is not translation-only "
                             f"(maximum joint offset difference {deviation:.5f} m)")
        translations[frame] = estimate
        deviations.append(deviation)
    return translations, {"valid_frames": int(np.isfinite(translations).all(1).sum()),
                          "total_frames": len(world),
                          "median_visible_body_joints": float(np.median(counts)),
                          "max_translation_only_deviation_m": max(deviations, default=None)}


def pair_rotations(transform: dict) -> dict:
    r12 = np.asarray(transform["camera2_global_3d_R"][0], dtype=float)
    r13 = np.asarray(transform["camera3_global_3d_R"][0], dtype=float)
    rotations = {("camera1", "camera2"): r12,
                 ("camera1", "camera3"): r13,
                 ("camera2", "camera3"): r13 @ r12.T}
    for pair, rotation in rotations.items():
        if (not np.isfinite(rotation).all()
                or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3)
                or np.linalg.det(rotation) < .99):
            raise ValueError(f"Invalid rotation for {pair}")
    return rotations


def robust_translation(candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    valid = np.isfinite(candidates).all(axis=1)
    if valid.sum() < 10:
        raise ValueError("Too few paired frames for a global camera translation")
    first = np.median(candidates[valid], axis=0)
    distances = np.linalg.norm(candidates - first, axis=1)
    center_distance = float(np.median(distances[valid]))
    mad = float(np.median(np.abs(distances[valid] - center_distance)))
    cutoff = max(.15, center_distance + 3 * 1.4826 * mad)
    inlier = valid & (distances <= cutoff)
    if inlier.sum() < 10:
        raise ValueError("Too few inlier frames for a global camera translation")
    estimate = np.median(candidates[inlier], axis=0)
    remaining = np.linalg.norm(candidates[inlier] - estimate, axis=1)
    return estimate, inlier, {
        "paired_frames": int(valid.sum()), "inlier_frames": int(inlier.sum()),
        "outlier_cutoff_m": cutoff,
        "median_frame_translation_deviation_m": float(np.median(remaining)),
        "p90_frame_translation_deviation_m": float(np.percentile(remaining, 90)),
        "translation_m": estimate.tolist(),
        "baseline_length_m": float(np.linalg.norm(estimate))}


def compose(pose: dict, rotation_source: dict, visibility: float = .5
           ) -> tuple[dict, dict, dict]:
    """Compose all three camera pairs, then save camera-1 anchored transforms."""
    own = {}
    own_details = {}
    for camera in CAMERAS:
        own[camera], own_details[camera] = own_view_translations(
            pose, camera, visibility)
    rotations = pair_rotations(rotation_source)
    pair_values = {}
    pair_details = {}
    arrays = {"frames": pose["frames"], "fps": pose["fps"]}
    for first, second in PAIRS:
        rotation = rotations[first, second]
        candidates = own[second] - own[first] @ rotation.T
        estimate, inlier, details = robust_translation(candidates)
        pair_values[first, second] = estimate
        pair_details[f"{first}_to_{second}"] = details
        name = f"{first}_to_{second}"
        arrays[f"{name}_frame_t"] = candidates
        arrays[f"{name}_inlier"] = inlier
        arrays[f"{name}_R"] = rotation
        arrays[f"{name}_global_t"] = estimate
        if first == "camera1":
            arrays[f"{second}_global_3d_R"] = rotation[None]
            arrays[f"{second}_global_3d_t"] = estimate[None]
    for camera in CAMERAS:
        arrays[f"{camera}_own_frame_T"] = own[camera]
    r23 = rotations["camera2", "camera3"]
    t23_from_anchor = (pair_values["camera1", "camera3"]
                       - r23 @ pair_values["camera1", "camera2"])
    details = {"own_view": own_details, "pairs": pair_details,
               "camera2_to_camera3_via_camera1_t_m": t23_from_anchor.tolist(),
               "direct_vs_via_camera1_t23_difference_m": float(np.linalg.norm(
                   pair_values["camera2", "camera3"] - t23_from_anchor))}
    return arrays, details, own


def repeated(transforms: dict, count: int) -> dict:
    return {camera: (np.repeat(transforms[f"{camera}_global_3d_R"][:1],
                                      count, axis=0),
                     np.repeat(transforms[f"{camera}_global_3d_t"][:1],
                                      count, axis=0)) for camera in CAMERAS[1:]}


def median_errors(errors: dict) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {key: float(np.nanmedian(value["all_joint_px"]))
                for key, value in errors.items()}


def pair_gap(fused: dict) -> dict:
    result = {}
    for first, second in PAIRS:
        valid = (fused[f"{first}_weight"] > 0) & (fused[f"{second}_weight"] > 0)
        gap = np.linalg.norm(fused[f"{first}_aligned_xyz"]
                             - fused[f"{second}_aligned_xyz"], axis=2)
        result[f"{first}_to_{second}"] = float(np.median(gap[valid]))
    return result


def direct_pair_errors(pose: dict, fused: dict, transforms: dict,
                       calibration: Path) -> dict:
    """Evaluate all six directions with each pair's own composed translation."""
    result = {}
    for source, target in DIRECTED_PAIRS[:6]:
        matrix = np.load(calibration / f"{target}_K.npy")
        distortion = np.load(calibration / f"{target}_dist.npy")
        projected, depth_valid = project_direct_pair(
            pose[f"{source}_camera_xyz"], source, target,
            transforms, matrix, distortion)
        observed = pose[f"{target}_uv"]
        valid = (depth_valid & (fused[f"{source}_weight"] > 0)
                 & (fused[f"{target}_weight"] > 0)
                 & np.isfinite(observed).all(2) & np.isfinite(projected).all(2))
        valid[:, :11] = False
        error = np.full(valid.shape, np.nan)
        error[valid] = np.linalg.norm(projected[valid] - observed[valid], axis=1)
        median, count = frame_median(error)
        result[f"{source}_to_{target}"] = {"median_px": median,
                                           "joint_count": count,
                                           "all_joint_px": error}
    return result


def save_direct_pair_csv(results: dict, frames: np.ndarray, fps: float,
                         path: Path) -> None:
    keys = list(results)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "time_s", *[f"{key}_median_px" for key in keys],
                         *[f"{key}_joint_count" for key in keys]])
        for index, frame in enumerate(frames):
            writer.writerow([int(frame), float(frame / fps),
                             *[float(results[key]["median_px"][index]) for key in keys],
                             *[int(results[key]["joint_count"][index]) for key in keys]])


def comparison_plot(medians: dict, path: Path, sequence: str) -> None:
    keys = [f"{a}_to_{b}" for a, b in DIRECTED_PAIRS[:6]]
    labels = [f"C{a[-1]} → C{b[-1]}" for a, b in DIRECTED_PAIRS[:6]]
    colors = {"baseline": "#76879b", "reference": "#23879b", "subject": "#c57432"}
    legend = {"baseline": "Joint-fitted R/T", "reference": "Fitting-video T",
              "subject": f"{sequence}-video T"}
    y = np.arange(len(keys))
    fig, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    for offset, label in ((-.25, "baseline"), (0, "reference"), (.25, "subject")):
        axis.barh(y + offset, [medians[label][key] for key in keys],
                  height=.24, color=colors[label], label=legend[label])
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlabel("Median cross-camera pixel error on " + sequence)
    axis.set_title("Composing camera translation from own-view pose translations")
    axis.grid(axis="x", alpha=.22)
    axis.set_axisbelow(True)
    axis.legend(title="T source")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def run(root: Path, sequence: str, *, reference_pose: Path | None = None,
        subject_pose: Path | None = None, rotations_path: Path | None = None,
        visibility: float = .5, render: bool = False, stride: int = 3) -> dict:
    if stride < 1:
        raise ValueError("stride must be positive")
    subject_pose = subject_pose or root / "poses" / f"{sequence}.npz"
    rotations_path = rotations_path or default_fixed_transforms(
        subject_pose.parent, root, sequence)
    reference_pose = reference_pose or default_reference_pose(root, rotations_path)
    reference = load_npz(reference_pose)
    subject = load_npz(subject_pose)
    rotations = load_npz(rotations_path)
    baseline = {key: rotations[key] for camera in CAMERAS[1:]
                for key in (f"{camera}_global_3d_R", f"{camera}_global_3d_t")}
    out = root / "samples" / sequence / "own_t_composition"
    out.mkdir(parents=True, exist_ok=True)
    candidates = {}
    details = {}
    for label, pose in (("reference", reference), ("subject", subject)):
        candidates[label], details[label], _ = compose(pose, rotations, visibility)
        np.savez_compressed(out / f"{label}_transforms.npz", **candidates[label])
    fused = {"baseline": fuse_three(subject, baseline, "global_3d")}
    fused.update({label: fuse_three(subject, transforms, "global_3d")
                  for label, transforms in candidates.items()})
    np.savez_compressed(out / "baseline_fused.npz", **fused["baseline"])
    for label in ("reference", "subject"):
        np.savez_compressed(out / f"{label}_fused.npz", **fused[label])
    errors = {label: calculate_errors(subject, values,
                                     repeated(baseline if label == "baseline" else
                                              candidates[label], len(subject["frames"])),
                                     root / "calibration")
              for label, values in fused.items()}
    medians = {label: median_errors(result) for label, result in errors.items()}
    direct_errors = {label: direct_pair_errors(
        subject, fused[label], candidates[label], root / "calibration")
        for label in ("reference", "subject")}
    direct_medians = {"baseline": {key: medians["baseline"][key]
                                   for key in direct_errors["reference"]}}
    direct_medians.update({label: median_errors(values)
                           for label, values in direct_errors.items()})
    for label, results in direct_errors.items():
        save_direct_pair_csv(results, subject["frames"], float(subject["fps"]),
                             out / f"{label}_direct_pair_pixel_error.csv")
    quality = root / "plots/quality" / sequence
    videos = root / "plots/videos" / sequence
    for label in ("reference", "subject"):
        save_error_plot(sequence, f"global 3D · own T {label}", fused[label],
                        errors[label], quality / f"3d_global_own_t_{label}_cross_camera_pixel_error.png",
                        out / f"{label}_cross_camera_pixel_error.csv")
    compare_path = quality / "3d_global_own_t_composition_pixel_error_comparison.png"
    comparison_plot(direct_medians, compare_path, sequence)
    summary = {
        "sequence": sequence,
        "method": "T_i = camera_i_xyz - world_i_xyz; t_ij = median(T_j - R_ij T_i)",
        "rotation_source": str(rotations_path),
        "rotation_policy": "same fixed reference global_3d R for baseline, reference T and subject T",
        "reference_pose": str(reference_pose), "subject_pose": str(subject_pose),
        "visibility_threshold": visibility, "composition": details,
        "transforms": {label: str(out / f"{label}_transforms.npz")
                       for label in ("reference", "subject")},
        "fused": {label: str(out / f"{label}_fused.npz")
                  for label in ("reference", "subject")},
        "median_cross_camera_pixel_error": medians,
        "direct_pair_median_cross_camera_pixel_error": direct_medians,
        "direct_pair_overlay_policy": ("2D overlay applies each pair's direct "
                                       "translation; 3D fusion uses camera 1 as "
                                       "base and routes camera 2 to 3 through it"),
        "median_3d_joint_gap_m": {label: pair_gap(values)
                                  for label, values in fused.items()},
        "pixel_error_comparison_plot": str(compare_path),
        "interpretation_limit": ("The two MediaPipe world skeletons are independent and only "
                                 "approximately share a hip origin. Own-view T is pose and "
                                 "scale dependent. Subject-derived T is evaluated in sample; "
                                 "these are diagnostic camera translations, not calibrated extrinsics.")}
    if render:
        from src.visualization.render_cross_camera_overlay import render as render_overlay
        from src.visualization.render_transferred_skeletons_3d import (
            SOURCES, VIEWS, render as render_xyz)
        from src.visualization.stack_rt_three_way import stack_vertical

        summary["videos"] = {}
        clouds = []
        for values in fused.values():
            for camera in CAMERAS:
                xyz = values[f"{camera}_aligned_xyz"]
                valid = (values[f"{camera}_weight"] > 0) & np.isfinite(xyz).all(2)
                clouds.append(xyz[valid])
        all_points = np.concatenate(clouds)
        axis_low = np.quantile(all_points, .001, axis=0)
        axis_high = np.quantile(all_points, .999, axis=0)
        padding = np.maximum(.10 * (axis_high - axis_low), .08)
        shared_limits = (axis_low - padding, axis_high + padding)
        summary["shared_xyz_axis_low_m"] = shared_limits[0].tolist()
        summary["shared_xyz_axis_high_m"] = shared_limits[1].tolist()
        baseline_pixel = videos / "3d_global_own_t_baseline_cross_camera_3d_to_2d_overlay.mp4"
        summary["videos"]["baseline_pixel"] = render_overlay(
            sequence, "global_3d", root, baseline_pixel,
            quality / "3d_global_own_t_baseline_cross_camera_overlay_preview.png",
            stride, None, 960, "joint-fitted baseline", out / "baseline_fused.npz",
            rotations_path, subject_pose)
        baseline_xyz = videos / "3d_global_own_t_baseline_cameras_only_oblique_xyz.mp4"
        summary["videos"]["baseline_xyz"] = render_xyz(
            out / "baseline_fused.npz",
            baseline_xyz,
            quality / "3d_global_own_t_baseline_cameras_only_oblique_xyz_preview.png",
            quality / "3d_global_own_t_baseline_cameras_only_oblique_xyz_montage.png",
            stride, None, SOURCES[:3], VIEWS[:1], shared_limits)
        for label in ("reference", "subject"):
            stem = f"3d_global_own_t_{label}"
            transform_path = out / f"{label}_transforms.npz"
            fused_path = out / f"{label}_fused.npz"
            overlay = render_overlay(
                sequence, "global_3d", root,
                videos / f"{stem}_cross_camera_3d_to_2d_overlay.mp4",
                quality / f"{stem}_cross_camera_overlay_preview.png",
                stride, None, 960, f"own T {label}", fused_path,
                transform_path, subject_pose, transform_path)
            xyz = render_xyz(
                fused_path, videos / f"{stem}_cameras_only_oblique_xyz.mp4",
                quality / f"{stem}_cameras_only_oblique_xyz_preview.png",
                quality / f"{stem}_cameras_only_oblique_xyz_montage.png",
                stride, None, SOURCES[:3], VIEWS[:1], shared_limits)
            summary["videos"][label] = {"pixel_overlay": overlay,
                                         "camera_xyz": xyz}
        if baseline_pixel.exists() and baseline_xyz.exists() and stride == 3:
            for kind, sources, width in (
                    ("pixel_overlay", (baseline_pixel,
                     videos / "3d_global_own_t_reference_cross_camera_3d_to_2d_overlay.mp4",
                     videos / "3d_global_own_t_subject_cross_camera_3d_to_2d_overlay.mp4"), 1920),
                    ("xyz", (baseline_xyz,
                     videos / "3d_global_own_t_reference_cameras_only_oblique_xyz.mp4",
                     videos / "3d_global_own_t_subject_cameras_only_oblique_xyz.mp4"), None)):
                stacked = stack_vertical(
                    sources,
                    videos / f"3d_global_own_t_baseline_vs_reference_vs_subject_{kind}_vertical.mp4",
                    quality / f"3d_global_own_t_baseline_vs_reference_vs_subject_{kind}_vertical_preview.png",
                    ("BASELINE | JOINT-FITTED R/T",
                     "COMPOSED T | FITTING VIDEO",
                     f"COMPOSED T | {sequence} VIDEO"), width)
                summary["videos"][f"vertical_{kind}"] = stacked
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", nargs="?", default="J")
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--reference-pose", type=Path)
    parser.add_argument("--subject-pose", type=Path)
    parser.add_argument("--rotations", type=Path,
                        help="Reference global_3d transform file; only R is reused")
    parser.add_argument("--visibility", type=float, default=.5)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    result = run(args.root, args.sequence, reference_pose=args.reference_pose,
                 subject_pose=args.subject_pose, rotations_path=args.rotations,
                 visibility=args.visibility, render=args.render, stride=args.stride)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
