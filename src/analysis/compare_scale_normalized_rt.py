"""Fit reference-video R/T after body-scale normalization and evaluate on J."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.plot_multicam_quality import calculate_errors, load_npz, save_error_plot
from src.fusion.fuse_multicam import default_fixed_transforms, fuse_three
from src.pipeline.multicam_config import OUTPUT_ROOT
from src.registration.multicam_fit import fit_global_camera_transforms
from src.registration.rigid_registration import rotation_angle_deg
from src.registration.scale_normalized_rt import (CAMERAS, median_body_bone_m,
                                                   normalize_pose)


PAIRS = (("camera1", "camera2"), ("camera2", "camera1"),
         ("camera1", "camera3"), ("camera3", "camera1"),
         ("camera2", "camera3"), ("camera3", "camera2"))


def repeated_transforms(arrays: dict, count: int) -> dict:
    return {camera: (np.repeat(arrays[f"{camera}_global_3d_R"][:1], count, axis=0),
                     np.repeat(arrays[f"{camera}_global_3d_t"][:1], count, axis=0))
            for camera in CAMERAS[1:]}


def median_3d_gaps(fused: dict) -> dict:
    result = {}
    for first, second in (("camera1", "camera2"), ("camera1", "camera3"),
                          ("camera2", "camera3")):
        valid = ((fused[f"{first}_weight"] > 0) & (fused[f"{second}_weight"] > 0))
        distance = np.linalg.norm(fused[f"{first}_aligned_xyz"]
                                  - fused[f"{second}_aligned_xyz"], axis=2)
        result[f"{first}_to_{second}"] = float(np.median(distance[valid]))
    return result


def own_camera_pixel_error(pose: dict, calibration: Path,
                           visibility: float = .5) -> dict:
    """Measure the 2D distortion introduced by resizing a camera's 3D pose."""
    result = {}
    for camera in CAMERAS:
        xyz = pose[f"{camera}_camera_xyz"]
        uv = pose[f"{camera}_uv"]
        vis = pose[f"{camera}_visibility"]
        good = (np.isfinite(xyz).all(2) & (xyz[:, :, 2] > 0)
                & np.isfinite(uv).all(2) & (vis >= visibility))
        good[:, :11] = False
        matrix = np.load(calibration / f"{camera}_K.npy")
        distortion = np.load(calibration / f"{camera}_dist.npy")
        projected, _ = cv2.projectPoints(xyz[good].reshape(-1, 1, 3),
                                         np.zeros(3), np.zeros(3),
                                         matrix, distortion)
        result[camera] = float(np.median(np.linalg.norm(
            projected.reshape(-1, 2) - uv[good], axis=1)))
    return result


def compare_plot(original: dict, normalized: dict, path: Path,
                 scale_target: str) -> None:
    labels = [f"C{source[-1]} → C{target[-1]}" for source, target in PAIRS]
    keys = [f"{source}_to_{target}" for source, target in PAIRS]
    old = [np.nanmedian(original[key]["all_joint_px"]) for key in keys]
    new = [np.nanmedian(normalized[key]["all_joint_px"]) for key in keys]
    positions = np.arange(len(keys))
    fig, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    axis.barh(positions - .19, old, height=.38, color="#718ca8",
              label="Reference R/T on original J poses")
    new_label = ("Camera-matched reference R/T on original J poses"
                 if scale_target == "matching_j_camera" else
                 "Common-size reference R/T on normalized J poses")
    axis.barh(positions + .19, new, height=.38, color="#db8b43",
              label=new_label)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlabel("Median cross-camera pixel error on J")
    axis.set_title("Reference-video R/T transfer before and after body-size normalization")
    axis.grid(axis="x", alpha=.22)
    axis.set_axisbelow(True)
    fig.legend(loc="lower center", bbox_to_anchor=(.5, -.035), ncol=2,
               fontsize=9, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def default_reference_pose(root: Path, baseline_transform: Path) -> Path:
    alternative = root / "placement_comparison/translation_only"
    if baseline_transform.resolve() == (alternative / "transforms/rt.npz").resolve():
        return alternative / "poses/rt.npz"
    return root / "poses/rt.npz"


def run(root: Path, sequence: str = "J", *, subject_pose: Path | None = None,
        reference_pose: Path | None = None,
        baseline_transforms: Path | None = None,
        scale_target: str = "matching_j_camera",
        render: bool = False, stride: int = 3) -> dict:
    subject_pose = subject_pose or root / "poses" / f"{sequence}.npz"
    baseline_transforms = baseline_transforms or default_fixed_transforms(
        subject_pose.parent, root, sequence)
    reference_pose = reference_pose or default_reference_pose(root, baseline_transforms)
    subject = load_npz(subject_pose)
    reference = load_npz(reference_pose)
    baseline = load_npz(baseline_transforms)
    j_sizes = {camera: median_body_bone_m(subject, camera) for camera in CAMERAS}
    if scale_target == "matching_j_camera":
        target_sizes = j_sizes
        output_name = "camera_matched_rt"
    elif scale_target == "common_j_camera1":
        target_sizes = {camera: j_sizes["camera1"] for camera in CAMERAS}
        output_name = "scale_normalized_rt"
    else:
        raise ValueError(f"Unknown scale target: {scale_target}")
    reference_normalized, reference_scales = normalize_pose(reference, target_sizes)
    subject_normalized, subject_scales = normalize_pose(subject, target_sizes)
    if scale_target == "matching_j_camera":
        # A scale factor of exactly one should leave J's original camera poses intact.
        subject_normalized = subject
    fitted, fit_statistics = fit_global_camera_transforms(reference_normalized)

    out = root / "samples" / sequence / output_name
    out.mkdir(parents=True, exist_ok=True)
    transform_path = out / "transforms.npz"
    fused_path = out / "fused.npz"
    np.savez_compressed(transform_path, **fitted)
    np.savez_compressed(out / "normalized_reference_pose.npz", **reference_normalized)
    np.savez_compressed(out / "normalized_pose.npz", **subject_normalized)
    fused = fuse_three(subject_normalized, fitted, "global_3d")
    np.savez_compressed(fused_path, **fused)
    baseline_fused = fuse_three(subject, baseline, "global_3d")
    calibration = root / "calibration"
    count = len(subject["frames"])
    original_error = calculate_errors(
        subject, baseline_fused, repeated_transforms(baseline, count), calibration)
    normalized_error = calculate_errors(
        subject_normalized, fused, repeated_transforms(fitted, count), calibration)
    quality = root / "plots/quality" / sequence
    quality_plot = quality / f"3d_global_{output_name}_cross_camera_pixel_error.png"
    comparison_plot = quality / f"3d_global_{output_name}_vs_baseline.png"
    save_error_plot(sequence, f"global_3d · {output_name} reference R/T", fused,
                    normalized_error, quality_plot, out / "cross_camera_pixel_error.csv")
    compare_plot(original_error, normalized_error, comparison_plot, scale_target)

    def medians(error):
        return {key: float(np.nanmedian(value["all_joint_px"]))
                for key, value in error.items()}

    original_medians = medians(original_error)
    normalized_medians = medians(normalized_error)
    summary = {
        "sequence": sequence,
        "reference_pose": str(reference_pose), "subject_pose": str(subject_pose),
        "baseline_transforms": str(baseline_transforms),
        "scale_target": scale_target, "target_bone_m": target_sizes,
        "scale_measure": "median across frames of median visible major-body-bone lengths",
        "scale_anchor": "per-frame visible body-joint centroid in each camera",
        "reference_scale": reference_scales, "subject_scale": subject_scales,
        "reference_fit": fit_statistics,
        "baseline_to_normalized_transform_change": {
            camera: {
                "rotation_difference_deg": rotation_angle_deg(
                    baseline[f"{camera}_global_3d_R"][0],
                    fitted[f"{camera}_global_3d_R"][0]),
                "translation_difference_m": float(np.linalg.norm(
                    baseline[f"{camera}_global_3d_t"][0]
                    - fitted[f"{camera}_global_3d_t"][0]))}
            for camera in CAMERAS[1:]},
        "baseline_median_cross_camera_px": original_medians,
        "normalized_median_cross_camera_px": normalized_medians,
        "normalized_minus_baseline_median_px": {
            key: normalized_medians[key] - original_medians[key]
            for key in original_medians},
        "baseline_median_3d_gap_m": median_3d_gaps(baseline_fused),
        "normalized_median_3d_gap_m": median_3d_gaps(fused),
        "baseline_own_camera_median_px": own_camera_pixel_error(subject, calibration),
        "normalized_own_camera_median_px": own_camera_pixel_error(
            subject_normalized, calibration),
        "transforms": str(transform_path), "fused": str(fused_path),
        "normalized_reference_pose": str(out / "normalized_reference_pose.npz"),
        "normalized_subject_pose": str(out / "normalized_pose.npz"),
        "quality_plot": str(quality_plot), "comparison_plot": str(comparison_plot),
        "interpretation_limit": "Body-scale normalization changes the inferred pose geometry; lower cross-view error does not establish a physical camera R/T."}
    if render:
        from src.visualization.render_cross_camera_overlay import render as render_overlay
        from src.visualization.render_transferred_skeletons_3d import (
            SOURCES, VIEWS, render as render_xyz)
        videos = root / "plots/videos" / sequence
        stem = f"3d_global_{output_name}"
        summary["overlay_video"] = render_overlay(
            sequence, "global_3d", root,
            videos / f"{stem}_cross_camera_3d_to_2d_overlay.mp4",
            quality / f"{stem}_cross_camera_overlay_preview.png",
            stride, None, 960, output_name.replace("_", " "),
            fused_path, transform_path, subject_pose)
        summary["xyz_video"] = render_xyz(
            fused_path, videos / f"{stem}_cameras_only_oblique_xyz.mp4",
            quality / f"{stem}_cameras_only_oblique_xyz_preview.png",
            quality / f"{stem}_cameras_only_oblique_xyz_montage.png",
            stride, None, SOURCES[:3], VIEWS[:1])
        from src.visualization.render_rt_side_by_side import stack_pair
        pair_stem = f"3d_global_rt_recording_vs_{output_name}"
        for original, matched, name, scale in (
                (videos / "3d_global_cross_camera_3d_to_2d_overlay.mp4",
                 videos / f"{stem}_cross_camera_3d_to_2d_overlay.mp4",
                 "cross_camera_pixel_overlay", .75),
                (videos / "3d_global_rt_recording_cameras_only_oblique_xyz.mp4",
                 videos / f"{stem}_cameras_only_oblique_xyz.mp4",
                 "cameras_only_oblique_xyz", 1.)):
            if original.exists() and stride == 3:
                stack_pair(original, matched, videos / f"{pair_stem}_{name}_side_by_side.mp4",
                           quality / f"{pair_stem}_{name}_side_by_side_preview.png",
                           scale, f"REFERENCE R/T | ORIGINAL {sequence}",
                           f"CAMERA-MATCHED REFERENCE R/T | {sequence}" if
                           scale_target == "matching_j_camera" else
                           f"COMMON-SIZE REFERENCE R/T | {sequence}")
    elif (out / "comparison.json").exists():
        previous = json.loads((out / "comparison.json").read_text())
        for key in ("overlay_video", "xyz_video"):
            record = previous.get(key)
            if record and Path(record.get("output", record.get("video", ""))).exists():
                summary[key] = record
    videos = root / "plots/videos" / sequence
    stem = f"3d_global_rt_recording_vs_{output_name}"
    summary["comparison_videos"] = {
        kind: str(path) for kind, path in {
            "pixel_overlay": videos / f"{stem}_cross_camera_pixel_overlay_side_by_side.mp4",
            "camera_xyz": videos / f"{stem}_cameras_only_oblique_xyz_side_by_side.mp4"
        }.items() if path.exists()}
    (out / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", nargs="?", default="J")
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--subject-pose", type=Path)
    parser.add_argument("--reference-pose", type=Path)
    parser.add_argument("--baseline-transforms", type=Path)
    parser.add_argument("--scale-target", choices=("matching_j_camera", "common_j_camera1"),
                        default="matching_j_camera",
                        help="Match each reference camera to J's own size, or normalize all cameras to J camera 1")
    parser.add_argument("--render", action="store_true", help="Render normalized J overlay and 3D videos")
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    summary = run(args.root, args.sequence, subject_pose=args.subject_pose,
                  reference_pose=args.reference_pose,
                  baseline_transforms=args.baseline_transforms,
                  scale_target=args.scale_target,
                  render=args.render, stride=args.stride)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
