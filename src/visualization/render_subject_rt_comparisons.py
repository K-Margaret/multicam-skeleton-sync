"""Compare reference and subject-fitted global R/T for three-camera samples."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.pipeline.multicam_config import OUTPUT_ROOT
from src.fusion.fuse_multicam import fuse_three
from src.registration.multicam_fit import fit_global_camera_transforms
from src.analysis.plot_multicam_quality import calculate_errors, load_npz, transforms_for_mode
from src.visualization.render_cross_camera_overlay import render as render_overlay
from src.visualization.render_rt_side_by_side import stack_pair
from src.visualization.render_transferred_skeletons_3d import (SOURCES, VIEWS,
                                                         render as render_xyz)

SUBJECTS = ("K", "M", "Y", "J-Dance")


def fit_subject(pose: dict, path: Path) -> dict:
    arrays, statistics = fit_global_camera_transforms(pose)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return statistics


def median_pixel_errors(pose: dict, fused: dict, transforms_path: Path,
                        root: Path, subject: str) -> dict:
    transforms = transforms_for_mode("global_3d", subject, root,
                                     len(pose["frames"]), transforms_path)
    errors = calculate_errors(pose, fused, transforms, root / "calibration")
    return {key: float(np.nanmedian(value["all_joint_px"]))
            for key, value in errors.items()}


def run_subject(subject: str, root: Path,
                pose_root: Path | None = None,
                reference_transforms: Path | None = None,
                pose_mode: str = "auto") -> dict:
    alternative = root / "placement_comparison/translation_only"
    alternative_pose = alternative / "poses" / f"{subject}.npz"
    primary_pose = root / "poses" / f"{subject}.npz"
    if pose_root is not None:
        pose_path = pose_root / f"{subject}.npz"
    elif pose_mode == "translation_only":
        pose_path = alternative_pose
    elif pose_mode == "primary":
        pose_path = primary_pose
    elif pose_mode == "auto":
        pose_path = alternative_pose if alternative_pose.exists() else primary_pose
    else:
        raise ValueError(f"Unknown pose mode: {pose_mode}")
    rt_path = (reference_transforms or
               (alternative / "transforms/rt.npz" if pose_path == alternative_pose
                else root / "transforms/rt.npz"))
    pose = load_npz(pose_path)
    rt_transforms = load_npz(rt_path)
    samples = root / "samples" / subject
    baseline_dir = samples / "rt_recording_global_3d"
    fitted_dir = samples / "subject_fitted_global_3d"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    fitted_dir.mkdir(parents=True, exist_ok=True)
    fitted_path = fitted_dir / "transforms.npz"
    print(f"{subject}: fitting global camera R/T from all valid pose pairs", flush=True)
    fit_statistics = fit_subject(pose, fitted_path)
    fitted_transforms = load_npz(fitted_path)
    fused = {}
    for label, transforms, directory in (
            ("rt_recording", rt_transforms, baseline_dir),
            ("subject_fitted", fitted_transforms, fitted_dir)):
        fused[label] = fuse_three(pose, transforms, "global_3d")
        np.savez_compressed(directory / "fused.npz", **fused[label])

    videos = root / "plots/videos" / subject
    quality = root / "plots/quality" / subject
    summaries = {}
    for label, transform_path, directory in (
            ("rt_recording", rt_path, baseline_dir),
            ("subject_fitted", fitted_path, fitted_dir)):
        prefix = f"3d_global_{label}"
        overlay_path = videos / f"{prefix}_cross_camera_3d_to_2d_overlay.mp4"
        xyz_path = videos / f"{prefix}_cameras_only_oblique_xyz.mp4"
        print(f"{subject}: rendering {label} pixel overlay", flush=True)
        overlay = render_overlay(
            subject, "global_3d", root, overlay_path,
            quality / f"{prefix}_cross_camera_overlay_preview.png",
            3, None, 960, label.replace("_", " "), directory / "fused.npz",
            transform_path, pose_path)
        print(f"{subject}: rendering {label} camera XYZ", flush=True)
        xyz = render_xyz(
            directory / "fused.npz", xyz_path,
            quality / f"{prefix}_cameras_only_oblique_xyz_preview.png",
            quality / f"{prefix}_cameras_only_oblique_xyz_montage.png",
            3, None, SOURCES[:3], VIEWS[:1])
        summaries[label] = {
            "overlay": overlay, "xyz": xyz,
            "median_cross_camera_pixel_error": median_pixel_errors(
                pose, fused[label], transform_path, root, subject)}

    comparisons = {}
    for kind, suffix, scale in (
            ("cross_camera_pixel_overlay", "cross_camera_3d_to_2d_overlay", .75),
            ("transferred_skeletons_xyz", "cameras_only_oblique_xyz", 1.)):
        stem = f"3d_global_rt_recording_vs_subject_fitted_{kind}_side_by_side"
        comparisons[kind] = stack_pair(
            videos / f"3d_global_rt_recording_{suffix}.mp4",
            videos / f"3d_global_subject_fitted_{suffix}.mp4",
            videos / f"{stem}.mp4", quality / f"{stem}_preview.png", scale,
            "SEPARATE RT RECORDING | global R/T",
            f"{subject} VIDEO | subject-fitted global R/T")
    summary = {"sequence": subject, "pose_source": str(pose_path),
               "pose_placement": "translation_only",
               "rt_recording_transform": str(rt_path),
               "subject_transform": str(fitted_path),
               "fit_method": "600-trial 3D RANSAC; 0.15 m inliers; final least-squares rigid fit",
               "fit_statistics": fit_statistics, "renders": summaries,
               "comparisons": comparisons,
               "interpretation_limit": "Subject-fitted R/T is evaluated on the same poses used for fitting."}
    summary_path = fitted_dir / "comparison_video_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{subject}: complete: {summary_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subjects", nargs="*",
                        default=SUBJECTS)
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--pose-root", type=Path,
                        help="Directory containing <subject>.npz pose caches")
    parser.add_argument("--pose-mode", choices=("auto", "primary", "translation_only"),
                        default="auto", help="Select cached placement convention")
    parser.add_argument("--reference-transforms", type=Path,
                        help="Global R/T NPZ from the reference recording")
    args = parser.parse_args()
    for subject in args.subjects:
        run_subject(subject, args.root, args.pose_root,
                    args.reference_transforms, args.pose_mode)


if __name__ == "__main__":
    main()
