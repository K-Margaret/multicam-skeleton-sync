"""Diagnostic: recenter K's 2D poses toward J, then refit K camera placement and R/t.

This changes pose-to-camera rays while keeping the original intrinsics fixed.
It tests sensitivity to framing; it is not a physical stereo recalibration.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from src.analysis.plot_multicam_quality import calculate_errors, transforms_for_mode
from src.fusion.fuse_multicam import fuse_three
from src.pipeline.multicam_config import OUTPUT_ROOT
from src.registration.multicam_fit import fit_global_camera_transforms, paired_body_mask


CAMERAS = ("camera1", "camera2", "camera3")


def load_npz(path: Path) -> dict:
    with np.load(path) as file:
        return {key: file[key] for key in file.files}


def median_hip_uv(pose: dict, camera: str) -> np.ndarray:
    uv = np.asarray(pose[f"{camera}_uv"], float)
    visibility = np.asarray(pose[f"{camera}_visibility"], float)
    valid = (np.isfinite(uv[:, [23, 24]]).all((1, 2))
             & (visibility[:, 23] >= .5) & (visibility[:, 24] >= .5))
    if valid.sum() < 30:
        raise ValueError(f"Too few visible hips for {camera}")
    return np.median(uv[valid][:, [23, 24]].mean(axis=1), axis=0)


def refit_placement(reference: dict, subject: dict, calibration: Path
                    ) -> tuple[dict, dict]:
    adjusted = {key: value.copy() for key, value in reference.items()}
    shifts = {}
    for camera in CAMERAS:
        old_hip = median_hip_uv(reference, camera)
        target_hip = median_hip_uv(subject, camera)
        shift = target_hip - old_hip
        shifts[camera] = {"K_median_hip_uv": old_hip.tolist(),
                          "J_median_hip_uv": target_hip.tolist(),
                          "K_to_J_shift_px": shift.tolist()}
        world = np.asarray(reference[f"{camera}_world_xyz"], float)
        old_camera = np.asarray(reference[f"{camera}_camera_xyz"], float)
        uv = np.asarray(reference[f"{camera}_uv"], float) + shift
        visibility = np.asarray(reference[f"{camera}_visibility"], float)
        adjusted[f"{camera}_uv"] = uv
        camera_xyz = np.full_like(old_camera, np.nan)
        placement_error = np.full(len(world), np.nan)
        matrix = np.load(calibration / f"{camera}_K.npy")
        distortion = np.load(calibration / f"{camera}_dist.npy")
        solved = 0
        for frame in range(len(world)):
            valid = (np.isfinite(world[frame]).all(1)
                     & np.isfinite(uv[frame]).all(1)
                     & (visibility[frame] >= .5))
            valid[:11] = False
            if valid.sum() < 6:
                continue
            points = world[frame, valid]
            observed = uv[frame, valid]
            old_valid = valid & np.isfinite(old_camera[frame]).all(1)
            initial = (np.median(old_camera[frame, old_valid] - world[frame, old_valid], axis=0)
                       if old_valid.any() else np.array([0., 0., 3.]))
            min_depth = max(.01, -float(points[:, 2].min()) + .01)
            initial[2] = max(initial[2], min_depth + .01)

            def residual(translation):
                pixels, _ = cv2.projectPoints(points + translation, np.zeros(3),
                                              np.zeros(3), matrix, distortion)
                return (pixels.reshape(-1, 2) - observed).ravel()

            fit = least_squares(residual, initial,
                                bounds=([-np.inf, -np.inf, min_depth], [np.inf] * 3),
                                loss="soft_l1", f_scale=15., max_nfev=80)
            camera_xyz[frame] = world[frame] + fit.x
            placement_error[frame] = np.mean(np.linalg.norm(
                residual(fit.x).reshape(-1, 2), axis=1))
            solved += 1
            if (frame + 1) % 200 == 0:
                print(f"{camera}: refitted {frame + 1}/{len(world)} frames", flush=True)
        adjusted[f"{camera}_camera_xyz"] = camera_xyz
        adjusted[f"{camera}_placement_error_px"] = placement_error
        shifts[camera]["refitted_frames"] = solved
        shifts[camera]["median_refit_reprojection_error_px"] = float(
            np.nanmedian(placement_error))
    for camera in CAMERAS[1:]:
        mask = np.ones(adjusted["frames"].shape[0:1] + (33,), bool)
        for member in ("camera1", camera):
            xyz = adjusted[f"{member}_camera_xyz"]
            mask &= (np.isfinite(xyz).all(2) & (xyz[:, :, 2] > 0)
                     & np.isfinite(adjusted[f"{member}_uv"]).all(2)
                     & (adjusted[f"{member}_visibility"] >= .5))
        mask[:, :11] = False
        adjusted[f"fit_mask_1{camera[-1]}"] = mask
    return adjusted, shifts


def pair_gaps(fused: dict) -> dict:
    result = {}
    for first, second in (("camera1", "camera2"), ("camera1", "camera3"),
                          ("camera2", "camera3")):
        valid = ((fused[f"{first}_weight"] > 0)
                 & (fused[f"{second}_weight"] > 0))
        gap = np.linalg.norm(fused[f"{first}_aligned_xyz"]
                             - fused[f"{second}_aligned_xyz"], axis=2)
        result[f"{first}_to_{second}"] = float(np.median(gap[valid]))
    return result


def refit_translation_with_fixed_rotation(adjusted: dict, baseline: dict) -> dict:
    """Test a pure translation change using the original K camera rotations."""
    result = {key: value.copy() for key, value in baseline.items()}
    source = adjusted["camera1_camera_xyz"]
    for camera in CAMERAS[1:]:
        rotation = baseline[f"{camera}_global_3d_R"][0]
        target = adjusted[f"{camera}_camera_xyz"]
        mask = adjusted[f"fit_mask_1{camera[-1]}"]
        delta = target - np.einsum("ij,fkj->fki", rotation, source)
        valid = mask & np.isfinite(delta).all(2)
        if valid.sum() < 30:
            raise ValueError(f"Not enough paired joints to refit {camera} translation")
        result[f"{camera}_global_3d_t"] = np.median(delta[valid], axis=0)[None, :]
    return result


def transform_statistics(pose: dict, transforms: dict) -> dict:
    result = {}
    source = pose["camera1_camera_xyz"]
    for camera in CAMERAS[1:]:
        mask = paired_body_mask(pose, camera)
        rotation = transforms[f"{camera}_global_3d_R"][0]
        translation = transforms[f"{camera}_global_3d_t"][0]
        predicted = np.einsum("ij,fkj->fki", rotation, source) + translation
        residual = np.linalg.norm(predicted[mask]
                                  - pose[f"{camera}_camera_xyz"][mask], axis=1)
        inliers = residual < .15
        result[camera] = {"paired_joints": int(mask.sum()),
                          "frames_with_pairs": int(mask.any(1).sum()),
                          "inliers": int(inliers.sum()),
                          "inlier_rms_m": float(np.sqrt(np.mean(residual[inliers] ** 2)))}
    return result


def run(root: Path = OUTPUT_ROOT) -> dict:
    out = root / "samples/J/pixel_registered_reference"
    out.mkdir(parents=True, exist_ok=True)
    reference_path = root / "placement_comparison/translation_only/poses/rt.npz"
    subject_path = root / "poses/J.npz"
    baseline_path = root / "placement_comparison/translation_only/transforms/rt.npz"
    reference, subject, baseline = map(load_npz,
                                       (reference_path, subject_path, baseline_path))
    pose_path = out / "K_pixel_registered_pose.npz"
    transform_path = out / "K_pixel_registered_global_3d_transforms.npz"
    fused_path = out / "J_fused_with_pixel_registered_K_rt.npz"
    if pose_path.exists() and transform_path.exists() and fused_path.exists():
        adjusted = load_npz(pose_path)
        transforms = load_npz(transform_path)
        new_fused = load_npz(fused_path)
        fitting = transform_statistics(adjusted, transforms)
        shifts = {camera: {"K_median_hip_uv": median_hip_uv(reference, camera).tolist(),
                           "J_median_hip_uv": median_hip_uv(subject, camera).tolist(),
                           "K_to_J_shift_px": (median_hip_uv(subject, camera)
                                               - median_hip_uv(reference, camera)).tolist(),
                           "refitted_frames": int(np.isfinite(adjusted[f"{camera}_placement_error_px"]).sum()),
                           "median_refit_reprojection_error_px": float(np.nanmedian(
                               adjusted[f"{camera}_placement_error_px"]))}
                  for camera in CAMERAS}
    else:
        adjusted, shifts = refit_placement(reference, subject, root / "calibration")
        np.savez_compressed(pose_path, **adjusted)
        transforms, fitting = fit_global_camera_transforms(adjusted)
        np.savez_compressed(transform_path, **transforms)
        new_fused = fuse_three(subject, transforms, "global_3d")
        np.savez_compressed(fused_path, **new_fused)
    baseline_fused = fuse_three(subject, baseline, "global_3d")
    fixed_r_transforms = refit_translation_with_fixed_rotation(adjusted, baseline)
    fixed_r_path = out / "K_pixel_registered_fixed_R_refit_T_transforms.npz"
    np.savez_compressed(fixed_r_path, **fixed_r_transforms)
    fixed_r_fused = fuse_three(subject, fixed_r_transforms, "global_3d")
    fixed_r_fused_path = out / "J_fused_with_pixel_registered_K_fixed_R_refit_T.npz"
    np.savez_compressed(fixed_r_fused_path, **fixed_r_fused)
    errors = {}
    for label, fused, transform in (("baseline_K", baseline_fused, baseline),
                                    ("pixel_registered_K", new_fused, transforms),
                                    ("pixel_registered_K_fixed_R_refit_T",
                                     fixed_r_fused, fixed_r_transforms)):
        camera_transforms = transforms_for_mode(
            "global_3d", "J", root, len(subject["frames"]),
            {"baseline_K": baseline_path,
             "pixel_registered_K": transform_path,
             "pixel_registered_K_fixed_R_refit_T": fixed_r_path}[label])
        projected = calculate_errors(subject, fused, camera_transforms,
                                     root / "calibration")
        errors[label] = {key: float(np.nanmedian(value["all_joint_px"]))
                         for key, value in projected.items()}
    summary = {"method": "per-camera K 2D hip-median shift to J, fixed K; refit K own T, then 3D RANSAC R/t",
               "limitation": "This deliberately changes 2D rays relative to the original intrinsics; improvements are diagnostic, not proof of camera recalibration.",
               "reference_pose": str(reference_path), "subject_pose": str(subject_path),
               "pixel_shifts": shifts, "fitting": fitting,
               "adjusted_pose": str(pose_path), "adjusted_transforms": str(transform_path),
               "J_fused": str(fused_path),
               "fixed_R_refit_T_transforms": str(fixed_r_path),
               "J_fixed_R_refit_T_fused": str(fixed_r_fused_path),
               "transform_change_from_original_K": {
                   camera: {"rotation_degrees": float(np.degrees(Rotation.from_matrix(
                       transforms[f"{camera}_global_3d_R"][0]
                       @ baseline[f"{camera}_global_3d_R"][0].T).magnitude())),
                            "original_translation_m": baseline[f"{camera}_global_3d_t"][0].tolist(),
                            "pixel_registered_translation_m": transforms[f"{camera}_global_3d_t"][0].tolist(),
                            "fixed_R_refit_T_m": fixed_r_transforms[f"{camera}_global_3d_t"][0].tolist()}
                   for camera in CAMERAS[1:]},
               "median_3d_joint_gap_m": {"baseline_K": pair_gaps(baseline_fused),
                                        "pixel_registered_K": pair_gaps(new_fused),
                                        "pixel_registered_K_fixed_R_refit_T": pair_gaps(fixed_r_fused)},
               "median_cross_camera_pixel_error_px": errors}
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    visual_summary_path = out / "visualization_summary.json"
    if visual_summary_path.exists():
        visual_summary = json.loads(visual_summary_path.read_text())
        visual_summary["registration"] = summary
        visual_summary_path.write_text(json.dumps(visual_summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    run(parser.parse_args().root)
