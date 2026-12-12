"""Global rigid camera fitting from synchronized labeled 3D joints."""

import numpy as np

from src.registration.rigid_registration import fit_rigid_ransac


CAMERAS = ("camera1", "camera2", "camera3")


def paired_body_mask(pose: dict, target: str, visibility: float = .5) -> np.ndarray:
    mask = np.ones(pose["camera1_camera_xyz"].shape[:2], dtype=bool)
    for camera in ("camera1", target):
        xyz = pose[f"{camera}_camera_xyz"]
        mask &= (np.isfinite(xyz).all(2) & (xyz[:, :, 2] > 0)
                 & np.isfinite(pose[f"{camera}_uv"]).all(2)
                 & (pose[f"{camera}_visibility"] >= visibility))
    mask[:, :11] = False
    return mask


def fit_global_camera_transforms(
        pose: dict, *, threshold_m: float = .15,
        iterations: int = 600) -> tuple[dict, dict]:
    """Fit camera 1→2/3 using all valid labeled body pairs and RANSAC."""
    arrays = {"frames": pose["frames"], "fps": pose["fps"]}
    statistics = {}
    source = pose["camera1_camera_xyz"]
    for camera in CAMERAS[1:]:
        mask = paired_body_mask(pose, camera)
        fit = fit_rigid_ransac(source[mask],
                              pose[f"{camera}_camera_xyz"][mask],
                              threshold_m=threshold_m, iterations=iterations)
        arrays[f"{camera}_global_3d_R"] = fit["rotation"][None]
        arrays[f"{camera}_global_3d_t"] = fit["translation"][None]
        statistics[camera] = {
            "paired_joints": int(mask.sum()),
            "frames_with_pairs": int(mask.any(1).sum()),
            "inliers": int(fit["inliers"].sum()),
            "inlier_rms_m": float(fit["inlier_rms_m"])}
    return arrays, statistics
