"""Normalize camera-space body scale before transferring a reference R/T fit."""

import warnings
import numpy as np


CAMERAS = ("camera1", "camera2", "camera3")
# Major body segments; small hand and foot joints make scale estimates noisy.
BODY_BONES = ((11, 12), (11, 13), (12, 14), (13, 15), (14, 16),
              (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
              (25, 27), (26, 28))


def median_body_bone_m(pose: dict, camera: str, visibility: float = .5) -> float:
    """Median framewise major-bone length, using only visible body joints."""
    xyz = np.asarray(pose[f"{camera}_camera_xyz"], dtype=float)
    vis = np.asarray(pose[f"{camera}_visibility"], dtype=float)
    lengths = np.stack([np.linalg.norm(xyz[:, first] - xyz[:, second], axis=1)
                        for first, second in BODY_BONES], axis=1)
    valid = np.stack([(vis[:, first] >= visibility)
                      & (vis[:, second] >= visibility)
                      for first, second in BODY_BONES], axis=1)
    lengths[~valid | ~np.isfinite(lengths) | (lengths <= 0)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        frame_sizes = np.nanmedian(lengths, axis=1)
    finite = frame_sizes[np.isfinite(frame_sizes)]
    if len(finite) < 10:
        raise ValueError(f"Too few visible body frames to measure {camera} scale")
    return float(np.median(finite))


def normalize_pose(pose: dict, target_bone_m: float | dict[str, float],
                   visibility: float = .5) -> tuple[dict, dict]:
    """Scale each camera's body around its per-frame centroid, keeping its location.

    One factor per camera is estimated over the full recording. Scaling about
    the visible-body centroid preserves camera-space position and depth; it
    changes the skeleton's size and thus is not a rigid camera transform.
    """
    normalized = dict(pose)
    details = {}
    for camera in CAMERAS:
        target = (target_bone_m[camera] if isinstance(target_bone_m, dict)
                  else target_bone_m)
        if not np.isfinite(target) or target <= 0:
            raise ValueError(f"Target body size for {camera} must be positive and finite")
        size = median_body_bone_m(pose, camera, visibility)
        factor = target / size
        xyz = np.asarray(pose[f"{camera}_camera_xyz"], dtype=float)
        vis = np.asarray(pose[f"{camera}_visibility"], dtype=float)
        valid = (np.isfinite(xyz).all(axis=2) & (xyz[:, :, 2] > 0)
                 & np.isfinite(vis) & (vis >= visibility))
        valid[:, :11] = False
        counts = valid.sum(axis=1)
        centers = np.divide(np.where(valid[:, :, None], xyz, 0).sum(axis=1),
                            counts[:, None], out=np.zeros((len(xyz), 3)),
                            where=counts[:, None] > 0)
        scaled = xyz.copy()
        usable = counts > 0
        if factor != 1.:
            scaled[usable] = centers[usable, None, :] + factor * (
                xyz[usable] - centers[usable, None, :])
        normalized[f"{camera}_camera_xyz"] = scaled
        details[camera] = {"original_median_bone_m": size,
                           "target_median_bone_m": float(target),
                           "scale_factor": float(factor),
                           "scaled_frames": int(usable.sum()) if factor != 1. else 0}
    return normalized, details
