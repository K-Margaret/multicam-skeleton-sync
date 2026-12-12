"""Shared visibility-weighted fusion for aligned camera skeletons."""

import numpy as np


def visibility_weighted_average(positions: np.ndarray,
                                weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fuse (cameras, frames, joints, xyz) with matching visibility weights.

    Non-finite positions contribute zero weight. Joints unseen by every camera
    remain NaN. The second return value counts contributing cameras.
    """
    xyz = np.asarray(positions, dtype=float)
    weight = np.asarray(weights, dtype=float)
    if xyz.ndim != 4 or xyz.shape[-1] != 3 or weight.shape != xyz.shape[:-1]:
        raise ValueError("Expected camera/frame/joint XYZ and matching weights")
    if np.any(np.isfinite(weight) & (weight < 0)):
        raise ValueError("Visibility weights cannot be negative")
    valid = np.isfinite(xyz).all(-1) & np.isfinite(weight) & (weight > 0)
    effective = np.where(valid, weight, 0.)
    numerator = (np.where(valid[..., None], xyz, 0.)
                 * effective[..., None]).sum(0)
    total = effective.sum(0)
    fused = np.divide(numerator, total[..., None],
                      out=np.full_like(numerator, np.nan),
                      where=total[..., None] > 0)
    return fused, valid.sum(0).astype(np.uint8)
