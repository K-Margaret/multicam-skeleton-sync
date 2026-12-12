"""Rigid registration of corresponding 3D points in two camera frames."""

import numpy as np


def rotation_cosine(first: np.ndarray, second: np.ndarray) -> np.ndarray | np.float64:
    """Cosine of the geodesic SO(3) angle between two 3x3 rotations.

    Accepts individual matrices or matching leading batch dimensions.
    This is ``(trace(R1 @ R2.T) - 1) / 2``, clipped for roundoff.
    """
    first, second = np.asarray(first), np.asarray(second)
    if first.shape[-2:] != (3, 3) or second.shape[-2:] != (3, 3):
        raise ValueError("Rotations must end in (3, 3)")
    relative = first @ np.swapaxes(second, -1, -2)
    return np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.) / 2., -1., 1.)


def rotation_identity_distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Frobenius distance from ``first @ second.T`` to the 3x3 identity.

    This compares two rotations. ``R @ R.T`` instead only checks whether one
    matrix is orthogonal and is zero for every valid rotation.
    """
    first, second = np.asarray(first), np.asarray(second)
    relative = first @ np.swapaxes(second, -1, -2)
    return np.linalg.norm(relative - np.eye(3), axis=(-2, -1))


def rotation_angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    """Geodesic angular difference in degrees between individual rotations."""
    return float(np.degrees(np.arccos(rotation_cosine(first, second))))


def fit_rigid(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find R, t minimizing ||R @ source_i + t - target_i|| squared.

    Points are rows, so transformed points are ``source @ R.T + t``.
    Both sets must already use the same length unit and known correspondences.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("source and target must have the same (N, 3) shape")
    if len(source) < 3 or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("At least three finite correspondences are required")
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    a = source - source_center
    b = target - target_center
    if np.linalg.matrix_rank(a, tol=1e-7) < 2 or np.linalg.matrix_rank(b, tol=1e-7) < 2:
        raise ValueError("Corresponding points must not be collinear")
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.eye(3)
    correction[2, 2] = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ correction @ u.T
    translation = target_center - rotation @ source_center
    return rotation, translation


def fit_rigid_ransac(source: np.ndarray, target: np.ndarray, *,
                     threshold_m: float = 0.15, iterations: int = 2000,
                     seed: int = 0) -> dict:
    """Estimate a single camera-1-to-camera-2 pose from labeled 3D pairs.

    RANSAC rejects bad joint detections; it does not discover correspondences.
    The final pose is refit on its inliers with least squares.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("source and target must have the same (N, 3) shape")
    if len(source) < 6 or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("At least six finite correspondences are required")
    if threshold_m <= 0 or iterations < 1:
        raise ValueError("threshold_m and iterations must be positive")

    rng = np.random.default_rng(seed)
    best_mask = None
    best_score = (-1, -np.inf)
    for _ in range(iterations):
        sample = rng.choice(len(source), 3, replace=False)
        try:
            rotation, translation = fit_rigid(source[sample], target[sample])
        except ValueError:
            continue
        residual = np.linalg.norm(source @ rotation.T + translation - target, axis=1)
        inliers = residual <= threshold_m
        count = int(inliers.sum())
        if count < 3:
            continue
        score = (count, -float(np.mean(residual[inliers] ** 2)))
        if score > best_score:
            best_mask, best_score = inliers, score
    if best_mask is None or best_mask.sum() < 6:
        raise ValueError("No rigid camera transform has at least six 3D inliers")

    # Reclassify after least-squares refinement, then refit the final inlier set.
    for _ in range(3):
        rotation, translation = fit_rigid(source[best_mask], target[best_mask])
        residual = np.linalg.norm(source @ rotation.T + translation - target, axis=1)
        updated = residual <= threshold_m
        if updated.sum() < 6 or np.array_equal(updated, best_mask):
            break
        best_mask = updated
    rotation, translation = fit_rigid(source[best_mask], target[best_mask])
    residual = np.linalg.norm(source @ rotation.T + translation - target, axis=1)
    return {
        "rotation": rotation,
        "translation": translation,
        "inliers": best_mask,
        "residual_m": residual,
        "inlier_rms_m": float(np.sqrt(np.mean(residual[best_mask] ** 2))),
    }


def mean_rotation(rotations: np.ndarray) -> np.ndarray:
    """Average (N, 3, 3) frame rotations, then project only the mean to SO(3)."""
    rotations = np.asarray(rotations, dtype=np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3) or not len(rotations):
        raise ValueError("rotations must have shape (N, 3, 3), N >= 1")
    if not np.isfinite(rotations).all():
        raise ValueError("rotations must be finite")
    u, _, vt = np.linalg.svd(rotations.mean(axis=0))
    return u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt


def mean_inlier_frame_poses(rotations: np.ndarray, translations: np.ndarray, *,
                            max_iters: int = 10, angle_floor_deg: float = 5.,
                            translation_floor_m: float = .10) -> dict:
    """Reject outlier frame poses, then average the remaining framewise R,T.

    Each iteration averages the currently retained frame rotations and
    translations. A frame is dropped when its rotation angle or translation
    distance exceeds median + 3 robust standard deviations among retained
    frames. No 3D joint pairs are pooled or refitted in this function.
    """
    rotations = np.asarray(rotations, dtype=np.float64)
    translations = np.asarray(translations, dtype=np.float64)
    if (rotations.ndim != 3 or rotations.shape[1:] != (3, 3)
            or translations.shape != (len(rotations), 3)):
        raise ValueError("Expected (F, 3, 3) rotations and (F, 3) translations")
    if max_iters < 1 or angle_floor_deg <= 0 or translation_floor_m <= 0:
        raise ValueError("Iteration count and threshold floors must be positive")
    valid = np.isfinite(rotations).all((1, 2)) & np.isfinite(translations).all(1)
    if valid.sum() < 6:
        raise ValueError("At least six finite frame poses are needed")
    accepted = valid.copy()
    history = []

    def deviation(center_r: np.ndarray, center_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        angles = np.full(len(rotations), np.nan)
        distances = np.full(len(rotations), np.nan)
        angles[valid] = np.degrees(np.arccos(rotation_cosine(rotations[valid], center_r)))
        distances[valid] = np.linalg.norm(translations[valid] - center_t, axis=1)
        return angles, distances

    def mad_limit(values: np.ndarray, floor: float) -> float:
        current = values[accepted]
        median = np.median(current)
        mad = np.median(np.abs(current - median))
        return float(max(floor, median + 3. * 1.4826 * mad))

    for iteration in range(max_iters):
        center_r = mean_rotation(rotations[accepted])
        center_t = translations[accepted].mean(axis=0)
        angles, distances = deviation(center_r, center_t)
        angle_limit = mad_limit(angles, angle_floor_deg)
        distance_limit = mad_limit(distances, translation_floor_m)
        updated = accepted & (angles <= angle_limit) & (distances <= distance_limit)
        history.append({"iteration": iteration + 1, "frames_before": int(accepted.sum()),
                        "frames_after": int(updated.sum()), "angle_limit_deg": angle_limit,
                        "translation_limit_m": distance_limit})
        if updated.sum() < 6 or np.array_equal(updated, accepted):
            break
        accepted = updated

    center_r = mean_rotation(rotations[accepted])
    center_t = translations[accepted].mean(axis=0)
    angles, distances = deviation(center_r, center_t)
    return {"rotation": center_r, "translation": center_t,
            "accepted_frames": accepted, "angle_deg": angles,
            "translation_distance_m": distances, "history": history,
            "determinant": float(np.linalg.det(center_r)),
            "orthogonality_error": float(np.linalg.norm(center_r @ center_r.T - np.eye(3)))}


def normalize_skeleton_scale_per_frame(source_frames: np.ndarray,
                                       target_frames: np.ndarray,
                                       body_mask: np.ndarray) -> dict:
    """Match each source skeleton's centered RMS body size to its target frame.

    The size is sqrt(mean(||joint - body_centroid||^2)) over corresponding
    valid body joints. Scale all source joints about that frame's body centroid,
    preserving the source skeleton's camera-frame location. The returned scale
    converts camera-1 lengths to camera-2 lengths and can be undone after the
    inverse camera transform.
    """
    source = np.asarray(source_frames, dtype=np.float64)
    target = np.asarray(target_frames, dtype=np.float64)
    mask = np.asarray(body_mask, dtype=bool)
    if (source.shape != target.shape or source.ndim != 3 or source.shape[2] != 3
            or mask.shape != source.shape[:2]):
        raise ValueError("Skeleton arrays must have matching (frames, joints, 3) shapes and mask")
    normalized = source.copy()
    scales = np.full(len(source), np.nan)
    centers = np.full((len(source), 3), np.nan)
    source_sizes = np.full(len(source), np.nan)
    target_sizes = np.full(len(source), np.nan)
    for frame in range(len(source)):
        valid = mask[frame] & np.isfinite(source[frame]).all(axis=1) & np.isfinite(target[frame]).all(axis=1)
        if valid.sum() < 6:
            raise ValueError(f"Frame {frame} has fewer than six paired body joints")
        source_body = source[frame, valid]
        target_body = target[frame, valid]
        center = source_body.mean(axis=0)
        target_center = target_body.mean(axis=0)
        source_size = float(np.sqrt(np.mean(np.sum((source_body - center) ** 2, axis=1))))
        target_size = float(np.sqrt(np.mean(np.sum((target_body - target_center) ** 2, axis=1))))
        if source_size <= 1e-9 or target_size <= 1e-9:
            raise ValueError(f"Frame {frame} has a degenerate body skeleton")
        scale = target_size / source_size
        normalized[frame] = center + scale * (source[frame] - center)
        scales[frame] = scale
        centers[frame] = center
        source_sizes[frame] = source_size
        target_sizes[frame] = target_size
    return {
        "normalized": normalized,
        "scales": scales,
        "centers": centers,
        "source_sizes": source_sizes,
        "target_sizes": target_sizes,
    }


def gaussian_smooth_joints(points: np.ndarray, sigma_frames: float) -> np.ndarray:
    """Smooth each 3D joint through time with a Gaussian kernel.

    Missing coordinates are omitted from the weighted average. Reflecting
    boundary padding avoids shrinking the skeleton at the first and last frame.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 3 or points.shape[2] != 3 or len(points) == 0:
        raise ValueError("points must have shape (frames, joints, 3)")
    if not np.isfinite(sigma_frames) or sigma_frames < 0:
        raise ValueError("sigma_frames must be finite and nonnegative")
    if sigma_frames == 0:
        return points.copy()
    radius = max(1, int(np.ceil(3 * sigma_frames)))
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets / sigma_frames) ** 2)
    weights /= weights.sum()
    mode = "reflect" if len(points) > 1 else "edge"
    finite = np.isfinite(points)
    values = np.pad(np.where(finite, points, 0.0),
                    ((radius, radius), (0, 0), (0, 0)), mode=mode)
    available = np.pad(finite.astype(np.float64),
                       ((radius, radius), (0, 0), (0, 0)), mode=mode)
    numerator = np.zeros_like(points)
    denominator = np.zeros_like(points)
    for position, weight in enumerate(weights):
        numerator += weight * values[position:position + len(points)]
        denominator += weight * available[position:position + len(points)]
    return np.divide(numerator, denominator,
                     out=np.full_like(points, np.nan), where=denominator > 0)


def estimate_joint_offsets(source_frames: np.ndarray, target_frames: np.ndarray,
                           valid_mask: np.ndarray, rotation: np.ndarray,
                           translation: np.ndarray, max_shift_m: float) -> np.ndarray:
    """Estimate one bounded camera-1-frame correction per joint.

    The correction is the coordinate-wise median 3D residual after an initial
    rigid fit. Only the supplied training frames should enter this function;
    the same learned offsets can then be evaluated on held-out frames.
    """
    source = np.asarray(source_frames, dtype=np.float64)
    target = np.asarray(target_frames, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    if (source.shape != target.shape or source.ndim != 3 or source.shape[2] != 3
            or mask.shape != source.shape[:2] or rotation.shape != (3, 3)
            or translation.shape != (3,) or not np.isfinite(max_shift_m)
            or max_shift_m < 0):
        raise ValueError("Invalid joint arrays, transform, mask, or shift limit")
    offsets = np.zeros((source.shape[1], 3), dtype=np.float64)
    if max_shift_m == 0:
        return offsets
    residual = (target - translation) @ rotation - source
    for joint in range(source.shape[1]):
        good = mask[:, joint] & np.isfinite(residual[:, joint]).all(axis=1)
        if good.sum() < 6:
            continue
        offset = np.median(residual[good, joint], axis=0)
        length = np.linalg.norm(offset)
        if length > max_shift_m:
            offset *= max_shift_m / length
        offsets[joint] = offset
    return offsets


def fit_rigid_icp(source_frames: np.ndarray, target_frames: np.ndarray,
                  source_mask: np.ndarray, target_mask: np.ndarray, *,
                  initial_rotation: np.ndarray, initial_translation: np.ndarray,
                  max_distance_m: float = 0.2, trim_fraction: float = 0.9,
                  max_iterations: int = 50, tolerance: float = 1e-7,
                  joint_groups: dict[str, list[int]] | None = None) -> dict:
    """Refine one rigid transform using frame-local nearest-neighbor ICP.

    Joint indices are not used to choose ICP correspondences. A source joint
    can match any target joint in the same synchronized frame, or only joints
    in the same named group when ``joint_groups`` is supplied. Only mutual
    nearest neighbors within ``max_distance_m`` enter the trimmed rigid fit.
    The caller supplies an initial transform because ICP is a local optimizer.
    """
    source = np.asarray(source_frames, dtype=np.float64)
    target = np.asarray(target_frames, dtype=np.float64)
    source_mask = np.asarray(source_mask, dtype=bool).copy()
    target_mask = np.asarray(target_mask, dtype=bool).copy()
    rotation = np.asarray(initial_rotation, dtype=np.float64).copy()
    translation = np.asarray(initial_translation, dtype=np.float64).copy()
    if (source.shape != target.shape or source.ndim != 3 or source.shape[2] != 3
            or source_mask.shape != source.shape[:2]
            or target_mask.shape != target.shape[:2]):
        raise ValueError("Point clouds must have matching (frames, joints, 3) shapes and masks")
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError("Initial rotation and translation must have shapes (3, 3) and (3,)")
    if (not np.isfinite(rotation).all() or not np.isfinite(translation).all()
            or max_distance_m <= 0 or not 0 < trim_fraction <= 1
            or max_iterations < 1 or tolerance < 0):
        raise ValueError("ICP parameters and initial transform must be finite and valid")

    group_masks = []
    if joint_groups is None:
        group_masks.append(np.ones(source.shape[1], dtype=bool))
    else:
        if not joint_groups:
            raise ValueError("joint_groups must contain at least one group")
        assigned = np.zeros(source.shape[1], dtype=bool)
        for name, indices in joint_groups.items():
            if not indices or len(set(indices)) != len(indices):
                raise ValueError(f"Group {name} is empty or repeats a joint")
            group_mask = np.zeros(source.shape[1], dtype=bool)
            for joint in indices:
                if not 0 <= joint < source.shape[1] or assigned[joint]:
                    raise ValueError(f"Group {name} has an invalid or shared joint")
                group_mask[joint] = True
            assigned |= group_mask
            group_masks.append(group_mask)

    source_mask &= np.isfinite(source).all(axis=2)
    target_mask &= np.isfinite(target).all(axis=2)
    history = []
    for iteration in range(max_iterations):
        matched_source, matched_target, distances = [], [], []
        for frame in range(len(source)):
            for group_mask in group_masks:
                source_points = source[frame, source_mask[frame] & group_mask]
                target_points = target[frame, target_mask[frame] & group_mask]
                if len(source_points) == 0 or len(target_points) == 0:
                    continue
                transformed = source_points @ rotation.T + translation
                squared = ((transformed[:, None, :] - target_points[None, :, :]) ** 2).sum(axis=2)
                nearest_target = squared.argmin(axis=1)
                nearest_source = squared.argmin(axis=0)
                source_index = np.arange(len(source_points))
                distance = np.sqrt(squared[source_index, nearest_target])
                keep = (nearest_source[nearest_target] == source_index) & (distance <= max_distance_m)
                if np.any(keep):
                    matched_source.append(source_points[keep])
                    matched_target.append(target_points[nearest_target[keep]])
                    distances.append(distance[keep])
        if not distances:
            raise ValueError("ICP found no frame-local 3D correspondences")
        source_pairs = np.concatenate(matched_source)
        target_pairs = np.concatenate(matched_target)
        pair_distances = np.concatenate(distances)
        keep_count = max(3, int(np.floor(len(pair_distances) * trim_fraction)))
        if keep_count < 6:
            raise ValueError("ICP found fewer than six 3D correspondences")
        selected = np.argpartition(pair_distances, keep_count - 1)[:keep_count]
        updated_rotation, updated_translation = fit_rigid(source_pairs[selected],
                                                           target_pairs[selected])
        residual = np.linalg.norm(source_pairs[selected] @ updated_rotation.T
                                  + updated_translation - target_pairs[selected], axis=1)
        rotation_step = float(np.linalg.norm(updated_rotation - rotation))
        translation_step = float(np.linalg.norm(updated_translation - translation))
        history.append({
            "iteration": iteration + 1,
            "candidate_pairs": int(len(pair_distances)),
            "used_pairs": int(keep_count),
            "rms_m": float(np.sqrt(np.mean(residual ** 2))),
            "rotation_step_frobenius": rotation_step,
            "translation_step_m": translation_step,
        })
        rotation, translation = updated_rotation, updated_translation
        if max(rotation_step, translation_step) <= tolerance:
            break
    return {"rotation": rotation, "translation": translation, "history": history}
