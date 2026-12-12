"""PIV Part I: descriptor matching and frame-to-reference homographies.

Original project: https://github.com/chanyu867/IST-CV-final-proj
Authors: Karla Arzate, Margaret Kozhuzhko, Jakob Furth, Yu Irie.
The matching, DLT, SVD and RANSAC modules are consolidated here.
No OpenCV is imported.
"""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations
from math import ceil, log
from random import Random
from typing import Callable
import re

import numpy as np
from scipy.io import loadmat, savemat
from scipy.spatial import cKDTree


RATIO = 0.75
THRESHOLD_PIXELS = 3.0
MAX_ITERATIONS = 1000
CONFIDENCE = 0.995
MIN_ITERATIONS = 30
SEED = 2026
MIN_INLIERS = 8


# =============================================================================
# 1. Descriptor matching
# =============================================================================

@dataclass(frozen=True)
class Match:
    first: int
    second: int
    distance: float


def match_descriptors(
    first: np.ndarray, second: np.ndarray, ratio: float = RATIO,
    method: str = "all-pairs",
) -> list[Match]:
    """Match descriptors using a distance matrix or a SciPy KD-tree."""
    if first.ndim != 2 or second.ndim != 2 or first.shape[1] != 128 or second.shape[1] != 128:
        raise ValueError("Descriptor arrays must have shape (N, 128)")
    if method not in ("all-pairs", "kdtree"):
        raise ValueError("method must be 'all-pairs' or 'kdtree'")
    if len(first) == 0 or len(second) < 2:
        return []
    if method == "kdtree":
        # Optional indexed-search mode.
        return match_descriptors_kdtree(first, second, ratio)
    # D_ij = sqrt(sum_k (first[i,k] - second[j,k])^2).
    # Squared distances suffice for ranking and avoid computing every sqrt.
    # Expand ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b to avoid a large 3D array.
    squared_distances = (
        np.sum(first ** 2, axis=1)[:, None]  # Shape (N1, 1), one norm per first-image descriptor.
        + np.sum(second ** 2, axis=1)[None, :]
        - 2 * first @ second.T
    )
    squared_distances = np.maximum(squared_distances, 0.0)
    nearest_two = np.argsort(squared_distances, axis=1)[:, :2]
    reverse_nearest = np.argmin(squared_distances, axis=0)
    matches = []
    for first_index, (best, runner_up) in enumerate(nearest_two):
        best_distance = squared_distances[first_index, best]
        second_distance = squared_distances[first_index, runner_up]
        # Lowe ratio test rejects ambiguous descriptor matches. Requiring the
        # reverse best match also makes the pairs one-to-one.
        if (best_distance < ratio ** 2 * second_distance
                and reverse_nearest[best] == first_index):
            matches.append(Match(first_index, int(best), float(np.sqrt(best_distance))))
    return sorted(matches, key=lambda match: match.distance)


# =============================================================================
# 2. Optional KD-tree matching
# =============================================================================
# The tree indexes 128-dimensional descriptors, not image pixel coordinates.
# This mode avoids allocating the N1 x N2 all-pairs distance matrix.

def match_descriptors_kdtree(
    first: np.ndarray, second: np.ndarray, ratio: float
) -> list[Match]:
    """Apply the same ratio and mutual-nearest tests as the matrix matcher."""
    # For each descriptor in image 1, find its two nearest descriptors in
    # image 2. Exact Euclidean search: eps=0, p=2. Shapes are (N1, 2).
    second_tree = cKDTree(second)
    distances, indices = second_tree.query(first, k=2, eps=0.0, p=2)
    # Search in the other direction to require a one-to-one correspondence.
    # reverse_nearest[j] is the image-1 index nearest to image-2 index j.
    first_tree = cKDTree(first)
    _, reverse_nearest = first_tree.query(second, k=1, eps=0.0, p=2)
    matches = []
    for first_index, (best, runner_up) in enumerate(indices):
        best_distance, runner_up_distance = distances[first_index]
        # The runner-up must be clearly farther away, and the best candidate
        # must also choose this image-1 descriptor when searched in reverse.
        if (best_distance < ratio * runner_up_distance
                and reverse_nearest[best] == first_index):
            matches.append(Match(first_index, int(best), float(best_distance)))
    return sorted(matches, key=lambda match: match.distance)


# =============================================================================
# 3. DLT
# =============================================================================

def build_dlt_matrix(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Write two homogeneous equations per (x, y) -> (u, v) pair."""
    if (source.ndim != 2 or source.shape[1] != 2 or source.shape[0] < 4
            or target.shape != source.shape):
        raise ValueError("source and target must be matching (N, 2) arrays, N >= 4")
    rows = []
    for (x, y), (u, v) in zip(source, target):
        # u = (h11*x + h12*y + h13)/(h31*x + h32*y + h33)
        # v = (h21*x + h22*y + h23)/(h31*x + h32*y + h33)
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u*x, u*y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v*x, v*y, v])
    return np.asarray(rows, dtype=np.float64)


def project_points(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply H to points and divide by each homogeneous scale coordinate."""
    homogeneous = np.column_stack([points, np.ones(len(points))])
    mapped = (homography @ homogeneous.T).T
    return mapped[:, :2] / mapped[:, 2, None]


# =============================================================================
# 4. SVD
# =============================================================================

def solve_homography(a: np.ndarray) -> np.ndarray:
    """Return H from A h = 0 for four or more point pairs.

    Each pair contributes two rows to A, so A has shape (2N, 9), N >= 4.
    The last row of V^T is the right singular vector with the smallest
    singular value (zero for four exact, independent correspondences).
    """
    if a.ndim != 2 or a.shape[1] != 9 or a.shape[0] < 8 or a.shape[0] % 2:
        raise ValueError("A must have shape (2N, 9) with N >= 4")
    # A = U Sigma V^T. Minimize ||A h|| subject to ||h|| = 1.
    # Full V^T is essential for the
    # minimal 8 x 9 system. For >=9 rows, reduced SVD has the same 9 right
    # singular vectors and avoids allocating a large square U matrix.
    _, _, vt = np.linalg.svd(a, full_matrices=a.shape[0] < 9)
    h = vt[-1]
    return h.reshape(3, 3)  # Homogeneous scale remains arbitrary.


def normalize_h(H: np.ndarray) -> np.ndarray:
    """Delivery safeguard: reject invalid models and normalize their scale."""
    if not np.all(np.isfinite(H)) or np.linalg.matrix_rank(H) < 3:
        raise ValueError("Singular or nonfinite homography")
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H / np.linalg.norm(H)


# =============================================================================
# 5. RANSAC
# =============================================================================
# Repeatedly sample four pairs, fit a model with the project's
# DLT/SVD functions, count pairs whose reprojection error is small, and refit
# using the best consensus set. No library RANSAC routine is used.

@dataclass(frozen=True)
class RansacResult:
    homography: np.ndarray
    inlier_mask: np.ndarray
    reprojection_errors: np.ndarray
    iterations: int
    target_iterations: int


def four_points_are_usable(points: np.ndarray, minimum_area: float = 1.0) -> bool:
    """Reject a sample if any three of its four points are nearly collinear."""
    for first, second, third in combinations(range(4), 3):
        a, b, c = points[[first, second, third]]
        twice_triangle_area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(twice_triangle_area) < minimum_area:
            return False
    return True


def reprojection_errors(
    homography: np.ndarray, source: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """Compute ||project(H, source_i) - target_i|| in destination pixels."""
    homogeneous_source = np.column_stack((source, np.ones(len(source))))
    mapped = (homography @ homogeneous_source.T).T
    denominator = mapped[:, 2]
    valid = np.isfinite(denominator) & (np.abs(denominator) > 1e-12)
    errors = np.full(len(source), np.inf, dtype=np.float64)
    predicted = mapped[valid, :2] / denominator[valid, None]
    errors[valid] = np.linalg.norm(predicted - target[valid], axis=1)
    return errors


def ransac_homography(
    source: np.ndarray,
    target: np.ndarray,
    threshold_pixels: float = THRESHOLD_PIXELS,
    maximum_iterations: int = MAX_ITERATIONS,
    seed: int = SEED,
    confidence: float = CONFIDENCE,
    minimum_iterations: int = MIN_ITERATIONS,
    progress: Callable[[int, int, int], None] | None = None,
) -> RansacResult:
    """Fit a homography despite incorrect point pairs.

    A match is an inlier when its forward reprojection error is <= threshold.
    The sample with most inliers wins; lower total inlier error breaks ties.
    """
    if (source.ndim != 2 or source.shape[1] != 2 or len(source) < 4
            or target.shape != source.shape):
        raise ValueError("source and target must be matching (N, 2) arrays, N >= 4")
    if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
        raise ValueError("Point coordinates must be finite")
    if threshold_pixels <= 0 or maximum_iterations <= 0:
        raise ValueError("threshold_pixels and maximum_iterations must be positive")
    if not 0 < confidence < 1 or minimum_iterations <= 0:
        raise ValueError("confidence must be in (0,1), and minimum_iterations positive")
    random_generator = Random(seed)
    best_mask = None
    best_count = 0
    best_total_error = np.inf
    best_homography = None
    target_iterations = maximum_iterations
    attempts = 0
    if progress is not None:
        progress(0, target_iterations, best_count)
    # 1. Draw the minimal four correspondence indices without replacement.
    while attempts < target_iterations:
        attempts += 1
        indices = random_generator.sample(range(len(source)), 4)
        sample_source = source[indices]
        sample_target = target[indices]
        # 2. Four collinear points do not determine a unique plane transform.
        if not (four_points_are_usable(sample_source)
                and four_points_are_usable(sample_target)):
            if progress is not None:
                progress(attempts, target_iterations, best_count)
            continue
        # 3. Fit H from those four pairs with the existing A h = 0 SVD solver.
        try:
            # Delivery safeguard retained from the tested code.
            candidate = normalize_h(solve_homography(build_dlt_matrix(sample_source, sample_target)))
        except (ValueError, np.linalg.LinAlgError):
            if progress is not None:
                progress(attempts, target_iterations, best_count)
            continue
        # 4. Reproject EVERY source point and measure its destination error.
        errors = reprojection_errors(candidate, source, target)
        inliers = errors <= threshold_pixels
        count = int(np.count_nonzero(inliers))
        total_error = float(np.sum(errors[inliers]))
        # 5. Keep the largest consensus set. Prefer more accurate ties.
        if count > best_count or (count == best_count and total_error < best_total_error):
            best_mask = inliers
            best_count = count
            best_total_error = total_error
            best_homography = candidate
            # P(no all-inlier sample after N tries) = (1 - w^4)^N.
            # Solve this for N using the best observed inlier fraction w.
            inlier_fraction = best_count / len(source)
            success_probability = inlier_fraction ** 4
            if success_probability >= 1:
                required = 1
            elif success_probability > 0:
                required = ceil(log(1 - confidence) / log(1 - success_probability))
            else:
                required = maximum_iterations
            target_iterations = min(
                target_iterations,
                max(minimum_iterations, min(maximum_iterations, required)),
            )
        if progress is not None:
            progress(attempts, target_iterations, best_count)

    if best_mask is None or best_count < 4:
        raise RuntimeError("RANSAC could not find four consistent point pairs")
    # 6. Fit again using ALL inliers, rather than only the sampled four.
    # Reclassify and refit once more if the consensus set grows or changes.
    mask = best_mask
    homography = best_homography
    for _ in range(2):
        # Delivery safeguard: retain the previous valid model if refitting
        # fails or yields fewer than four inliers.
        try:
            candidate = normalize_h(solve_homography(build_dlt_matrix(source[mask], target[mask])))
        except (ValueError, np.linalg.LinAlgError):
            break
        errors = reprojection_errors(candidate, source, target)
        updated_mask = errors <= threshold_pixels
        if np.count_nonzero(updated_mask) < 4:
            break
        homography = candidate
        if np.array_equal(updated_mask, mask):
            mask = updated_mask
            break
        mask = updated_mask
    # Homographies have arbitrary scale; use H[2,2] = 1 for readable output.
    # normalize_h already performs this normalization above.
    errors = reprojection_errors(homography, source, target)
    mask = errors <= threshold_pixels
    return RansacResult(homography, mask, errors, attempts, target_iterations)


# =============================================================================
# 6. Delivery adapter (.mat files and sequence registration)
# =============================================================================

def load_features(path):
    """Read official kp: 2 coordinate rows followed by 128 descriptor rows."""
    kp=np.asarray(loadmat(str(path))['kp'],dtype=np.float64)
    if kp.ndim!=2 or kp.shape[0]!=130 or not np.all(np.isfinite(kp)):
        raise ValueError(f'{path}: expected finite 130 x N kp matrix')
    return kp[:2,:].T,kp[2:,:].T


def estimate_pair(source,target):
    """Match source descriptors to target descriptors and robustly fit source -> target."""
    # This is the pairwise estimation logic from panorama_real.py, adapted
    # to use features already extracted and saved by main1.py.
    source_xy,source_desc=source
    target_xy,target_desc=target
    matches=match_descriptors(source_desc,target_desc)
    if len(matches)<MIN_INLIERS:
        raise RuntimeError(f'Only {len(matches)} matches')
    x=np.array([source_xy[m.first] for m in matches])
    y=np.array([target_xy[m.second] for m in matches])
    result=ransac_homography(x,y)
    if result.inlier_mask.sum()<MIN_INLIERS:
        raise RuntimeError(f'Only {result.inlier_mask.sum()} inliers')
    return result,matches,x,y


def part1(path1,path2,path3,path4):
    """Estimate one H per frame, mapping frame pixels into template pixels."""
    ref_dir,images_dir,feature_dir,output_dir=map(Path,(path1,path2,path3,path4))
    if not (ref_dir/'templateimg.jpg').is_file():
        raise FileNotFoundError(ref_dir/'templateimg.jpg')
    ref=load_features(feature_dir/'templateimg.mat')
    frames=[]
    for p in images_dir.glob('*.jpg'):
        match=re.fullmatch(r'.+_(\d{4})\.jpg',p.name)
        if match:
            frames.append((match.group(1),p))
    frames.sort()
    if not frames or len({number for number,_ in frames})!=len(frames):
        raise ValueError('Need sequence with unique four-digit frame numbers')
    output_dir.mkdir(parents=True,exist_ok=True)
    # The supplied template is the official reference, and direct registration avoids unnecessary chains.
    # First try direct registration to the supplied template, regardless of its position in the sequence. 
    # Exact feature copies are identity.
    data = {}
    registered = {}
    failures = {}
    def save(i, H, result=None, matches=None, mode='identity'):
        number, _ = frames[i]
        registered[i] = H
        savemat(str(output_dir/f'homography_{number}.mat'), {'H': H})
        if result is None:
            print(f'{number}: {mode}; H = I', flush=True)
        else:
            n = int(result.inlier_mask.sum())
            median = np.median(result.reprojection_errors[result.inlier_mask])
            print(f'{number}: {mode}; matches={len(matches)}, inliers={n}, local median={median:.3f}px, iterations={result.iterations}', flush=True)
        failures.pop(i, None)

    for i, (number, p) in enumerate(frames):
        out = output_dir/f'homography_{number}.mat'
        if out.exists():
            out.unlink()
        try:
            features = load_features(feature_dir/(p.stem+'.mat'))
            data[i] = features
            if len(features[0]) > 0 and all(np.array_equal(a,b) for a,b in zip(features,ref)):
                save(i, np.eye(3))
                continue
            result, matches, _, _ = estimate_pair(features, ref)
            save(i, result.homography, result, matches, 'direct')
        except (RuntimeError, ValueError, KeyError, OSError, np.linalg.LinAlgError) as error:
            failures[i] = str(error)

    # Grow outward from successful direct registrations, using immediate
    # sequence neighbors on either side. Each pass adds at most one hop to
    # a chain; a failed pair is not retried with the same neighbor.
    attempted = set()
    while True:
        available = set(registered)
        progress = False
        for i in sorted(failures):
            if i not in data:
                continue
            for j in (i-1, i+1):
                if j not in available or (i,j) in attempted:
                    continue
                attempted.add((i,j))
                try:
                    result, matches, _, _ = estimate_pair(data[i], data[j])
                    # H_i_to_ref = H_j_to_ref @ H_i_to_j (column vectors).
                    H = normalize_h(registered[j] @ result.homography)
                    save(i, H, result, matches, f'via {frames[j][0]}')
                    progress = True
                    break
                except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
                    failures[i] = f'via {frames[j][0]}: {error}'
        if not progress:
            break
    if failures:
        for i, error in failures.items():
            print(f'FAILED {frames[i][0]}: {error}', flush=True)
        raise RuntimeError(f'No valid homography for frames: {[(frames[i][0], e) for i,e in failures.items()]}')
