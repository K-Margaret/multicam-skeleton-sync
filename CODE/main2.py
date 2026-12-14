"""PIV 2026 | Part II: Depth, 3D registration and point cloud fusion.

Usage: python main2.py path_to_refdir path_images_dir path_output_dir

Depth is assumed to be metric Z-depth; --depth-scale converts other units to metres.

OpenCV (cv2) is used exclusively for image loading, color space conversion,
and diagnostic visualizations. All core algorithms, including SIFT feature
extraction, RANSAC, Procrustes, ICP, and point cloud fusion, are implemented
explicitly using NumPy and SciPy, without relying on built-in registration
or 3D transformation functions.
"""
from dataclasses import dataclass, field, replace
from pathlib import Path
import argparse
import json
import math
import re
from functools import lru_cache

import cv2
import numpy as np
from scipy.io import loadmat, savemat
from scipy.spatial import cKDTree


# =============================================================================
# 1. RGB-D input and reference frame
# =============================================================================

@dataclass
class RGBDFrame:
    name: str
    rgb: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    features_cache: dict = field(default_factory=dict)


def load_rgbd(folder, stem, rgb_name=None, depth_name=None):
    """Load a registered RGB-depth pair and validate its dimensions."""
    folder = Path(folder)
    rgb_file = folder / (rgb_name or f"{stem}.jpg")
    depth_file = folder / (depth_name or f"{stem}.mat")
    if not rgb_file.is_file() or not depth_file.is_file():
        raise FileNotFoundError(f"Missing RGB-D pair: {rgb_file} and {depth_file}")
    # OpenCV decodes JPEG in BGR order; convert to RGB for descriptors and colors.
    bgr = cv2.imread(str(rgb_file), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot decode RGB image: {rgb_file}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    data = loadmat(depth_file)
    if "depth" not in data or "K" not in data:
        raise ValueError(f"{depth_file} requires MATLAB variables 'depth' and 'K'")
    depth, K = np.asarray(data["depth"], float), np.asarray(data["K"], float)
    if depth.shape != rgb.shape[:2] or K.shape != (3, 3):
        raise ValueError(f"Invalid shapes in {stem}: RGB={rgb.shape}, depth={depth.shape}, K={K.shape}")
    if not np.isfinite(K).all() or abs(np.linalg.det(K)) < 1e-12:
        raise ValueError(f"Invalid camera intrinsics in {depth_file}")
    return RGBDFrame(stem, rgb, depth, K)


def find_frames(folder):
    """Find every numbered RGB image and its corresponding depth file."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Sequence folder not found: {folder}")
    sequence = []
    for jpg in folder.iterdir():
        matched = re.fullmatch(r".+_(\d{4})", jpg.stem)
        if jpg.suffix != ".jpg" or matched is None:
            continue
        if not (folder / f"{jpg.stem}.mat").is_file():
            raise FileNotFoundError(f"Missing depth file for {jpg.name}")
        sequence.append((int(matched.group(1)), matched.group(1), jpg.stem))
    sequence.sort()
    if not sequence:
        raise FileNotFoundError("No numbered RGB-D frames found")
    if len({item[0] for item in sequence}) != len(sequence):
        raise ValueError("Repeated frame numbers would overwrite output transformations")
    return [(number, stem) for _, number, stem in sequence]


def load_reference(reference_dir):
    """Read the RGB-D template that defines the reference coordinate system."""
    return load_rgbd(reference_dir, "template", "templatergb.jpg", "templatedepth.mat")


def identical_rgbd(a, b):
    """Check whether two RGB-D observations are identical."""
    return (a.rgb.shape == b.rgb.shape and np.array_equal(a.rgb, b.rgb)
            and np.array_equal(a.depth, b.depth, equal_nan=True)
            and np.array_equal(a.K, b.K))


# =============================================================================
# 2. Back-projection to 3D
# =============================================================================

def backproject(frame, depth_scale=1.0, min_depth=0.01, max_depth=float("inf"), stride=1):
    """Return XYZ (N,3) and RGB (N,3) from the valid depth pixels."""
    if stride < 1 or depth_scale <= 0 or min_depth < 0 or max_depth <= min_depth:
        raise ValueError("Invalid back-projection parameters")
    z = frame.depth[::stride, ::stride] * depth_scale
    colors = frame.rgb[::stride, ::stride]
    rows, columns = np.indices(z.shape)
    u, v = columns * stride, rows * stride
    valid = np.isfinite(z) & (z > min_depth) & (z < max_depth)
    if not valid.any():
        raise ValueError(f"No valid depth pixels in {frame.name}")
    uv1 = np.column_stack([u[valid], v[valid], np.ones(valid.sum())])
    rays = (np.linalg.inv(frame.K) @ uv1.T).T
    rays /= rays[:, 2:3]
    xyz = rays * z[valid, None]
    return xyz.astype(np.float32), colors[valid].astype(np.uint8)


def keypoints_to_3d(uv, frame, depth_scale=1.0, min_depth=0.01, max_depth=float("inf")):
    """Convert matched 2D feature locations into 3D points using the depth map.

    Return (N,3) XYZ plus a Boolean mask indicating valid source pixels.
    Look up depth at the nearest image pixel but keep the original subpixel UV.
    """
    uv = np.asarray(uv, float).reshape(-1, 2)
    height, width = frame.depth.shape
    u, v = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
    inside = (0 <= u) & (u < width) & (0 <= v) & (v < height)
    z = frame.depth[np.clip(v, 0, height-1), np.clip(u, 0, width-1)] * depth_scale
    valid = inside & np.isfinite(z) & (z > min_depth) & (z < max_depth)
    xyz = np.full((len(uv), 3), np.nan)
    if valid.any():
        uv1 = np.column_stack([uv[valid], np.ones(valid.sum())])
        rays = (np.linalg.inv(frame.K) @ uv1.T).T
        rays /= rays[:, 2:3]
        xyz[valid] = rays * z[valid, None]
    return xyz, valid


def pixel_spacing(frame, depth_scale, min_depth, max_depth):
    """Estimate the median metric footprint of a pixel at the observed depth.
    For a pinhole camera the footprint near depth z is approximately z/f.
    """
    z = frame.depth * depth_scale
    valid = np.isfinite(z) & (z > min_depth) & (z < max_depth)
    if not valid.any():
        raise ValueError(f"No valid depths in {frame.name}")
    fx, fy = abs(frame.K[0, 0]), abs(frame.K[1, 1])
    if min(fx, fy) <= 0:
        raise ValueError(f"Invalid focal lengths in {frame.name}")
    return float(np.median(z[valid]) * max(1.0 / fx, 1.0 / fy))


def registration_parameters(source, target, args):
    """Derive metric thresholds from the coarser of the two sampling resolutions."""
    spacing = max(pixel_spacing(f, args.depth_scale, args.min_depth, args.max_depth)
                  for f in (source, target))
    cloud_spacing = spacing * args.stride
    threshold = args.ransac_threshold if args.ransac_threshold is not None else 4.0 * spacing
    return {"pixel_spacing_m": spacing, "cloud_spacing_m": cloud_spacing, "ransac_threshold_m": threshold,
            "icp_voxel_size_m": args.icp_voxel_size if args.icp_voxel_size is not None else 1.5 * cloud_spacing,
            "icp_max_distance_m": args.icp_max_distance if args.icp_max_distance is not None else 4.0 * cloud_spacing,
            "icp_max_step_m": args.icp_max_step_m if args.icp_max_step_m is not None else 0.5 * threshold,
            "icp_max_shift_m": args.icp_max_shift_m if args.icp_max_shift_m is not None else 0.5 * threshold}


# =============================================================================
# 3. Difference-of-Gaussians keypoint detector
# =============================================================================

# This implements scale-space construction, 3D extrema tests, a contrast test,
# and the Hessian edge-response test. It omits subpixel localization/refinement.

@dataclass(frozen=True)
class Keypoint:
    # x and y are in this octave's image, not in the full-resolution image.
    x: int
    y: int
    octave: int
    layer: int
    sigma: float
    response: float
    angle: float = 0.0

    @property
    def image_xy(self) -> tuple[float, float]:
        factor = 2 ** self.octave
        return float(self.x * factor), float(self.y * factor)


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Sample and normalize exp(-x^2 / (2 sigma^2))."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    radius = max(1, int(np.ceil(3 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(offsets ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Convolve horizontally and vertically with a Gaussian 1D kernel."""
    kernel = gaussian_kernel_1d(sigma)
    radius = len(kernel) // 2

    # A 2D Gaussian is separable: G(x,y) = g(x)g(y).
    padded_x = np.pad(image, ((0, 0), (radius, radius)), mode="reflect")
    horizontal = np.zeros_like(image, dtype=np.float64)
    for index, weight in enumerate(kernel):
        horizontal += weight * padded_x[:, index:index + image.shape[1]]
    padded_y = np.pad(horizontal, ((radius, radius), (0, 0)), mode="reflect")
    output = np.zeros_like(image, dtype=np.float64)
    for index, weight in enumerate(kernel):
        output += weight * padded_y[index:index + image.shape[0], :]
    return output


def build_scale_space(
    gray: np.ndarray, octaves: int = 3, intervals: int = 3, base_sigma: float = 1.6
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
    """Create Gaussian images G and DoG images D_i = G_{i+1} - G_i."""
    if gray.ndim != 2 or min(gray.shape) < 64:
        raise ValueError("gray must be a 2D image at least 64 pixels per side")
    if octaves < 1 or intervals < 1:
        raise ValueError("octaves and intervals must be positive")
    gaussian_pyramid = []
    dog_pyramid = []
    octave_base = gaussian_blur(gray.astype(np.float64), base_sigma)
    for _ in range(octaves):
        gaussian_layers = [octave_base]
        for layer in range(1, intervals + 3):
            sigma_previous = base_sigma * 2 ** ((layer - 1) / intervals)
            sigma_target = base_sigma * 2 ** (layer / intervals)
            # Gaussian variances add under convolution.
            sigma_increment = np.sqrt(sigma_target ** 2 - sigma_previous ** 2)
            gaussian_layers.append(gaussian_blur(gaussian_layers[-1], sigma_increment))
        dog_layers = [gaussian_layers[i + 1] - gaussian_layers[i]
                      for i in range(len(gaussian_layers) - 1)]
        gaussian_pyramid.append(gaussian_layers)
        dog_pyramid.append(dog_layers)

        # G at layer `intervals` has twice the base blur; after 2x downsampling
        # it becomes the base for the next octave.
        octave_base = gaussian_layers[intervals][::2, ::2]

    return gaussian_pyramid, dog_pyramid


def detect_dog_keypoints(
    dog_pyramid: list[list[np.ndarray]],
    intervals: int = 3,
    base_sigma: float = 1.6,
    contrast_threshold: float = 0.012,
    edge_ratio: float = 10.0,
    max_keypoints: int = 500,
) -> list[Keypoint]:
    """Keep local extrema across 3x3 pixels and three DoG scales."""
    candidates = []
    edge_limit = ((edge_ratio + 1) ** 2) / edge_ratio
    for octave, dogs in enumerate(dog_pyramid):
        for layer in range(1, intervals + 1):
            current = dogs[layer]
            height, width = current.shape
            center = current[1:-1, 1:-1]
            maximum = np.ones_like(center, dtype=bool)
            minimum = np.ones_like(center, dtype=bool)
            # Compare each point with 8 neighbors at its scale and 9 neighbors
            # at each adjacent scale: 26 comparisons in total.
            for other_layer in (layer - 1, layer, layer + 1):
                neighbor_image = dogs[other_layer]
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if other_layer == layer and dy == 0 and dx == 0:
                            continue
                        neighbor = neighbor_image[
                            1 + dy:height - 1 + dy,
                            1 + dx:width - 1 + dx,
                        ]
                        maximum &= center > neighbor
                        minimum &= center < neighbor
            # Reject weak extrema and extrema too close to an image edge for
            # a stable descriptor patch at their scale.
            # D[layer] = G[layer+1] - G[layer]. Associate the DoG response
            # with G[layer], whose scale is used for orientation/description.
            sigma = base_sigma * 2 ** (layer / intervals)
            margin = int(np.ceil(9 * sigma))
            interior = np.zeros_like(center, dtype=bool)
            if height > 2 * margin and width > 2 * margin:
                interior[margin - 1:height - margin - 1,
                         margin - 1:width - margin - 1] = True
            keep = (maximum | minimum) & (np.abs(center) >= contrast_threshold) & interior
            for row, column in np.argwhere(keep):
                y, x = int(row + 1), int(column + 1)
                # Hessian of the DoG image: broad edges have one large and one
                # small curvature. Reject if (trace H)^2/det H is too large.
                dxx = current[y, x + 1] + current[y, x - 1] - 2 * current[y, x]
                dyy = current[y + 1, x] + current[y - 1, x] - 2 * current[y, x]
                dxy = (current[y + 1, x + 1] - current[y + 1, x - 1]
                       - current[y - 1, x + 1] + current[y - 1, x - 1]) / 4
                determinant = dxx * dyy - dxy ** 2
                if determinant <= 0 or (dxx + dyy) ** 2 / determinant >= edge_limit:
                    continue
                candidates.append(Keypoint(
                    x=x, y=y, octave=octave, layer=layer, sigma=sigma,
                    response=float(abs(current[y, x])),
                ))

    # Limit descriptor work while retaining the strongest stable extrema.
    return sorted(candidates, key=lambda point: point.response, reverse=True)[:max_keypoints]


# =============================================================================
# 4. Orientation and 128-dimensional SIFT descriptors
# =============================================================================

def image_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central differences: gx = (I[x+1]-I[x-1])/2, similarly for gy."""
    gy, gx = np.gradient(image)
    return gx, gy


def dominant_orientation(
    keypoint: Keypoint, gx: np.ndarray, gy: np.ndarray
) -> float:
    """Find the highest of 36 Gaussian-weighted local gradient bins."""
    radius = max(1, round(4.5 * keypoint.sigma))
    y, x = keypoint.y, keypoint.x
    yy, xx = np.mgrid[
        max(1, y - radius):min(gx.shape[0] - 1, y + radius + 1),
        max(1, x - radius):min(gx.shape[1] - 1, x + radius + 1),
    ]
    dx, dy = xx - x, yy - y
    magnitude = np.hypot(gx[yy, xx], gy[yy, xx])
    angle = np.mod(np.arctan2(gy[yy, xx], gx[yy, xx]), 2 * np.pi)
    weight = np.exp(-(dx ** 2 + dy ** 2) / (2 * (1.5 * keypoint.sigma) ** 2))
    # Deposit gradient energy into adjacent orientation bins rather than
    # abruptly rounding an angle to one bin.
    bin_position = angle * (36 / (2 * np.pi))
    lower = np.floor(bin_position).astype(int) % 36
    fraction = bin_position - np.floor(bin_position)
    histogram = np.zeros(36, dtype=np.float64)
    np.add.at(histogram, lower.ravel(), ((1 - fraction) * magnitude * weight).ravel())
    np.add.at(histogram, ((lower + 1) % 36).ravel(), (fraction * magnitude * weight).ravel())
    peak = int(np.argmax(histogram))
    # Quadratic interpolation of the three bins around the dominant peak.
    left, middle, right = histogram[(peak - 1) % 36], histogram[peak], histogram[(peak + 1) % 36]
    denominator = left - 2 * middle + right
    offset = 0.0 if abs(denominator) < 1e-12 else 0.5 * (left - right) / denominator
    return float(((peak + offset) % 36) * (2 * np.pi / 36))


def descriptor_128(keypoint: Keypoint, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Accumulate 8 gradient directions within each of 4 x 4 spatial cells."""
    x, y = keypoint.x, keypoint.y
    angle = keypoint.angle
    # One spatial cell spans 3 sigma in the image. The patch rotates with the
    # keypoint, making the descriptor less sensitive to image rotation.
    cell_width = 3 * keypoint.sigma
    radius = int(np.ceil(cell_width * np.sqrt(2) * 2.5))
    yy, xx = np.mgrid[
        max(1, y - radius):min(gx.shape[0] - 1, y + radius + 1),
        max(1, x - radius):min(gx.shape[1] - 1, x + radius + 1),
    ]
    dx, dy = xx - x, yy - y
    cosine, sine = np.cos(angle), np.sin(angle)
    # Express each sample in the keypoint's rotated local coordinate system.
    local_x = (cosine * dx + sine * dy) / cell_width
    local_y = (-sine * dx + cosine * dy) / cell_width
    x_bin = local_x + 1.5  # 4 cell centers have indices 0, 1, 2, 3.
    y_bin = local_y + 1.5
    valid = (x_bin > -1) & (x_bin < 4) & (y_bin > -1) & (y_bin < 4)
    local_magnitude = np.hypot(gx[yy, xx], gy[yy, xx])[valid]
    gradient_angle = np.arctan2(gy[yy, xx], gx[yy, xx])[valid]
    direction_bin = np.mod(gradient_angle - angle, 2 * np.pi) * (8 / (2 * np.pi))
    x_bin, y_bin = x_bin[valid], y_bin[valid]
    local_x, local_y = local_x[valid], local_y[valid]
    # Gaussian weighting emphasizes gradients near the keypoint.
    weights = local_magnitude * np.exp(-(local_x ** 2 + local_y ** 2) / 8)
    histogram = np.zeros((4, 4, 8), dtype=np.float64)
    x_floor, y_floor = np.floor(x_bin).astype(int), np.floor(y_bin).astype(int)
    direction_floor = np.floor(direction_bin).astype(int)
    # Trilinear interpolation distributes a gradient between adjacent cells
    # and adjacent direction bins, reducing abrupt boundary changes.
    for x_offset in (0, 1):
        bx = x_floor + x_offset
        wx = 1 - np.abs(x_bin - bx)
        for y_offset in (0, 1):
            by = y_floor + y_offset
            wy = 1 - np.abs(y_bin - by)
            inside = (bx >= 0) & (bx < 4) & (by >= 0) & (by < 4)
            for direction_offset in (0, 1):
                bo = (direction_floor + direction_offset) % 8
                wo = 1 - np.abs(direction_bin - (direction_floor + direction_offset))
                np.add.at(
                    histogram,
                    (by[inside], bx[inside], bo[inside]),
                    (weights * wx * wy * wo)[inside],
                )
    descriptor = histogram.reshape(128)  # 4 x 4 x 8 = 128 values.
    norm = np.linalg.norm(descriptor)
    if norm > 0:
        descriptor /= norm
        descriptor = np.minimum(descriptor, 0.2)  # Suppress dominant gradients.
        descriptor /= max(np.linalg.norm(descriptor), 1e-12)
    return descriptor


def describe_keypoints(
    gaussian_pyramid: list[list[np.ndarray]], keypoints: list[Keypoint]
) -> tuple[list[Keypoint], np.ndarray]:
    """Produce oriented keypoints and one 128-vector per keypoint."""
    gradient_pyramid = [  # [size, sigma]
        [image_gradients(image) for image in octave]  # per Gaussian sigma
        for octave in gaussian_pyramid  # per image size
    ]
    oriented = []
    descriptors = []
    for point in keypoints:
        # DoG[layer] compares G[layer+1] with G[layer]. Use the lower
        # Gaussian level G[layer], which matches point.sigma.
        gx, gy = gradient_pyramid[point.octave][point.layer]
        oriented_point = replace(point, angle=dominant_orientation(point, gx, gy))
        descriptor = descriptor_128(oriented_point, gx, gy)
        if np.linalg.norm(descriptor) > 0:
            oriented.append(oriented_point)
            descriptors.append(descriptor)
    matrix = np.vstack(descriptors) if descriptors else np.empty((0, 128), dtype=np.float64)
    return oriented, matrix


# =============================================================================
# 5. Descriptor matching and valid 3D correspondences
# =============================================================================

@dataclass(frozen=True)
class Match:
    first: int
    second: int
    distance: float


def match_descriptors(
    first: np.ndarray, second: np.ndarray, ratio: float = 0.75,
) -> list[Match]:
    """Match descriptors using Euclidean distance, Lowe ratio and mutual search."""
    if first.ndim != 2 or second.ndim != 2 or first.shape[1] != 128 or second.shape[1] != 128:
        raise ValueError("Descriptor arrays must have shape (N, 128)")
    if len(first) == 0 or len(second) < 2:
        return []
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


def extract_features(frame, max_features=2500, depth_scale=1.0,
                     min_depth=0.01, max_depth=float("inf")):
    """Detect DoG keypoints and compute 128D SIFT-style descriptors."""
    cache_key = (max_features, depth_scale, min_depth, max_depth)
    if cache_key in frame.features_cache:
        return frame.features_cache[cache_key]

    # Convert RGB intensities to normalized luminance before scale-space construction.
    gray = (frame.rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])) / 255.0
    gaussian_pyramid, dog_pyramid = build_scale_space(gray)
    keypoints = detect_dog_keypoints(dog_pyramid, max_keypoints=max_features)
    keypoints, descriptors = describe_keypoints(gaussian_pyramid, keypoints)
    uv = np.asarray([point.image_xy for point in keypoints], dtype=float).reshape(-1, 2)

    # Only keep image locations where valid depth is available.
    if len(uv):
        z = frame.depth * depth_scale
        valid_depth = np.isfinite(z) & (z > min_depth) & (z < max_depth)
        u = np.rint(uv[:, 0]).astype(int)
        v = np.rint(uv[:, 1]).astype(int)
        h, w = valid_depth.shape
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        keep = inside.copy()
        keep[inside] = valid_depth[v[inside], u[inside]]
        uv, descriptors = uv[keep], descriptors[keep]

    result = (uv, np.asarray(descriptors).reshape(-1, 128))
    frame.features_cache[cache_key] = result
    return result


def match_sift_descriptors(descriptors_source, descriptors_target, ratio=0.75):
    """Apply Euclidean nearest-neighbor, Lowe ratio and mutual matching."""
    return match_descriptors(descriptors_source, descriptors_target, ratio=ratio)


def match_rgbd_frames(source, target, *, max_features=2500, ratio=0.75, depth_scale=1.0,
                      min_depth=0.01, max_depth=float("inf")):
    """Find tentative 2D pairs, then back-project both sides into 3D."""
    src_uv, src_desc = extract_features(source, max_features, depth_scale, min_depth, max_depth)
    dst_uv, dst_desc = extract_features(target, max_features, depth_scale, min_depth, max_depth)
    if len(src_desc) < 3 or len(dst_desc) < 3:
        raise RuntimeError(f"Too few SIFT descriptors between {source.name} and {target.name}")
    matches = match_sift_descriptors(src_desc, dst_desc, ratio)
    if len(matches) < 3:
        raise RuntimeError(f"Too few SIFT descriptor matches between {source.name} and {target.name}")
    uv_source = np.asarray([src_uv[match.first] for match in matches])
    uv_target = np.asarray([dst_uv[match.second] for match in matches])
    xyz_source, valid_source = keypoints_to_3d(uv_source, source, depth_scale, min_depth, max_depth)
    xyz_target, valid_target = keypoints_to_3d(uv_target, target, depth_scale, min_depth, max_depth)
    valid = valid_source & valid_target
    if valid.sum() < 3:
        raise RuntimeError(f"Too few valid 3D matches between {source.name} and {target.name}")
    return {"source_uv": uv_source[valid], "target_uv": uv_target[valid],
            "source_xyz": xyz_source[valid], "target_xyz": xyz_target[valid],
            "features_source": len(src_uv), "features_target": len(dst_uv),
            "descriptor_matches": len(matches)}


# =============================================================================
# 6. Rigid transformation estimation by Procrustes and SVD
# =============================================================================

def apply_transform(points, R, T):
    """Apply a rotation (3,3) and translation (3,) to (N,3) points."""
    return np.asarray(points) @ np.asarray(R).T + np.asarray(T).reshape(1, 3)


def compose_transforms(R_child, T_child, R_parent, T_parent):
    """Compose child->parent and parent->reference into child->reference."""
    R = R_parent @ R_child
    T = R_parent @ np.asarray(T_child).reshape(3) + np.asarray(T_parent).reshape(3)
    return R, T


def point_errors(source, target, R, T):
    """Euclidean 3D errors (in metres) for known point correspondences."""
    return np.linalg.norm(apply_transform(source, R, T) - target, axis=1)


def procrustes_svd(source, target):
    """Estimate R and T minimizing sum(||R * source_i + T - target_i||^2).

    Steps:
      1. Compute both centroids and subtract them.
      2. Form the 3x3 cross-covariance matrix.
      3. Calculate its SVD.
      4. Recover R, correcting a reflection if det(R) is negative.
      5. Recover T from the centroids.
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        raise ValueError("Procrustes requires at least 3 paired (N,3) points")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Procrustes requires finite 3D points")
    center_source = source.mean(axis=0)
    center_target = target.mean(axis=0)
    centered_source = source - center_source
    centered_target = target - center_target
    if np.linalg.matrix_rank(centered_source) < 2 or np.linalg.matrix_rank(centered_target) < 2:
        raise ValueError("Degenerate points: Procrustes needs 3 non-collinear matches")
    covariance = centered_source.T @ centered_target
    U, _, Vt = np.linalg.svd(covariance)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    T = center_target - R @ center_source
    return R, T


# =============================================================================
# 7. Robust 3D registration with RANSAC
# =============================================================================

def _valid_triplet(points):
    """Reject (nearly) collinear triplets using a scale-relative area test."""
    v1, v2 = points[1] - points[0], points[2] - points[0]
    scale2 = max(np.linalg.norm(v1)**2, np.linalg.norm(v2)**2, 1e-18)
    return np.linalg.norm(np.cross(v1, v2)) > 1e-5 * scale2


def ransac_rigid_3d(source, target, threshold=0.50, max_iterations=2000,
                    confidence=0.999, seed=2026):
    """Estimate a rigid pose, reject 3D outliers, and refit on inliers.

    Returns (R, T, inlier_mask, iterations). Threshold is in metres.
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        raise ValueError("RANSAC requires at least three matched (N,3) arrays")
    if not (np.isfinite(threshold) and threshold > 0 and max_iterations >= 1):
        raise ValueError("Invalid RANSAC parameters")
    rng = np.random.default_rng(seed)
    best_mask = None
    best_count, best_median = 0, float("inf")
    max_needed = int(max_iterations)
    iterations = 0
    while iterations < max_needed:
        iterations += 1
        chosen = rng.choice(len(source), 3, replace=False)
        if not _valid_triplet(source[chosen]) or not _valid_triplet(target[chosen]):
            continue
        try:
            R, T = procrustes_svd(source[chosen], target[chosen])
        except (ValueError, np.linalg.LinAlgError):
            continue
        errors = point_errors(source, target, R, T)
        inliers = errors <= threshold
        n_inliers = int(inliers.sum())
        if n_inliers < 3:
            continue
        median_error = float(np.median(errors[inliers]))
        if n_inliers > best_count or (n_inliers == best_count and median_error < best_median):
            best_mask, best_count, best_median = inliers, n_inliers, median_error
            # Standard RANSAC iteration bound: P(no all-inlier triple) = 1 - w^3.
            w = n_inliers / len(source)
            if w >= 1:
                max_needed = iterations
            else:
                needed = math.ceil(math.log(1-confidence) / math.log(max(1e-12, 1-w**3)))
                max_needed = min(max_needed, max(iterations, needed))
    if best_mask is None:
        raise RuntimeError("RANSAC did not find a valid rigid transformation")
    mask = best_mask
    # Recompute the pose using all inliers (not only the original three).
    for _ in range(5):
        R, T = procrustes_svd(source[mask], target[mask])
        updated = point_errors(source, target, R, T) <= threshold
        if updated.sum() < 3 or np.array_equal(updated, mask):
            break
        mask = updated
    R, T = procrustes_svd(source[mask], target[mask])
    final_mask = point_errors(source, target, R, T) <= threshold
    if final_mask.sum() < 3 or not np.isfinite(R).all() or not np.isfinite(T).all():
        raise RuntimeError("RANSAC refit did not retain a valid consensus")
    return R, T, final_mask, iterations


# =============================================================================
# 8. Point-to-point Iterative Closest Point (ICP)
# =============================================================================

def voxel_points(xyz, voxel_size=0.15, max_points=30000):
    """Represent every occupied 3D voxel by the average of its points."""
    xyz = np.asarray(xyz, float)
    if len(xyz) == 0:
        return xyz.reshape(0,3)
    keys = np.floor(xyz / voxel_size).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    centers = np.column_stack([np.bincount(inverse, weights=xyz[:, k]) / counts for k in range(3)])
    if len(centers) > max_points:
        centers = centers[np.linspace(0, len(centers)-1, max_points, dtype=int)]
    return centers


def rotation_angle_deg(R):
    """Angle in degrees of a relative rotation matrix."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1.0, 1.0))))


def icp_point_to_point(source, target, R_initial, T_initial, *,
                       max_iterations=10, max_distance=0.40, voxel_size=0.15,
                       min_pairs=40, tolerance=1e-4,
                       max_step_m=0.10, max_step_deg=1.0, diagnostics=None):
    """Refine the initial rigid pose using point-to-point ICP.

    Returns R, T, iteration count. When large/degenerate updates occur,
    the loop stops; the caller can compare ICP with the original RANSAC pose.
    """
    source_small = voxel_points(source, voxel_size)
    target_small = voxel_points(target, voxel_size)
    # Record the stopping criterion and the geometry of each proposed update.
    diag = diagnostics if diagnostics is not None else {}
    diag.update(source_voxel_points=len(source_small), target_voxel_points=len(target_small),
                min_pairs=min_pairs, max_step_m=max_step_m, max_step_deg=max_step_deg,
                stop_reason="max_iterations", attempts=[])
    if min(len(source_small), len(target_small)) < min_pairs:
        diag["stop_reason"] = "insufficient_voxel_points"
        raise ValueError("ICP needs more points in both clouds")
    tree = cKDTree(target_small)
    R = np.asarray(R_initial, float).copy()
    T = np.asarray(T_initial, float).reshape(3).copy()
    iterations = 0
    for _ in range(max_iterations):
        moved = apply_transform(source_small, R, T)
        distances, indices = tree.query(moved, k=1, distance_upper_bound=max_distance)
        valid = np.isfinite(distances)
        attempt = {"iteration": iterations + 1, "valid_pairs": int(valid.sum())}
        diag["attempts"].append(attempt)
        if valid.sum() < min_pairs:
            diag["stop_reason"] = "insufficient_correspondences"
            break
        # Already transformed source points and their nearest target neighbors.
        paired_source, paired_target = moved[valid], target_small[indices[valid]]
        try:
            dR, dT = procrustes_svd(paired_source, paired_target)
        except (ValueError, np.linalg.LinAlgError) as exc:
            diag["stop_reason"] = "procrustes_failure"
            attempt["error"] = str(exc)
            break
        angle = rotation_angle_deg(dR)
        shift = float(np.linalg.norm(dT))
        before = np.mean(np.linalg.norm(paired_source - paired_target, axis=1))
        after = np.mean(np.linalg.norm(apply_transform(paired_source, dR, dT) - paired_target, axis=1))
        attempt.update(rotation_deg=angle, translation_m=shift,
                       mean_distance_before_m=float(before), mean_distance_after_m=float(after),
                       rmse_before_m=float(np.sqrt(np.mean(np.sum((paired_source - paired_target)**2, axis=1)))),
                       rmse_after_m=float(np.sqrt(np.mean(np.sum((apply_transform(paired_source, dR, dT) - paired_target)**2, axis=1)))),
                       accepted=False)
        if angle > max_step_deg or shift > max_step_m:
            diag["stop_reason"] = "step_limit_exceeded"
            break
        if after > before + 1e-10:
            diag["stop_reason"] = "mean_distance_increased"
            break
        R, T = compose_transforms(R, T, dR, dT)
        iterations += 1
        attempt["accepted"] = True
        if (before - after) / max(before, np.finfo(float).tiny) < tolerance:
            diag["stop_reason"] = "converged"
            break
    return R, T, iterations


def alignment_metrics(source, target, R, T, max_distance, voxel_size):
    """Evaluate both nearest-neighbor directions on the same downsampled clouds.

    Distances are clipped at max_distance so losing overlap cannot artificially
    improve the score by removing difficult points from the evaluation.
    """
    a = apply_transform(voxel_points(source, voxel_size), R, T)
    b = voxel_points(target, voxel_size)
    if not len(a) or not len(b):
        raise ValueError("Cannot evaluate empty clouds")
    ab = cKDTree(b).query(a, k=1)[0]
    ba = cKDTree(a).query(b, k=1)[0]
    score = np.sqrt(0.5 * (np.mean(np.minimum(ab, max_distance)**2)
                           + np.mean(np.minimum(ba, max_distance)**2)))
    return {"clipped_rmse_m": float(score),
            "source_overlap": float(np.mean(ab <= max_distance)),
            "target_overlap": float(np.mean(ba <= max_distance))}


def accept_icp(source_pairs, target_pairs, inlier_mask, R_ransac, T_ransac, R_icp, T_icp,
               max_shift_m=0.15, max_angle_deg=1.0, inlier_threshold=0.50,
               diagnostics=None, geometry_before=None, geometry_after=None):
    """Accept ICP only when pose, feature and geometric consistency checks pass.

    This check limits pose changes and preserves the feature-based consensus.
    """
    old = point_errors(source_pairs[inlier_mask], target_pairs[inlier_mask], R_ransac, T_ransac)
    new = point_errors(source_pairs[inlier_mask], target_pairs[inlier_mask], R_icp, T_icp)
    shift = np.linalg.norm(np.asarray(T_icp).reshape(3)-np.asarray(T_ransac).reshape(3))
    angle = rotation_angle_deg(R_icp @ R_ransac.T)
    # Evaluate the candidate on the original feature-based inlier pairs.
    old_median, new_median = float(np.median(old)), float(np.median(new))
    retained = float((new <= inlier_threshold).mean())
    checks = {"translation_limit": bool(shift <= max_shift_m),
              "rotation_limit": bool(angle <= max_angle_deg),
              "median_error_limit": bool(new_median <= 1.05 * old_median + 1e-12),
              "feature_rmse_limit": bool(np.sqrt(np.mean(new**2)) <= 1.01 * np.sqrt(np.mean(old**2)) + 1e-12),
              "inlier_retention": bool(retained >= 0.90)}
    if geometry_before is not None and geometry_after is not None:
        checks["geometry_improved"] = bool(geometry_after["clipped_rmse_m"] <=
                                           0.995 * geometry_before["clipped_rmse_m"])
        checks["overlap_preserved"] = all(geometry_after[k] >= geometry_before[k] - 0.01
                                          for k in ("source_overlap", "target_overlap"))
    if diagnostics is not None:
        diagnostics["final_pose_check"] = {
            "translation_change_m": float(shift), "rotation_change_deg": float(angle),
            "max_shift_m": max_shift_m, "max_angle_deg": max_angle_deg,
            "ransac_median_m": old_median, "icp_median_m": new_median,
            "ransac_rmse_m": float(np.sqrt(np.mean(old**2))),
            "icp_rmse_m": float(np.sqrt(np.mean(new**2))),
            "retained_inlier_fraction": retained, "checks": checks,
            "geometry_before": geometry_before, "geometry_after": geometry_after}
    return all(checks.values())


# =============================================================================
# 9. Voxel fusion and MAT/PLY output
# =============================================================================

def save_transform(path, R, T):
    """Export the frame-to-reference rotation (3,3) and translation (3,1)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(path, {"R": np.asarray(R, np.float64).reshape(3, 3),
                   "T": np.asarray(T, np.float64).reshape(3, 1)})


class VoxelFusion:
    """Accumulate colored voxels across arbitrary numbers of frames.

    Every input point contributes to weighted mean XYZ and RGB, so a frame does
    not lose weight merely because it was inserted earlier in the sequence.
    Original raw clouds are not retained in memory.
    """
    def __init__(self, voxel_size=0.10, max_points=5_000_000):
        if not np.isfinite(voxel_size) or voxel_size <= 0 or not 8 <= max_points <= 5_000_000:
            raise ValueError("voxel_size must be positive and max_points must be in [8, 5000000]")
        self.voxel_size = float(voxel_size)
        self.max_points = int(max_points)
        self.keys = np.empty((0, 3), np.int64)
        self.counts = np.empty(0, np.int64)
        self.sum_xyz = np.empty((0, 3), np.float64)
        self.sum_rgb = np.empty((0, 3), np.float64)
        self.raw_count = 0

    def _aggregate(self, keys, sums_xyz, sums_rgb, counts):
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        lengths = np.bincount(inverse, weights=counts).astype(np.int64)
        xyz = np.column_stack([np.bincount(inverse, weights=sums_xyz[:, i]) for i in range(3)])
        rgb = np.column_stack([np.bincount(inverse, weights=sums_rgb[:, i]) for i in range(3)])
        self.keys, self.counts, self.sum_xyz, self.sum_rgb = unique, lengths, xyz, rgb

    def add(self, xyz, rgb):
        """Add a frame's registered points; deduplicate on the fixed voxel grid."""
        xyz = np.asarray(xyz, np.float64)
        rgb = np.asarray(rgb, np.uint8)
        if xyz.ndim != 2 or xyz.shape != rgb.shape or xyz.shape[1] != 3:
            raise ValueError("Each cloud must contain matching XYZ/RGB (N,3)")
        if not len(xyz):
            return
        if not np.isfinite(xyz).all():
            raise ValueError("XYZ contains NaN or infinity")
        self.raw_count += len(xyz)
        new_keys = np.floor(xyz / self.voxel_size).astype(np.int64)
        if len(self.keys):
            keys = np.vstack((self.keys, new_keys))
            xyz_sums = np.vstack((self.sum_xyz, xyz))
            rgb_sums = np.vstack((self.sum_rgb, rgb.astype(np.float64)))
            weights = np.r_[self.counts, np.ones(len(xyz), np.int64)]
        else:
            keys, xyz_sums, rgb_sums = new_keys, xyz, rgb.astype(np.float64)
            weights = np.ones(len(xyz), np.int64)
        self._aggregate(keys, xyz_sums, rgb_sums, weights)
        while len(self.keys) > self.max_points:
            # Coarsen the grid when the number of occupied voxels exceeds the point cap.
            self.voxel_size *= 2.0
            # Doubling the cell size creates a nested grid, so every old
            # voxel belongs to exactly one coarser voxel (including negatives).
            coarser_keys = self.keys // 2
            self._aggregate(coarser_keys, self.sum_xyz, self.sum_rgb, self.counts)

    def result(self):
        """Return final voxel centroids and their average RGB colors."""
        if not len(self.keys):
            raise RuntimeError("No valid points were added to the fusion")
        xyz = (self.sum_xyz / self.counts[:, None]).astype(np.float32)
        colors = np.clip(np.rint(self.sum_rgb / self.counts[:, None]), 0, 255).astype(np.uint8)
        return xyz, colors

    def save(self, output_dir, visuals=False):
        """Save the fused MAT cloud and optionally a PLY for inspection."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        xyz, rgb = self.result()
        savemat(output_dir / "pointcloud.mat", {"xyz": xyz, "rgb": rgb}, do_compression=True)
        if visuals:
            save_ply(output_dir / "pointcloud.ply", xyz, rgb)
        return len(xyz)


def save_ply(path, xyz, rgb):
    """Save a colored point cloud in standard binary little-endian PLY format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, np.float32)
    rgb = np.asarray(rgb, np.uint8)
    if xyz.shape != rgb.shape or xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("XYZ and RGB must have shape (N,3)")
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data = np.empty(len(xyz), dtype=dtype)
    for i, key in enumerate(("x", "y", "z")):
        data[key] = xyz[:, i]
    for i, key in enumerate(("red", "green", "blue")):
        data[key] = rgb[:, i]
    with path.open("wb") as stream:
        stream.write(("ply\nformat binary_little_endian 1.0\n"
                      f"element vertex {len(xyz)}\n"
                      "property float x\nproperty float y\nproperty float z\n"
                      "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                      "end_header\n").encode("ascii"))
        data.tofile(stream)


# =============================================================================
# 10. Optional diagnostic visualizations
# =============================================================================

def save_rgb_image(path, rgb):
    """Write a diagnostic RGB image with the correct channel order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Cannot write {path}")


def save_rgbd_preview(frame, path, depth_scale=1.0):
    """Place the RGB image beside a percentile-scaled depth preview."""
    z = frame.depth * depth_scale
    valid = np.isfinite(z) & (z > 0)
    intensity = np.zeros(z.shape, np.uint8)
    if valid.any():
        low, high = np.percentile(z[valid], [5, 95])
        intensity[valid] = np.clip((z[valid] - low) / max(high - low, 1e-9) * 255,
                                   0, 255).astype(np.uint8)
    depth_rgb = np.repeat(intensity[:, :, None], 3, axis=2)
    depth_rgb[~valid] = 255
    canvas = np.concatenate((frame.rgb, depth_rgb), axis=1)
    save_rgb_image(path, canvas)


def save_match_visualization(source, target, matches, inliers, path, max_lines=150):
    """Draw RANSAC inliers in green and rejected matches in red."""
    h = max(source.rgb.shape[0], target.rgb.shape[0])
    w = source.rgb.shape[1]
    canvas = np.zeros((h, w + target.rgb.shape[1], 3), np.uint8)
    canvas[:source.rgb.shape[0], :w] = source.rgb
    canvas[:target.rgb.shape[0], w:] = target.rgb
    positive, negative = np.flatnonzero(inliers), np.flatnonzero(~inliers)
    selection = np.r_[positive[:int(max_lines * 0.8)], negative[:int(max_lines * 0.2)]]
    for i in selection:
        x1, y1 = np.rint(matches["source_uv"][i]).astype(int)
        x2, y2 = np.rint(matches["target_uv"][i]).astype(int)
        color = (25, 220, 30) if inliers[i] else (225, 40, 50)
        a, b = (int(x1), int(y1)), (int(x2 + w), int(y2))
        cv2.line(canvas, a, b, color, 1)
        cv2.circle(canvas, a, 2, color, -1)
        cv2.circle(canvas, b, 2, color, -1)
    cv2.putText(canvas, f"{source.name} -> {target.name}: {inliers.sum()}/{len(inliers)} inliers",
                (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    save_rgb_image(path, canvas)

FRAME_COLORS = np.array([
    [242, 79, 79], [52, 211, 153], [96, 165, 250],
    [245, 158, 11], [165, 109, 234], [236, 72, 153],
], dtype=np.uint8)


# =============================================================================
# 11. Sequential registration and fusion pipeline
# =============================================================================

def register_pair(source, target, xyz, target_xyz, args, seed):
    """Estimate a local rigid pose, validate its consensus, then optionally refine."""
    params = registration_parameters(source, target, args)
    pairs = match_rgbd_frames(source, target, max_features=args.max_features,
                              ratio=args.ratio, depth_scale=args.depth_scale,
                              min_depth=args.min_depth, max_depth=args.max_depth)
    a, b = pairs["source_xyz"], pairs["target_xyz"]
    threshold = params["ransac_threshold_m"]
    R, T, inliers, trials = ransac_rigid_3d(a, b, threshold=threshold,
                                           max_iterations=args.ransac_iterations, seed=seed)
    # Three points determine a rigid pose but are not enough to validate it.
    if int(inliers.sum()) < args.min_inliers or inliers.mean() < args.min_inlier_ratio:
        raise RuntimeError(f"Weak RANSAC consensus: {inliers.sum()}/{len(inliers)} inliers")
    old_rmse = float(np.sqrt(np.mean(point_errors(a[inliers], b[inliers], R, T)**2)))
    method, steps = "RANSAC", 0
    diag = {"stop_reason": "disabled", "attempts": [], "final_pose_accepted": False}
    if not args.no_icp:
        try:
            candidate_R, candidate_T, steps = icp_point_to_point(
                xyz, target_xyz, R, T, max_iterations=args.icp_iterations,
                max_distance=params["icp_max_distance_m"], voxel_size=params["icp_voxel_size_m"],
                max_step_m=params["icp_max_step_m"], diagnostics=diag)
            if steps:
                before = alignment_metrics(xyz, target_xyz, R, T,
                                           params["icp_max_distance_m"], params["icp_voxel_size_m"])
                after = alignment_metrics(xyz, target_xyz, candidate_R, candidate_T,
                                          params["icp_max_distance_m"], params["icp_voxel_size_m"])
                if accept_icp(a, b, inliers, R, T, candidate_R, candidate_T,
                              max_shift_m=params["icp_max_shift_m"], inlier_threshold=threshold,
                              diagnostics=diag, geometry_before=before, geometry_after=after):
                    R, T, method = candidate_R, candidate_T, "ICP"
                    diag["final_pose_accepted"] = True
        except (ValueError, np.linalg.LinAlgError) as exc:
            diag["error"] = str(exc)
    final_rmse = float(np.sqrt(np.mean(point_errors(a[inliers], b[inliers], R, T)**2)))
    result = {"matches": len(a), "inliers": int(inliers.sum()), "method": method,
              "ransac_trials": trials, "icp_iterations": steps,
              "ransac_inlier_rmse_m": old_rmse, "final_inlier_rmse_m": final_rmse,
              "parameters": params, "icp_diagnostics": diag}
    return R, T, pairs, inliers, result


def run_part2(args):
    """Register a connected RGB-D sequence in the template coordinate system."""
    positive = (args.ransac_threshold, args.icp_voxel_size, args.icp_max_distance,
                args.icp_max_step_m, args.icp_max_shift_m, args.voxel_size)
    if (not np.isfinite(args.depth_scale) or args.depth_scale <= 0
            or not 0 < args.ratio < 1 or args.max_features < 3 or args.stride < 1
            or args.icp_iterations < 1 or args.ransac_iterations < 1 or args.min_inliers < 3
            or not 0 < args.min_inlier_ratio <= 1
            or any(v is not None and (not np.isfinite(v) or v <= 0) for v in positive)):
        raise ValueError("Invalid registration parameters")
    frames = find_frames(args.images_dir)
    reference = load_reference(args.reference_dir)
    reference_xyz, reference_rgb = backproject(reference, args.depth_scale, args.min_depth,
                                                args.max_depth, args.stride)
    ref_spacing = pixel_spacing(reference, args.depth_scale, args.min_depth, args.max_depth) * args.stride
    voxel_size = args.voxel_size if args.voxel_size is not None else ref_spacing
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fusion = VoxelFusion(voxel_size, args.max_points)
    fusion.add(reference_xyz, reference_rgb)
    identity = (np.eye(3), np.zeros(3))
    poses, report, colored_preview = {}, {}, []

    # Keep only a few RGB-D frames and clouds in memory for long sequences.
    @lru_cache(maxsize=5)
    def get_frame(i):
        frame = load_rgbd(args.images_dir, frames[i][1])
        xyz, rgb = backproject(frame, args.depth_scale, args.min_depth, args.max_depth, args.stride)
        return frame, xyz, rgb

    def get_target(i):
        if i is None:
            return reference, reference_xyz, identity
        frame, xyz, _ = get_frame(i)
        return frame, xyz, poses[i]

    if args.visuals:
        save_rgbd_preview(reference, output / "visuals/rgbd/reference.png", args.depth_scale)
        save_ply(output / "visuals/clouds/reference.ply", reference_xyz, reference_rgb)
        subset = reference_xyz[::max(1, len(reference_xyz)//20000)]
        colored_preview.append((subset, np.tile(FRAME_COLORS[0], (len(subset), 1))))

    def record(i, pose, info, is_reference=False):
        frame, xyz, rgb = get_frame(i)
        poses[i] = pose
        xyz_ref = apply_transform(xyz, *pose)
        # The exact template copy has already contributed its points.
        if not is_reference:
            fusion.add(xyz_ref, rgb)
        report[i] = {"frame": frame.name, "points": len(xyz), **info}
        if args.visuals:
            save_rgbd_preview(frame, output / "visuals/rgbd" / f"{frame.name}.png", args.depth_scale)
            save_ply(output / "visuals/clouds" / f"{frame.name}_aligned.ply", xyz_ref, rgb)
            if not is_reference:
                subset = xyz_ref[::max(1, len(xyz_ref)//20000)]
                colored_preview.append((subset, np.tile(FRAME_COLORS[(i+1) % len(FRAME_COLORS)], (len(subset), 1))))
        print(f"{frame.name}: {len(xyz)} points, {info['matches']} matches, "
              f"{info['inliers']} inliers, pose={info['method']}")

    # Locate an exact template copy anywhere in the sequence. A central anchor
    # permits registration towards both ends without composing unnecessary poses.
    anchors = []
    for i, (_, stem) in enumerate(frames):
        frame = load_rgbd(args.images_dir, stem)
        if identical_rgbd(reference, frame):
            anchors.append(i)
            record(i, identity, {"matched_to": "reference", "matches": 0, "inliers": 0,
                                "method": "identity", "icp_iterations": 0,
                                "ransac_inlier_rmse_m": None, "final_inlier_rmse_m": None,
                                "icp_diagnostics": {"stop_reason": "reference_identity", "attempts": [],
                                                    "final_pose_accepted": False}}, is_reference=True)
    pending = set(range(len(frames))) - set(poses)
    failures = {}
    attempted = set()
    while pending:
        # Prefer frames next to the registered set. An external template can
        # anchor any frame; failed pairs are not repeated on subsequent passes.
        order = sorted(pending, key=lambda i: (min((abs(i-j) for j in poses), default=0), i))
        progress = False
        for i in order:
            frame, xyz, _ = get_frame(i)
            # Try the closest registered frames, with the template as fallback.
            candidates = sorted(poses, key=lambda j: (abs(i-j), j))[:3] + [None]
            for j in candidates:
                if (i, j) in attempted:
                    continue
                attempted.add((i, j))
                target, target_xyz, parent_pose = get_target(j)
                try:
                    R, T, pairs, inliers, info = register_pair(frame, target, xyz, target_xyz,
                                                              args, args.seed + i)
                except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                    failures.setdefault(i, []).append({"target": target.name, "reason": str(exc)})
                    continue
                pose = compose_transforms(R, T, *parent_pose)
                info.update(matched_to=target.name, failed_candidates=failures.get(i, []))
                record(i, pose, info)
                if args.visuals:
                    save_match_visualization(frame, target, pairs, inliers,
                        output / "visuals/matches" / f"{frame.name}_to_{target.name}.png")
                    print(f"  RANSAC threshold={info['parameters']['ransac_threshold_m']:.5g} m; "
                          f"ICP accepted={info['icp_diagnostics']['final_pose_accepted']}")
                pending.remove(i)
                progress = True
                break
        if not progress:
            details = {frames[i][1]: failures.get(i, []) for i in sorted(pending)}
            if args.visuals:
                (output / "registration_failure.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
            raise RuntimeError(f"Cannot reliably register all frames to the template: {details}")

    # Export only after every frame has a pose connected to the reference.
    for i, (number, _) in enumerate(frames):
        save_transform(output / f"transform_{number}.mat", *poses[i])
    total = fusion.save(output, visuals=args.visuals)
    if colored_preview:
        save_ply(output / "visuals/registered_by_frame_preview.ply",
                 np.vstack([item[0] for item in colored_preview]),
                 np.vstack([item[1] for item in colored_preview]))
    summary = {"reference": reference.name, "reference_sequence_frames": [frames[i][1] for i in anchors],
               "number_of_frames": len(frames), "raw_points": fusion.raw_count,
               "final_points": total, "voxel_size_m": fusion.voxel_size,
               "initial_voxel_size_m": voxel_size, "reference_pixel_spacing_m": ref_spacing,
               "depth_scale": args.depth_scale, "frames": [report[i] for i in range(len(frames))]}
    if args.visuals:
        (output / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Finished: {len(frames)} frames; {fusion.raw_count} points -> {total} fused points")
    print(f"Final voxel size: {fusion.voxel_size:g} m")
    return summary


# =============================================================================
# 12. Command-line interface
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("images_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--max-features", type=int, default=2500)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--depth-scale", type=float, default=1.0)
    parser.add_argument("--min-depth", type=float, default=0.01)
    parser.add_argument("--max-depth", type=float, default=float("inf"))
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--ransac-threshold", type=float, default=None, help="RANSAC threshold in metres; default: adaptive")
    parser.add_argument("--min-inliers", type=int, default=6)
    parser.add_argument("--min-inlier-ratio", type=float, default=0.20)
    parser.add_argument("--ransac-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-icp", action="store_true")
    parser.add_argument("--icp-iterations", type=int, default=10)
    parser.add_argument("--icp-max-distance", type=float, default=None)
    parser.add_argument("--icp-max-step-m", type=float, default=None,
                        help="Maximum incremental ICP translation in metres")
    parser.add_argument("--icp-max-shift-m", type=float, default=None)
    parser.add_argument("--icp-voxel-size", type=float, default=None)
    parser.add_argument("--voxel-size", type=float, default=None, help="Fusion voxel in metres; default: adaptive")
    parser.add_argument("--max-points", type=int, default=5_000_000)
    parser.add_argument("--visuals", action="store_true",
                        help="Save optional RGB-D previews, matches, PLY clouds and run summary")
    parser.add_argument("--no-visuals", dest="visuals", action="store_false",
                        help=argparse.SUPPRESS)
    parser.set_defaults(visuals=False)
    run_part2(parser.parse_args())


if __name__ == "__main__":
    main()
