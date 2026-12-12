"""PIV Part I: feature extraction and entry point for homography estimation.

Usage: python main1.py path_to_refdir path_images_dir path_feature_dir path_output_dir
Original project: https://github.com/chanyu867/IST-CV-final-proj
Authors: Karla Arzate, Margaret Kozhuzko, Jakob Furth, Yu Irie.
OpenCV is used only for image decoding and RGB channel conversion.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import argparse
import re

import cv2
import numpy as np
from scipy.io import savemat
import part1


# =============================================================================
# 1. Difference-of-Gaussians keypoint detector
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
# 2. Orientation and SIFT descriptor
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
        [image_gradients(image) for image in octave]  # per gausian sigma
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
# 3. Complete feature extraction
# =============================================================================

def grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB to luminance in [0, 1] for DoG and gradient calculations."""
    return (rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])) / 255.0


def extract_features(rgb: np.ndarray):
    """Run Gaussian pyramid -> DoG extrema -> orientation -> 128 descriptor."""
    gaussian, dog = build_scale_space(grayscale(rgb))
    points = detect_dog_keypoints(dog)  # key points
    oriented_points, descriptors = describe_keypoints(gaussian, points)
    return oriented_points, descriptors


# =============================================================================
# 4. PIV delivery adapter (input/output and required command-line interface)
# =============================================================================

def save_features(image_path: Path, feature_dir: Path) -> None:
    """Extract manual SIFT features and save the required 130 x N kp matrix."""
    # Delivery adaptation: OpenCV is only an RGB image reader. The original
    # panorama used Pillow; retain the decoder used in the tested Part I.
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read {image_path}")
    points, descriptors = extract_features(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    # Coordinates refer to the full input image, not to an octave.
    coordinates = np.array([p.image_xy for p in points], dtype=np.float64).reshape(-1, 2)
    # Official pivist/features layout: first two rows x,y; next 128 rows descriptors.
    combined = np.concatenate((coordinates.T, descriptors.T), axis=0).astype(np.float32)
    savemat(str(feature_dir / (image_path.stem + ".mat")), {"kp": combined})
    print(f"{image_path.name}: {len(points)} keypoints", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("path_to_refdir", "path_images_dir", "path_feature_dir", "path_output_dir"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ref = args.path_to_refdir / "templateimg.jpg"
    frames = sorted(p for p in args.path_images_dir.glob("*.jpg")
                    if re.fullmatch(r".+_\d{4}\.jpg", p.name))
    if not ref.is_file() or not frames:
        parser.error("Require templateimg.jpg and sequence *_NNNN.jpg")
    args.path_feature_dir.mkdir(parents=True, exist_ok=True)
    # Extract the supplied reference separately; it can be any sequence frame.
    save_features(ref, args.path_feature_dir)
    for frame in frames:
        save_features(frame, args.path_feature_dir)
    # The required geometry entry point uses only the stored feature data.
    part1.part1(args.path_to_refdir, args.path_images_dir,
                args.path_feature_dir, args.path_output_dir)


if __name__ == "__main__":
    main()
