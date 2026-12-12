"""Compare fixed-rotation RANSAC and least-squares 3D-to-2D own-view fits."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.optimize import least_squares

from src.pipeline.multicam_config import OUTPUT_ROOT, video_paths
from src.analysis.plot_multicam_quality import load_npz
from src.visualization.render_cross_camera_overlay import (draw_skeleton, open_encoder,
                                         pad_to_height, visible_pixels)


CAMERAS = ("camera1", "camera2", "camera3")
COLORS = {"camera1": (235, 190, 45), "camera2": (55, 175, 245),
          "camera3": (210, 80, 225)}  # BGR: cyan, amber, magenta
OBSERVED = (245, 245, 245)
RANSAC_THRESHOLD_PX = 45.
RANSAC_TRIALS = 80
HEADER_HEIGHT = 96


def project(xyz: np.ndarray, matrix: np.ndarray,
            distortion: np.ndarray) -> np.ndarray:
    image, _ = cv2.projectPoints(xyz.reshape(-1, 1, 3), np.zeros(3),
                                 np.zeros(3), matrix, distortion)
    return image.reshape(-1, 2)


def linear_translation(world: np.ndarray, normalized_uv: np.ndarray) -> np.ndarray | None:
    count = len(world)
    design = np.zeros((2 * count, 3))
    design[0::2, 0] = 1.
    design[1::2, 1] = 1.
    design[0::2, 2] = -normalized_uv[:, 0]
    design[1::2, 2] = -normalized_uv[:, 1]
    target = np.empty(2 * count)
    target[0::2] = normalized_uv[:, 0] * world[:, 2] - world[:, 0]
    target[1::2] = normalized_uv[:, 1] * world[:, 2] - world[:, 1]
    estimate, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    return estimate if rank == 3 else None


def fit_ransac_translation(world: np.ndarray, observed: np.ndarray,
                           matrix: np.ndarray, distortion: np.ndarray,
                           fallback: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Use minimal fixed-R translation fits, pixel consensus, then inlier LS."""
    minimum_depth = max(.01, -float(np.min(world[:, 2])) + .01)
    normalized = cv2.undistortPoints(observed.reshape(-1, 1, 2),
                                     matrix, distortion).reshape(-1, 2)
    generator = np.random.default_rng(seed)
    best_inliers = None
    best_translation = None
    best_score = (-1, -np.inf)
    for _ in range(RANSAC_TRIALS):
        subset = generator.choice(len(world), size=4, replace=False)
        translation = linear_translation(world[subset], normalized[subset])
        if translation is None or translation[2] <= minimum_depth:
            continue
        error = np.linalg.norm(project(world + translation, matrix, distortion)
                               - observed, axis=1)
        inliers = error <= RANSAC_THRESHOLD_PX
        count = int(inliers.sum())
        score = (count, -float(np.median(error[inliers])) if count else -np.inf)
        if score > best_score:
            best_score = score
            best_inliers = inliers
            best_translation = translation
    if best_inliers is None or best_inliers.sum() < 6:
        error = np.linalg.norm(project(world + fallback, matrix, distortion)
                               - observed, axis=1)
        return fallback, error <= RANSAC_THRESHOLD_PX

    def residual(translation):
        return (project(world[best_inliers] + translation, matrix, distortion)
                - observed[best_inliers]).ravel()

    refined = least_squares(
        residual, best_translation,
        bounds=([-np.inf, -np.inf, minimum_depth], [np.inf] * 3),
        loss="soft_l1", f_scale=15., max_nfev=80).x
    error = np.linalg.norm(project(world + refined, matrix, distortion)
                           - observed, axis=1)
    return refined, error <= RANSAC_THRESHOLD_PX


def fit_all_frames(pose: dict, calibration: Path) -> tuple[dict, dict]:
    placed = {}
    masks = {}
    count = len(pose["frames"])
    for camera_index, camera in enumerate(CAMERAS):
        matrix = np.load(calibration / f"{camera}_K.npy")
        distortion = np.load(calibration / f"{camera}_dist.npy")
        world = pose[f"{camera}_world_xyz"]
        observed = pose[f"{camera}_uv"]
        visibility = pose[f"{camera}_visibility"]
        least_squares_xyz = pose[f"{camera}_camera_xyz"]
        placed[camera] = np.full_like(world, np.nan)
        masks[camera] = np.zeros(world.shape[:2], bool)
        for frame in range(count):
            good = (np.isfinite(world[frame]).all(1)
                    & np.isfinite(observed[frame]).all(1)
                    & (visibility[frame] > .5))
            good[:11] = False
            if good.sum() < 6 or not np.isfinite(least_squares_xyz[frame]).all():
                continue
            fallback = least_squares_xyz[frame, 0] - world[frame, 0]
            translation, inliers = fit_ransac_translation(
                world[frame, good], observed[frame, good], matrix, distortion,
                fallback, seed=100000 * camera_index + frame)
            placed[camera][frame] = world[frame] + translation
            masks[camera][frame, np.flatnonzero(good)] = inliers
            if (frame + 1) % 100 == 0 or frame + 1 == count:
                print(f"{camera}: fitted {frame + 1}/{count} RANSAC translations",
                      flush=True)
    return placed, masks


def frame_error(pose: dict, xyz: np.ndarray, camera: str,
                matrix: np.ndarray, distortion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = len(xyz)
    medians = np.full(count, np.nan)
    joints = np.zeros(count, int)
    observed = pose[f"{camera}_uv"]
    visibility = pose[f"{camera}_visibility"]
    for frame in range(count):
        good = ((visibility[frame] > .5)
                & np.isfinite(observed[frame]).all(1)
                & np.isfinite(xyz[frame]).all(1))
        good[:11] = False
        joints[frame] = int(good.sum())
        if good.any():
            error = np.linalg.norm(project(xyz[frame, good], matrix, distortion)
                                   - observed[frame, good], axis=1)
            medians[frame] = float(np.median(error))
    return medians, joints


def panel(image: np.ndarray, pose: dict, xyz: np.ndarray, camera: str,
          method: str, index: int, frame: int, time_s: float,
          matrix: np.ndarray, distortion: np.ndarray,
          error_px: float, valid_count: int, inlier_count: int | None,
          width: int) -> np.ndarray:
    native_height, native_width = image.shape[:2]
    height = round(native_height * width / native_width)
    canvas = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    scale = width / native_width
    observed = pose[f"{camera}_uv"][index]
    detected = visible_pixels(observed,
                              pose[f"{camera}_visibility"][index] > .5,
                              native_width, native_height)
    good_3d = np.isfinite(xyz[index]).all(1) & (xyz[index, :, 2] > 0)
    projected = np.full_like(observed, np.nan)
    if good_3d.any():
        projected[good_3d] = project(xyz[index, good_3d], matrix, distortion)
    projected_valid = visible_pixels(projected, good_3d,
                                     native_width, native_height)
    draw_skeleton(canvas, projected, projected_valid, COLORS[camera], scale)
    draw_skeleton(canvas, observed, detected, OBSERVED, scale)
    header = np.full((HEADER_HEIGHT, width, 3), 24, np.uint8)
    title = (f"J | CAMERA {camera[-1]} | {method.upper()} | "
             f"frame {frame} | {time_s:.2f} s")
    cv2.putText(header, title, (15, 28), cv2.FONT_HERSHEY_SIMPLEX,
                .56, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.circle(header, (23, 55), 6, OBSERVED, -1)
    cv2.putText(header, "MediaPipe 2D", (38, 61), cv2.FONT_HERSHEY_SIMPLEX,
                .47, OBSERVED, 1, cv2.LINE_AA)
    cv2.circle(header, (250, 55), 6, COLORS[camera], -1)
    cv2.putText(header, "own 3D projected", (265, 61), cv2.FONT_HERSHEY_SIMPLEX,
                .47, COLORS[camera], 1, cv2.LINE_AA)
    detail = f"median error {error_px:.1f} px | {valid_count} visible joints"
    if inlier_count is not None:
        detail += f" | {inlier_count} RANSAC inliers"
    cv2.putText(header, detail, (18, 83), cv2.FONT_HERSHEY_SIMPLEX,
                .45, (225, 225, 225), 1, cv2.LINE_AA)
    return np.vstack((header, canvas))


def render_videos(sequence: str, pose: dict, fits: dict, inliers: dict,
                  errors: dict, calibration: Path, root: Path,
                  stride: int, max_frames: int | None, width: int) -> dict:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required")
    frames = pose["frames"]
    times = frames / float(pose["fps"])
    end = len(frames) if max_frames is None else min(len(frames), max_frames)
    selected = np.arange(0, end, stride)
    if len(selected) < 2:
        raise ValueError("Need at least two selected frames")
    fps = 1 / float(np.median(np.diff(times[selected])))
    paths = video_paths(sequence)
    captures = {camera: cv2.VideoCapture(str(paths[camera])) for camera in CAMERAS}
    if not all(capture.isOpened() for capture in captures.values()):
        raise FileNotFoundError("Could not open all three raw videos")
    native_sizes = {camera: (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                             int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                    for camera, capture in captures.items()}
    positions = {camera: 0 for camera in CAMERAS}
    last_images = {}
    matrices = {camera: np.load(calibration / f"{camera}_K.npy") for camera in CAMERAS}
    distortions = {camera: np.load(calibration / f"{camera}_dist.npy") for camera in CAMERAS}
    out_dir = root / "plots/videos" / sequence
    preview_dir = root / "plots/quality" / sequence
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    video_height = max(round(height * width / native_width) + HEADER_HEIGHT
                       for native_width, height in native_sizes.values())
    video_height += video_height % 2
    videos = {method: out_dir / f"3d_frame_{method}_own_camera_projection.mp4"
              for method in fits}
    previews = {method: preview_dir / f"3d_frame_{method}_own_camera_projection_preview.png"
                for method in fits}
    encoders = {method: open_encoder(path, 3 * width, video_height, fps)
                for method, path in videos.items()}
    unreadable = {camera: [] for camera in CAMERAS}
    try:
        for number, index in enumerate(selected):
            raw = {}
            for camera in CAMERAS:
                capture = captures[camera]
                frame = int(frames[index])
                while positions[camera] < frame:
                    if not capture.grab():
                        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                        positions[camera] = frame
                        break
                    positions[camera] += 1
                okay, image = capture.read()
                positions[camera] = frame + 1
                if not okay:
                    unreadable[camera].append(frame)
                    image = last_images.get(camera)
                    if image is None:
                        frame_width, frame_height = native_sizes[camera]
                        image = np.full((frame_height, frame_width, 3), 30, np.uint8)
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame + 1)
                else:
                    last_images[camera] = image
                raw[camera] = image
            for method in fits:
                panels = []
                for camera in CAMERAS:
                    medians, joint_counts = errors[method][camera]
                    panels.append(pad_to_height(panel(
                        raw[camera], pose, fits[method][camera], camera,
                        "RANSAC t only" if method == "ransac" else "least squares t only",
                        int(index), int(frames[index]), float(times[index]),
                        matrices[camera], distortions[camera],
                        float(medians[index]), int(joint_counts[index]),
                        int(inliers[camera][index].sum()) if method == "ransac" else None,
                        width), video_height))
                picture = np.hstack(panels)
                if number == 0:
                    cv2.imwrite(str(previews[method]), picture)
                encoders[method].stdin.write(picture.tobytes())
            if (number + 1) % 50 == 0 or number + 1 == len(selected):
                print(f"Rendered {number + 1}/{len(selected)} own-view frames",
                      flush=True)
    except Exception:
        for encoder in encoders.values():
            encoder.kill()
            encoder.wait()
        raise
    finally:
        for capture in captures.values():
            capture.release()
    for method, encoder in encoders.items():
        encoder.stdin.close()
        error = encoder.stderr.read().decode(errors="replace")
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg {method}: {error}")
    return {"videos": {method: str(path) for method, path in videos.items()},
            "previews": {method: str(path) for method, path in previews.items()},
            "rendered_frames": len(selected), "stride": stride, "fps": fps,
            "unreadable_source_frames": unreadable}


def save_errors(pose: dict, errors: dict, inliers: dict, path: Path) -> dict:
    frames = pose["frames"]
    times = frames / float(pose["fps"])
    columns = ["frame", "time_s"]
    for method in ("ransac", "least_squares"):
        for camera in CAMERAS:
            columns.extend((f"{method}_{camera}_median_px",
                            f"{method}_{camera}_visible_joints"))
            if method == "ransac":
                columns.append(f"{method}_{camera}_inliers")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for index, frame in enumerate(frames):
            row = [int(frame), float(times[index])]
            for method in ("ransac", "least_squares"):
                for camera in CAMERAS:
                    median, count = errors[method][camera]
                    row.extend((float(median[index]), int(count[index])))
                    if method == "ransac":
                        row.append(int(inliers[camera][index].sum()))
            writer.writerow(row)
    return {method: {camera: float(np.nanmedian(errors[method][camera][0]))
                     for camera in CAMERAS}
            for method in errors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", nargs="?", default="J")
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--width", type=int, default=960)
    args = parser.parse_args()
    if args.stride < 1 or args.width < 320 or args.width % 2:
        parser.error("--stride must be positive and --width even and at least 320")
    pose = load_npz(args.root / "poses" / f"{args.sequence}.npz")
    calibration = args.root / "calibration"
    cache_dir = args.root / "samples" / args.sequence / "own_camera_projection"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ransac_path = cache_dir / "translation_ransac.npz"
    if ransac_path.exists():
        ransac_cache = load_npz(ransac_path)
        if not np.array_equal(ransac_cache["frames"], pose["frames"]):
            raise ValueError("RANSAC cache frame indices differ")
        ransac = {camera: ransac_cache[f"{camera}_camera_xyz"] for camera in CAMERAS}
        inliers = {camera: ransac_cache[f"{camera}_inliers"] for camera in CAMERAS}
    else:
        ransac, inliers = fit_all_frames(pose, calibration)
        np.savez_compressed(ransac_path, frames=pose["frames"],
                            **{f"{camera}_camera_xyz": ransac[camera]
                               for camera in CAMERAS},
                            **{f"{camera}_inliers": inliers[camera]
                               for camera in CAMERAS})
    least_squares_fit = {camera: pose[f"{camera}_camera_xyz"] for camera in CAMERAS}
    fits = {"ransac": ransac, "least_squares": least_squares_fit}
    errors = {}
    for method, cameras in fits.items():
        errors[method] = {}
        for camera in CAMERAS:
            matrix = np.load(calibration / f"{camera}_K.npy")
            distortion = np.load(calibration / f"{camera}_dist.npy")
            errors[method][camera] = frame_error(
                pose, cameras[camera], camera, matrix, distortion)
    csv_path = cache_dir / "own_camera_projection_errors.csv"
    median_errors = save_errors(pose, errors, inliers, csv_path)
    rendered = render_videos(args.sequence, pose, fits, inliers, errors,
                             calibration, args.root, args.stride,
                             args.max_frames, args.width)
    summary = {"sequence": args.sequence, "frames": len(pose["frames"]),
               "pose_input": str(args.root / "poses" / f"{args.sequence}.npz"),
               "camera_rotation": "identity for both methods",
               "ransac": {"threshold_px": RANSAC_THRESHOLD_PX,
                          "trials_per_frame": RANSAC_TRIALS,
                          "minimal_joints": 4,
                          "refinement": "soft_l1 least_squares on inliers, f_scale=15 px",
                          "cache": str(ransac_path)},
               "least_squares": "active J translation-only fit; soft_l1 loss, f_scale=15 px, all visible body joints",
               "median_own_view_pixel_error": median_errors,
               "errors_csv": str(csv_path),
               "panel_order": list(CAMERAS),
               "colors": "white = observed MediaPipe 2D; cyan/amber/magenta = projected own-camera 3D",
               **rendered}
    summary_path = cache_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
