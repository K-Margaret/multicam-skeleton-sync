"""Cross-project the independent 3D skeletons using 2D stereo rotations.

Compare the original 3D Procrustes/RANSAC pose with each 2D essential-matrix
rotation. Hold the original 3D translation fixed to isolate R, and separately
fit one translation magnitude along each 2D method's unit t direction from
the 3D joints. All methods use the same paired body-joint evaluation mask.
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from estimate_stereo_pose_2d import load_camera_matrices

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ("camera1", "camera2")
BODY_EDGES = [
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27),
    (26, 28), (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]


def fit_translation_scale(source: np.ndarray, target: np.ndarray,
                          mask: np.ndarray, rotation: np.ndarray,
                          translation_unit: np.ndarray) -> float:
    """Median 3D displacement component along a fixed 2D translation ray."""
    unit = np.asarray(translation_unit, dtype=float)
    unit /= np.linalg.norm(unit)
    residuals = target[mask] - source[mask] @ rotation.T
    if not len(residuals) or not np.isfinite(residuals).all():
        raise ValueError("No finite 3D joint pairs for translation-scale fitting")
    scale = float(np.median(residuals @ unit))
    if scale <= 0:
        raise ValueError("Fitted translation scale is nonpositive; check pose direction")
    return scale


def project_points(xyz: np.ndarray, matrix: np.ndarray,
                   distortion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pixels = np.full(xyz.shape[:2] + (2,), np.nan)
    positive = np.isfinite(xyz).all(2) & (xyz[:, :, 2] > 0)
    if positive.any():
        projected, _ = cv2.projectPoints(xyz[positive], np.zeros(3),
                                         np.zeros(3), matrix, distortion)
        pixels[positive] = projected.reshape(-1, 2)
    return pixels, positive


def cross_project(source: np.ndarray, target: np.ndarray,
                  rotation: np.ndarray, translation: np.ndarray,
                  matrices: dict, distortion: dict) -> tuple[dict, dict]:
    camera2_from_1 = source @ rotation.T + translation
    camera1_from_2 = (target - translation) @ rotation
    projected, positive = {}, {}
    for camera, xyz in (("camera1", camera1_from_2),
                        ("camera2", camera2_from_1)):
        projected[camera], positive[camera] = project_points(
            xyz, matrices[camera], distortion[camera])
    return projected, positive


def frame_rms(errors: np.ndarray) -> np.ndarray:
    counts = np.isfinite(errors).sum(1)
    squared = np.nansum(errors ** 2, axis=1)
    return np.sqrt(np.divide(squared, counts, out=np.full(len(errors), np.nan),
                             where=counts > 0))


def summarize(errors: dict, valid: dict) -> dict:
    return {camera: {"rms_px": float(np.sqrt(np.mean(errors[camera][valid[camera]] ** 2))),
                     "mean_px": float(np.mean(errors[camera][valid[camera]])),
                     "median_px": float(np.median(errors[camera][valid[camera]])),
                     "joint_observations": int(valid[camera].sum())}
            for camera in CAMERAS}


def overlay_size(width: int, height: int, output_width: int) -> tuple[int, int]:
    scale = min(1., output_width / width)
    return (max(2, int(round(width * scale / 2)) * 2),
            max(2, int(round(height * scale / 2)) * 2))


def draw_overlay(image: np.ndarray, observed: np.ndarray,
                 projected: np.ndarray, valid: np.ndarray,
                 label: str, output_width: int) -> np.ndarray:
    width, height = overlay_size(image.shape[1], image.shape[0], output_width)
    canvas = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    scale = np.array([width / image.shape[1], height / image.shape[0]])
    observed = observed * scale
    projected = projected * scale
    green, magenta = (35, 210, 45), (215, 45, 220)
    for first, second in BODY_EDGES:
        if valid[first] and valid[second]:
            a = tuple(np.rint(observed[first]).astype(int))
            b = tuple(np.rint(observed[second]).astype(int))
            c = tuple(np.rint(projected[first]).astype(int))
            d = tuple(np.rint(projected[second]).astype(int))
            cv2.line(canvas, a, b, green, 2, cv2.LINE_AA)
            cv2.line(canvas, c, d, magenta, 2, cv2.LINE_AA)
    for joint in np.flatnonzero(valid):
        a = tuple(np.rint(observed[joint]).astype(int))
        b = tuple(np.rint(projected[joint]).astype(int))
        cv2.circle(canvas, a, 3, green, -1, cv2.LINE_AA)
        cv2.circle(canvas, b, 4, magenta, 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (width, 54), (20, 20, 20), -1)
    cv2.putText(canvas, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX,
                .55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "green: observed | magenta: other 3D projected",
                (10, 44), cv2.FONT_HERSHEY_SIMPLEX, .42,
                (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def render_videos(recordings: Path, out: Path, frames: np.ndarray, fps: float,
                  observed: dict, evaluations: dict, valid: dict,
                  output_width: int, selected_methods: list[str]) -> None:
    captures = {camera: cv2.VideoCapture(str(recordings / f"{camera}.mov"))
                for camera in CAMERAS}
    writers = {}
    next_frame = {camera: 0 for camera in CAMERAS}
    try:
        for camera, capture in captures.items():
            if not capture.isOpened():
                raise ValueError(f"Cannot open {camera} video")
            size = overlay_size(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                                output_width)
            for method in selected_methods:
                path = out / f"{camera}_{method}.mp4"
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, size)
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot open writer: {path}")
                writers[camera, method] = writer
        for index, frame_number in enumerate(frames):
            for camera, capture in captures.items():
                while next_frame[camera] <= frame_number:
                    if not capture.grab():
                        raise RuntimeError(f"Cannot grab {camera} frame {next_frame[camera]}")
                    next_frame[camera] += 1
                ok, image = capture.retrieve()
                if not ok:
                    raise RuntimeError(f"Cannot decode {camera} frame {frame_number}")
                for method in selected_methods:
                    canvas = draw_overlay(image, observed[camera][index],
                                          evaluations[method]["projected"][camera][index],
                                          valid[camera][index],
                                          f"{camera} | {method} | frame {frame_number}",
                                          output_width)
                    writers[camera, method].write(canvas)
            if (index + 1) % 100 == 0 or index + 1 == len(frames):
                print(f"Rendered {index + 1}/{len(frames)} frames", flush=True)
    finally:
        for capture in captures.values():
            capture.release()
        for writer in writers.values():
            writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joints", type=Path,
                        default=ROOT / "outputs/independent_3d_fit_no_face/cross_camera_joints.npz")
    parser.add_argument("--stereo", type=Path,
                        default=ROOT / "outputs/stereo_pose_2d/stereo_pose_2d.npz")
    parser.add_argument("--recordings", type=Path, default=ROOT / "assets/recordings")
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "outputs/video_camera_calibration")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "outputs/stereo_pose_projection")
    parser.add_argument("--camera2-calibration-width", type=int, default=1214)
    parser.add_argument("--output-width", type=int, default=960)
    parser.add_argument("--render", action="store_true",
                        help="Render both camera overlays for the four 2D pose variants")
    args = parser.parse_args()
    if args.output_width < 2:
        parser.error("--output-width must be at least 2")
    with np.load(args.joints) as data:
        frames = data["frames"].astype(int)
        source, target = data["camera1_xyz"], data["camera2_xyz"]
        observed = {camera: data[f"{camera}_uv"] for camera in CAMERAS}
        mask = data["fit_mask"].astype(bool)
        baseline_r, baseline_t = data["R_12"], data["t_12"]
    if mask[:, :11].any() or np.any(np.diff(frames) <= 0):
        raise ValueError("Expected sorted frames and body-only paired joints")
    with np.load(args.stereo) as data:
        stereo = {method: {"rotation": data[f"{method}_R_12"],
                           "translation_unit": data[f"{method}_t_unit_12"]}
                  for method in ("joints", "features")}
    capture = cv2.VideoCapture(str(args.recordings / "camera2.mov"))
    if not capture.isOpened():
        raise ValueError("Cannot open camera2 recording")
    width2 = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if fps <= 0:
        raise ValueError("Invalid video FPS")
    matrices, distortion = load_camera_matrices(args.calibration,
                                                 args.camera2_calibration_width,
                                                 width2)
    poses = {"baseline_3d": (baseline_r, baseline_t)}
    fitted_scales = {}
    for method, pose in stereo.items():
        rotation, unit = pose["rotation"], pose["translation_unit"]
        poses[f"{method}_R_fixed_t"] = (rotation, baseline_t)
        scale = fit_translation_scale(source, target, mask, rotation, unit)
        fitted_scales[method] = scale
        poses[f"{method}_R_fitted_t"] = (rotation, scale * unit)
    evaluations = {}
    for name, (rotation, translation) in poses.items():
        projected, positive = cross_project(source, target, rotation,
                                            translation, matrices, distortion)
        evaluations[name] = {"projected": projected, "positive": positive}
    # Score exactly the same paired body observations in every method and view.
    valid = {camera: mask.copy() for camera in CAMERAS}
    for camera in CAMERAS:
        valid[camera] &= np.isfinite(observed[camera]).all(2)
        for evaluation in evaluations.values():
            valid[camera] &= evaluation["positive"][camera]
            valid[camera] &= np.isfinite(evaluation["projected"][camera]).all(2)
        if not valid[camera].any():
            raise ValueError(f"No common projectable body joints in {camera}")
    errors = {}
    for name, evaluation in evaluations.items():
        errors[name] = {}
        for camera in CAMERAS:
            value = np.full(mask.shape, np.nan)
            value[valid[camera]] = np.linalg.norm(
                evaluation["projected"][camera][valid[camera]]
                - observed[camera][valid[camera]], axis=1)
            errors[name][camera] = value
    results = {name: summarize(errors[name], valid) for name in poses}
    summary = {"method": "cross projection of independent 3D skeletons with 2D stereo rotations",
               "frames": int(len(frames)), "same_body_joint_mask_for_all_methods": True,
               "joint_observations_per_camera": {camera: int(valid[camera].sum())
                                                 for camera in CAMERAS},
               "fitted_translation_scales_3d_units": fitted_scales,
               "poses": {name: {"R_12": rotation.tolist(),
                                "t_12_3d_units_approx": translation.tolist()}
                         for name, (rotation, translation) in poses.items()},
               "errors": results,
               "interpretation": "fixed_t uses the old 3D translation to isolate the new R. fitted_t uses the 2D translation direction, with its magnitude robustly estimated from all 3D skeleton correspondences; it is not an independent metric stereo baseline. Errors use MediaPipe 2D joints and the same paired body joints for every method. The 3D baseline and translation scale fits use these frames, so scores are in-sample."}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    arrays = {"frames": frames, "evaluation_mask_camera1": valid["camera1"],
              "evaluation_mask_camera2": valid["camera2"]}
    for name, (rotation, translation) in poses.items():
        arrays[f"{name}_R_12"] = rotation
        arrays[f"{name}_t_12"] = translation
        for camera in CAMERAS:
            arrays[f"{name}_{camera}_projected"] = evaluations[name]["projected"][camera]
            arrays[f"{name}_{camera}_error_px"] = errors[name][camera]
    np.savez_compressed(args.out / "projection_comparison.npz", **arrays)
    plot_groups = {
        "error_over_time.png": ("3D baseline and 2D poses with fitted translation scale",
                                ["baseline_3d", "joints_R_fitted_t", "features_R_fitted_t"]),
        "error_over_time_fixed_t.png": ("New 2D rotations with the old 3D translation held fixed",
                                        ["baseline_3d", "joints_R_fixed_t", "features_R_fixed_t"]),
    }
    colors = {"baseline_3d": "#374151", "joints_R_fixed_t": "#2563eb",
              "features_R_fixed_t": "#ea580c", "joints_R_fitted_t": "#2563eb",
              "features_R_fitted_t": "#ea580c"}
    for filename, (title, names) in plot_groups.items():
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, sharey=True)
        for axis, camera in zip(axes, CAMERAS):
            for name in names:
                axis.plot(frames / fps, frame_rms(errors[name][camera]),
                          label=name, color=colors[name], linewidth=1.1)
            axis.set_ylabel(f"{camera} body RMS (px)")
            axis.grid(alpha=.3)
            axis.legend(fontsize=9)
        axes[-1].set_xlabel("Time (s)")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(args.out / filename, dpi=160)
        plt.close(fig)
    print(json.dumps({name: {camera: round(results[name][camera]["rms_px"], 3)
                             for camera in CAMERAS} for name in results}, indent=2), flush=True)
    if args.render:
        selected_methods = [name for name in poses if name != "baseline_3d"]
        render_videos(args.recordings, args.out, frames, fps, observed,
                      evaluations, valid, args.output_width, selected_methods)
    print(f"Saved cross-projection comparison in {args.out}", flush=True)


if __name__ == "__main__":
    main()
