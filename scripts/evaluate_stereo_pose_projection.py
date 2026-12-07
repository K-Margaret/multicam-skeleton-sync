"""Cross-project the independent 3D skeletons using 2D stereo rotations.

Compare the original 3D Procrustes/RANSAC pose with each 2D essential-matrix
rotation. Hold the original 3D translation fixed to isolate R, and separately
fit one translation magnitude along each 2D method's unit t direction from
the 3D joints. All methods use the same paired body-joint evaluation mask.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from camera_calibration import load_intrinsics  # noqa: E402
from rigid_registration import fit_rigid_ransac  # noqa: E402
CAMERAS = ("camera1", "camera2")
PRIOR_FITS = {
    "global_3d_icp": "body_only_icp_pnp_no_face/cross_camera_joints_icp.npz",
    "global_3d_icp_scaled": "body_only_scaled_icp_pnp_no_face/cross_camera_joints_icp.npz",
    "gaussian_joint_offsets": "body_only_gaussian_pnp_no_face/body_alignment_joints.npz",
    "body_part_global_ransac_scaled": "body_part_global_ransac_scaled_pnp_no_face/cross_camera_joints.npz",
}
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


def fit_framewise_ransac(source: np.ndarray, target: np.ndarray,
                         mask: np.ndarray, *, threshold_m: float,
                         iterations: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit an independent rigid 3D R,T for each synchronized frame."""
    rotations = np.full((len(source), 3, 3), np.nan)
    translations = np.full((len(source), 3), np.nan)
    inlier_counts = np.zeros(len(source), dtype=int)
    for frame in range(len(source)):
        fitted = fit_rigid_ransac(source[frame, mask[frame]],
                                  target[frame, mask[frame]],
                                  threshold_m=threshold_m, iterations=iterations,
                                  seed=frame)
        rotations[frame] = fitted["rotation"]
        translations[frame] = fitted["translation"]
        inlier_counts[frame] = int(fitted["inliers"].sum())
        if (frame + 1) % 100 == 0 or frame + 1 == len(source):
            print(f"Fitted per-frame R,T {frame + 1}/{len(source)}", flush=True)
    return rotations, translations, inlier_counts


def cross_project_framewise(source: np.ndarray, target: np.ndarray,
                            rotations: np.ndarray, translations: np.ndarray,
                            matrices: dict, distortion: dict) -> tuple[dict, dict]:
    """Project (F, 33, 3) XYZ through per-frame (F, 3, 3)/(F, 3) R,t.

    Output UV and positive-depth masks have shapes (F, 33, 2) and (F, 33)
    for each destination camera. R,t map camera 1 coordinates to camera 2.
    """
    camera2_from_1 = np.einsum("fji,fki->fkj", rotations, source) + translations[:, None, :]
    camera1_from_2 = np.einsum("fij,fki->fkj", rotations,
                                target - translations[:, None, :])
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
    parser.add_argument("--prior-outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--camera2-calibration-width", type=int, default=1214)
    parser.add_argument("--output-width", type=int, default=960)
    parser.add_argument("--framewise-threshold-m", type=float, default=.15)
    parser.add_argument("--framewise-ransac-iters", type=int, default=300)
    parser.add_argument("--render", action="store_true",
                        help="Render both cameras for the four 2D variants and per-frame 3D R,T")
    args = parser.parse_args()
    if args.output_width < 2 or args.framewise_threshold_m <= 0 or args.framewise_ransac_iters < 1:
        parser.error("Invalid output width or per-frame RANSAC settings")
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
    matrices, distortion = load_intrinsics(args.calibration,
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
    framewise_r, framewise_t, framewise_inliers = fit_framewise_ransac(
        source, target, mask, threshold_m=args.framewise_threshold_m,
        iterations=args.framewise_ransac_iters)
    relative_r = framewise_r @ baseline_r.T
    framewise_rotation_difference_deg = np.degrees(np.arccos(np.clip(
        (np.trace(relative_r, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    framewise_translation_difference = np.linalg.norm(framewise_t - baseline_t, axis=1)
    evaluations = {}
    for name, (rotation, translation) in poses.items():
        projected, positive = cross_project(source, target, rotation,
                                            translation, matrices, distortion)
        evaluations[name] = {"projected": projected, "positive": positive}
    framewise_projected, framewise_positive = cross_project_framewise(
        source, target, framewise_r, framewise_t, matrices, distortion)
    evaluations["framewise_3d_ransac"] = {
        "projected": framewise_projected, "positive": framewise_positive}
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
    # Saved earlier methods use the same frame and body-joint mask. Check this
    # explicitly before adding their error curves to a common comparison.
    prior_paths = {}
    for name, relative_path in PRIOR_FITS.items():
        path = args.prior_outputs / relative_path
        if not path.exists():
            print(f"Skipping unavailable prior fit: {path}", flush=True)
            continue
        with np.load(path) as data:
            if not np.array_equal(data["frames"].astype(int), frames):
                raise ValueError(f"Prior fit frame numbers differ: {path}")
            prior_errors = {camera: data[f"{camera}_error_px"].copy()
                            for camera in CAMERAS}
        for camera in CAMERAS:
            if prior_errors[camera].shape != mask.shape:
                raise ValueError(f"Prior fit joint shape differs: {path}")
            if not np.array_equal(np.isfinite(prior_errors[camera]), mask):
                raise ValueError(f"Prior fit body-joint mask differs: {path}, {camera}")
            prior_errors[camera][~valid[camera]] = np.nan
        errors[name] = prior_errors
        prior_paths[name] = str(path)
    results = {name: summarize(method_errors, valid)
               for name, method_errors in errors.items()}
    summary = {"method": "cross projection of independent 3D skeletons with 2D stereo rotations",
               "frames": int(len(frames)), "same_body_joint_mask_for_all_methods": True,
               "joint_observations_per_camera": {camera: int(valid[camera].sum())
                                                 for camera in CAMERAS},
               "fitted_translation_scales_3d_units": fitted_scales,
               "framewise_3d_ransac": {
                   "threshold_m": args.framewise_threshold_m,
                   "iterations_per_frame": args.framewise_ransac_iters,
                   "mean_inliers_per_frame": float(np.mean(framewise_inliers)),
                   "min_inliers_per_frame": int(np.min(framewise_inliers)),
                   "rotation_difference_from_global_median_deg": float(np.median(framewise_rotation_difference_deg)),
                   "rotation_difference_from_global_p90_deg": float(np.percentile(framewise_rotation_difference_deg, 90)),
                   "translation_difference_from_global_median_3d_units": float(np.median(framewise_translation_difference))},
               "prior_fit_files": prior_paths,
               "poses": {name: {"R_12": rotation.tolist(),
                                "t_12_3d_units_approx": translation.tolist()}
                         for name, (rotation, translation) in poses.items()},
               "errors": results,
               "interpretation": "fixed_t uses the old 3D translation to isolate the new R. fitted_t uses the 2D translation direction, with its magnitude robustly estimated from all 3D skeleton correspondences; it is not an independent metric stereo baseline. framewise_3d_ransac fits an independent 3D R,T per frame and is an in-sample, high-flexibility reference. All methods use the same paired MediaPipe body-joint observations. The 3D baseline, per-frame fits and translation scale fits use these frames, so scores are in-sample."}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    arrays = {"frames": frames, "evaluation_mask_camera1": valid["camera1"],
              "evaluation_mask_camera2": valid["camera2"],
              "framewise_3d_ransac_R_12": framewise_r,
              "framewise_3d_ransac_t_12": framewise_t,
              "framewise_3d_ransac_inlier_counts": framewise_inliers,
              "framewise_rotation_difference_from_global_deg": framewise_rotation_difference_deg,
              "framewise_translation_difference_from_global_3d_units": framewise_translation_difference}
    for name, (rotation, translation) in poses.items():
        arrays[f"{name}_R_12"] = rotation
        arrays[f"{name}_t_12"] = translation
        for camera in CAMERAS:
            arrays[f"{name}_{camera}_projected"] = evaluations[name]["projected"][camera]
            arrays[f"{name}_{camera}_error_px"] = errors[name][camera]
    for camera in CAMERAS:
        arrays[f"framewise_3d_ransac_{camera}_projected"] = framewise_projected[camera]
        arrays[f"framewise_3d_ransac_{camera}_error_px"] = errors["framewise_3d_ransac"][camera]
    for name in prior_paths:
        for camera in CAMERAS:
            arrays[f"{name}_{camera}_error_px"] = errors[name][camera]
    np.savez_compressed(args.out / "projection_comparison.npz", **arrays)
    plot_groups = {
        "error_over_time.png": ("Global 2D stereo poses versus per-frame 3D R,T",
                                ["baseline_3d", "joints_R_fitted_t",
                                 "features_R_fitted_t", "framewise_3d_ransac"]),
        "error_over_time_fixed_t.png": ("New 2D rotations with the old 3D translation held fixed",
                                        ["baseline_3d", "joints_R_fixed_t", "features_R_fixed_t"]),
        "error_over_time_other_fits.png": (
            "2D stereo pose versus earlier 3D fitting methods",
            ["baseline_3d", "features_R_fitted_t", *prior_paths]),
    }
    colors = {"baseline_3d": "#374151", "joints_R_fixed_t": "#2563eb",
              "features_R_fixed_t": "#ea580c", "joints_R_fitted_t": "#2563eb",
              "features_R_fitted_t": "#ea580c", "framewise_3d_ransac": "#7c3aed",
              "global_3d_icp": "#059669", "global_3d_icp_scaled": "#0d9488",
              "gaussian_joint_offsets": "#db2777",
              "body_part_global_ransac_scaled": "#d97706"}
    for filename, (title, names) in plot_groups.items():
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, sharey=True)
        for axis, camera in zip(axes, CAMERAS):
            for name in names:
                axis.plot(frames / fps, frame_rms(errors[name][camera]),
                          label=name, color=colors[name], linewidth=1.1)
            axis.set_ylabel(f"{camera} body RMS (px)")
            axis.grid(alpha=.3)
            axis.legend(fontsize=8, ncol=2)
        axes[-1].set_xlabel("Time (s)")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(args.out / filename, dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(frames / fps, framewise_rotation_difference_deg, color="#7c3aed")
    axes[0].set_ylabel("Rotation difference (deg)")
    axes[1].plot(frames / fps, framewise_translation_difference, color="#0d9488")
    axes[1].set_ylabel("Translation difference\n(3D pose units)")
    axes[1].set_xlabel("Time (s)")
    for axis in axes:
        axis.grid(alpha=.3)
    fig.suptitle("Per-frame 3D R,T variation relative to one global 3D pose")
    fig.tight_layout()
    fig.savefig(args.out / "framewise_pose_variation.png", dpi=160)
    plt.close(fig)
    print(json.dumps({name: {camera: round(results[name][camera]["rms_px"], 3)
                             for camera in CAMERAS} for name in results}, indent=2), flush=True)
    if args.render:
        selected_methods = ([name for name in poses if name != "baseline_3d"]
                            + ["framewise_3d_ransac"])
        render_videos(args.recordings, args.out, frames, fps, observed,
                      evaluations, valid, args.output_width, selected_methods)
    print(f"Saved cross-projection comparison in {args.out}", flush=True)


if __name__ == "__main__":
    main()
