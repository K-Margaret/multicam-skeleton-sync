"""Tune body-only 3D joint smoothing and bounded joint corrections.

Uses independent MediaPipe 3D skeletons cached by
project_independent_skeletons.py. Gaussian smoothing reduces framewise joint
jitter; one median 3D offset per joint can correct a persistent camera-view
bias. Parameters are selected on held-out synchronized frames, then RANSAC
and ICP are refit on all frames. Original 2D detections remain the evaluation
target; face joints are excluded from fitting, metrics, and videos.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from rigid_registration import (  # noqa: E402
    estimate_joint_offsets, fit_rigid_icp, fit_rigid_ransac,
    gaussian_smooth_joints, normalize_skeleton_scale_per_frame,
)
from project_independent_skeletons import (  # noqa: E402
    load_intrinsics, project, video_info,
)
from project_independent_skeletons_icp import render_videos, frame_rms  # noqa: E402

CAMERAS = ("camera1", "camera2")


def prepare_clouds(source: np.ndarray, target: np.ndarray, body_mask: np.ndarray,
                   sigma_frames: float, scale_mode: str) -> dict:
    source_smooth = gaussian_smooth_joints(source, sigma_frames)
    target_smooth = gaussian_smooth_joints(target, sigma_frames)
    if scale_mode == "per-frame":
        sizes = normalize_skeleton_scale_per_frame(source_smooth, target_smooth,
                                                   body_mask)
        source_fit = sizes["normalized"]
        scales, centers = sizes["scales"], sizes["centers"]
    else:
        source_fit = source_smooth
        scales = np.ones(len(source))
        centers = np.zeros((len(source), 3))
    return {"source": source_fit, "target": target_smooth,
            "scales": scales, "centers": centers}


def fit_clouds(clouds: dict, body_mask: np.ndarray, train: np.ndarray,
               max_shift_m: float, ransac_iters: int, icp_iters: int) -> dict:
    source, target = clouds["source"], clouds["target"]
    train_mask = body_mask[train]
    first_ransac = fit_rigid_ransac(source[train][train_mask],
                                    target[train][train_mask],
                                    iterations=ransac_iters)
    first_icp = fit_rigid_icp(
        source[train], target[train], train_mask, train_mask,
        initial_rotation=first_ransac["rotation"],
        initial_translation=first_ransac["translation"],
        max_iterations=icp_iters,
    )
    offsets = estimate_joint_offsets(
        source[train], target[train], train_mask,
        first_icp["rotation"], first_icp["translation"], max_shift_m,
    )
    if max_shift_m == 0:
        return {"rotation": first_icp["rotation"],
                "translation": first_icp["translation"],
                "offsets": offsets, "history": first_icp["history"]}
    corrected = source + offsets
    second_ransac = fit_rigid_ransac(corrected[train][train_mask],
                                     target[train][train_mask],
                                     iterations=ransac_iters)
    second_icp = fit_rigid_icp(
        corrected[train], target[train], train_mask, train_mask,
        initial_rotation=second_ransac["rotation"],
        initial_translation=second_ransac["translation"],
        max_iterations=icp_iters,
    )
    return {"rotation": second_icp["rotation"],
            "translation": second_icp["translation"],
            "offsets": offsets, "history": second_icp["history"]}


def project_clouds(clouds: dict, fit: dict, frames_to_evaluate: np.ndarray,
                   body_mask: np.ndarray, observed: dict, matrices: dict,
                   distortion: dict) -> tuple[dict, dict, dict]:
    source = clouds["source"]
    target = clouds["target"]
    scales = clouds["scales"]
    centers = clouds["centers"]
    rotation = fit["rotation"]
    translation = fit["translation"]
    offsets = fit["offsets"]
    shape = observed["camera1"].shape[:2]
    projected = {camera: np.full_like(observed[camera], np.nan) for camera in CAMERAS}
    errors = {camera: np.full(shape, np.nan) for camera in CAMERAS}
    valid = {camera: np.zeros(shape, dtype=bool) for camera in CAMERAS}
    for index in np.flatnonzero(frames_to_evaluate):
        camera2_from_1 = (source[index] + offsets) @ rotation.T + translation
        camera1_from_2_corrected = (target[index] - translation) @ rotation - offsets
        camera1_from_2 = centers[index] + (
            camera1_from_2_corrected - centers[index]
        ) / scales[index]
        for camera, xyz in (("camera1", camera1_from_2),
                            ("camera2", camera2_from_1)):
            pixels = project(xyz, matrices[camera], distortion[camera])
            projected[camera][index] = pixels
            mask = body_mask[index] & np.isfinite(pixels).all(axis=1)
            valid[camera][index] = mask
            errors[camera][index, mask] = np.linalg.norm(
                pixels[mask] - observed[camera][index, mask], axis=1)
    return projected, errors, valid


def rms(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(finite ** 2))) if len(finite) else float("inf")


def load_comparison(path: Path, frames: np.ndarray, body_mask: np.ndarray) -> dict | None:
    if not path.exists():
        return None
    with np.load(path) as data:
        if not np.array_equal(data["frames"], frames):
            raise ValueError(f"Comparison has different frame indices: {path}")
        return {camera: np.where(body_mask, data[f"{camera}_error_px"], np.nan)
                for camera in CAMERAS}


def save_scale_plot(out: Path, frames: np.ndarray, fps: float,
                    raw_ratio: np.ndarray, smoothed_ratio: np.ndarray | None) -> None:
    time_s = frames / fps
    raw_percent = 100 * (raw_ratio - 1)
    fig, axis = plt.subplots(figsize=(11, 4.5))
    axis.plot(time_s, raw_percent, label="Original 3D joints", linewidth=1.1)
    if smoothed_ratio is not None:
        axis.plot(time_s, 100 * (smoothed_ratio - 1),
                  label="After Gaussian smoothing, before size matching",
                  linewidth=1.2)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.axhline(float(np.mean(raw_percent)), color="gray", linestyle="--",
                 linewidth=1, label=f"Original mean: {np.mean(raw_percent):+.2f}%")
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Body size difference: camera 2 vs camera 1 (%)")
    axis.set_title("Framewise 3D skeleton size difference")
    axis.grid(alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(out / "scale_difference_over_time.png", dpi=150)
    plt.close(fig)


def save_error_plot(out: Path, frames: np.ndarray, fps: float,
                    curves: dict[str, dict]) -> None:
    time_s = frames / fps
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for axis, camera in zip(axes, CAMERAS):
        for label, errors in curves.items():
            axis.plot(time_s, frame_rms(errors[camera]), label=label, linewidth=1.1)
        axis.set_ylabel(f"{camera} body RMS (px)")
        axis.grid(alpha=0.3)
        axis.legend()
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Body-only cross-camera reprojection error")
    fig.tight_layout()
    fig.savefig(out / "body_error_over_time.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=PROJECT / "outputs/independent_3d_fit/cross_camera_joints.npz")
    parser.add_argument("--recordings", type=Path, default=PROJECT / "assets/recordings")
    parser.add_argument("--calibration", type=Path,
                        default=PROJECT / "outputs/video_camera_calibration")
    parser.add_argument("--out", type=Path,
                        default=PROJECT / "outputs/body_only_gaussian_alignment")
    parser.add_argument("--baseline-icp", type=Path,
                        default=PROJECT / "outputs/independent_3d_icp/cross_camera_joints_icp.npz")
    parser.add_argument("--baseline-scaled-icp", type=Path,
                        default=PROJECT / "outputs/independent_3d_icp_per_frame_scale/cross_camera_joints_icp.npz")
    parser.add_argument("--sigma-grid", type=float, nargs="+",
                        default=[0, 1, 2, 3, 3.5, 4, 5])
    parser.add_argument("--shift-grid-m", type=float, nargs="+",
                        default=[0, 0.02, 0.03, 0.05])
    parser.add_argument("--scale-modes", nargs="+", choices=("none", "per-frame"),
                        default=["none", "per-frame"])
    parser.add_argument("--holdout-modulo", type=int, default=5,
                        help="Every Nth frame is held out for model selection")
    parser.add_argument("--ransac-iters", type=int, default=700)
    parser.add_argument("--final-ransac-iters", type=int, default=2000)
    parser.add_argument("--icp-iters", type=int, default=30)
    parser.add_argument("--camera2-calibration-width", type=int, default=1214)
    parser.add_argument("--output-width", type=int, default=1280)
    args = parser.parse_args()
    if (args.holdout_modulo < 3 or args.ransac_iters < 1
            or args.final_ransac_iters < 1 or args.icp_iters < 1
            or args.output_width < 2 or any(s < 0 for s in args.sigma_grid)
            or any(s < 0 for s in args.shift_grid_m)):
        parser.error("Invalid sweep, fitting, or output parameters")

    with np.load(args.input) as data:
        frames = data["frames"].astype(int)
        source = data["camera1_xyz"].copy()
        target = data["camera2_xyz"].copy()
        observed = {camera: data[f"{camera}_uv"].copy() for camera in CAMERAS}
        body_mask = data["fit_mask"].copy()
        ransac_errors = {camera: data[f"{camera}_error_px"].copy()
                         for camera in CAMERAS}
    if len(frames) < args.holdout_modulo or np.any(np.diff(frames) <= 0):
        raise ValueError("Need sorted paired frames spanning the holdout split")
    body_mask[:, :11] = False
    if body_mask.sum() < 6:
        raise ValueError("No valid paired body skeletons")
    info = {camera: video_info(args.recordings / f"{camera}.mov") for camera in CAMERAS}
    sizes = {camera: info[camera][1:] for camera in CAMERAS}
    matrices, distortion = load_intrinsics(args.calibration,
                                           args.camera2_calibration_width,
                                           sizes["camera2"][0])
    train = np.arange(len(frames)) % args.holdout_modulo != 0
    validation = ~train
    raw_sizes = normalize_skeleton_scale_per_frame(source, target, body_mask)
    candidates = []
    best = None
    for sigma in args.sigma_grid:
        for mode in args.scale_modes:
            clouds = prepare_clouds(source, target, body_mask, sigma, mode)
            for max_shift in args.shift_grid_m:
                fit = fit_clouds(clouds, body_mask, train, max_shift,
                                 args.ransac_iters, args.icp_iters)
                _, errors, valid = project_clouds(
                    clouds, fit, validation, body_mask, observed, matrices, distortion,
                )
                camera_rms = {camera: rms(errors[camera]) for camera in CAMERAS}
                expected = int(body_mask[validation].sum())
                counts = {camera: int(valid[camera].sum()) for camera in CAMERAS}
                score = float(np.sqrt(np.mean([camera_rms[camera] ** 2
                                               for camera in CAMERAS])))
                if any(counts[camera] < 0.95 * expected for camera in CAMERAS):
                    score = float("inf")
                row = {"sigma_frames": sigma, "scale_mode": mode,
                       "max_joint_shift_m": max_shift,
                       "validation_rms_px": camera_rms,
                       "validation_combined_rms_px": score,
                       "validation_observations": counts}
                candidates.append(row)
                print(f"sigma={sigma:g} scale={mode} shift={max_shift:g} m "
                      f"validation={score:.2f} px", flush=True)
                if best is None or score < best["validation_combined_rms_px"]:
                    best = row
    if best is None or not np.isfinite(best["validation_combined_rms_px"]):
        raise ValueError("No candidate produced enough held-out body projections")

    # Confirm the selected settings on a different interleaved frame split.
    # This is a check on selection stability, not a fully independent dataset.
    second_train = np.arange(len(frames)) % args.holdout_modulo != 2
    second_validation = ~second_train
    second_split = {}
    for label, sigma, mode, shift in (
        ("body_icp_without_correction", 0.0, "none", 0.0),
        ("selected_correction", best["sigma_frames"], best["scale_mode"],
         best["max_joint_shift_m"]),
    ):
        check_clouds = prepare_clouds(source, target, body_mask, sigma, mode)
        check_fit = fit_clouds(check_clouds, body_mask, second_train, shift,
                               args.ransac_iters, args.icp_iters)
        _, check_errors, _ = project_clouds(
            check_clouds, check_fit, second_validation, body_mask,
            observed, matrices, distortion,
        )
        check_rms = {camera: rms(check_errors[camera]) for camera in CAMERAS}
        second_split[label] = {
            "camera_rms_px": check_rms,
            "combined_rms_px": float(np.sqrt(np.mean([
                check_rms[camera] ** 2 for camera in CAMERAS
            ]))),
        }

    clouds = prepare_clouds(source, target, body_mask,
                            best["sigma_frames"], best["scale_mode"])
    fit = fit_clouds(clouds, body_mask, np.ones(len(frames), dtype=bool),
                     best["max_joint_shift_m"], args.final_ransac_iters,
                     args.icp_iters)
    projected, errors, valid = project_clouds(
        clouds, fit, np.ones(len(frames), dtype=bool), body_mask,
        observed, matrices, distortion,
    )
    prior_unscaled = load_comparison(args.baseline_icp, frames, body_mask)
    prior_scaled = load_comparison(args.baseline_scaled_icp, frames, body_mask)
    curves = {"RANSAC": {camera: np.where(body_mask, ransac_errors[camera], np.nan)
                          for camera in CAMERAS}}
    if prior_unscaled is not None:
        curves["ICP"] = prior_unscaled
    if prior_scaled is not None:
        curves["ICP + per-frame scale"] = prior_scaled
    curves["Body Gaussian + offsets"] = errors
    smoothed_sizes = normalize_skeleton_scale_per_frame(
        gaussian_smooth_joints(source, best["sigma_frames"]),
        gaussian_smooth_joints(target, best["sigma_frames"]), body_mask,
    )
    raw_ratio = raw_sizes["scales"]
    summary = {
        "method": "body-only Gaussian temporal smoothing, optional per-frame scale, "
                  "bounded median joint offsets, frame-local ICP",
        "frames_paired": int(len(frames)),
        "train_frames": int(train.sum()),
        "validation_frames": int(validation.sum()),
        "selection_rule": "minimum combined body-only 2D reprojection RMS on every Nth held-out frame",
        "best_parameters": best,
        "second_holdout_split": second_split,
        "all_frame_body_rms_px": {
            label: {camera: rms(values[camera]) for camera in CAMERAS}
            for label, values in curves.items()
        },
        "raw_framewise_scale_camera1_to_camera2": {
            "definition": "centered RMS size of corresponding visible body joints",
            "mean": float(np.mean(raw_ratio)),
            "median": float(np.median(raw_ratio)),
            "standard_deviation": float(np.std(raw_ratio, ddof=1)),
            "mean_signed_difference_percent": float(100 * np.mean(raw_ratio - 1)),
            "mean_absolute_difference_percent": float(100 * np.mean(np.abs(raw_ratio - 1))),
            "minimum": float(raw_ratio.min()),
            "maximum": float(raw_ratio.max()),
        },
        "selected_smoothed_scale_mean": float(np.mean(smoothed_sizes["scales"])),
        "joint_offset_mean_m": float(np.mean(np.linalg.norm(fit["offsets"][11:], axis=1))),
        "joint_offset_max_m": float(np.max(np.linalg.norm(fit["offsets"][11:], axis=1))),
        "icp_iterations_final": len(fit["history"]),
        "rotation_camera1_to_camera2": fit["rotation"].tolist(),
        "translation_camera1_to_camera2_m_approx": fit["translation"].tolist(),
        "candidates": candidates,
        "limitations": "Validation frames share adjacent 3D detections through temporal smoothing. "
                       "Offsets are constant per joint in camera-1 coordinates and cannot fix "
                       "time-varying clothing bias. Errors use MediaPipe 2D detections as reference, "
                       "not independently measured true joint locations.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(args.out / "body_alignment_joints.npz",
                        frames=frames, body_mask=body_mask,
                        camera1_xyz=source, camera2_xyz=target,
                        camera1_xyz_smoothed_and_scaled=clouds["source"],
                        camera2_xyz_smoothed=clouds["target"],
                        camera1_joint_offsets=fit["offsets"],
                        camera1_to_camera2_scale=clouds["scales"],
                        raw_framewise_scale=raw_ratio,
                        camera1_from_camera2_uv=projected["camera1"],
                        camera2_from_camera1_uv=projected["camera2"],
                        camera1_error_px=errors["camera1"],
                        camera2_error_px=errors["camera2"],
                        camera1_valid=valid["camera1"],
                        camera2_valid=valid["camera2"],
                        R_12=fit["rotation"], t_12=fit["translation"])
    save_scale_plot(args.out, frames, info["camera1"][0], raw_ratio,
                    smoothed_sizes["scales"] if best["sigma_frames"] > 0 else None)
    save_error_plot(args.out, frames, info["camera1"][0], curves)
    step = float(np.median(np.diff(frames))) if len(frames) > 1 else 1.0
    label = f"Body Gaussian {best['sigma_frames']:g}f + offsets"
    render_videos(args.recordings, args.out, frames, info["camera1"][0] / step,
                  sizes, observed, projected, valid, args.output_width, label)
    print(json.dumps({key: value for key, value in summary.items() if key != "candidates"},
                     indent=2))


if __name__ == "__main__":
    main()
