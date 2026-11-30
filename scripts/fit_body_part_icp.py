"""Compare global ICP with body-part-constrained and piecewise 3D ICP.

Uses independent, body-only MediaPipe camera-coordinate skeletons. Matching is
frame-local and restricted to the same named body part. Shared ICP still fits
one physical camera transform; piecewise ICP fits four transforms and is only
a diagnostic warp. Every fifth paired frame is held out for comparison.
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
    fit_rigid_icp, fit_rigid_ransac, normalize_skeleton_scale_per_frame,
)
from plot_joint_group_errors import GROUPS  # noqa: E402
from project_independent_skeletons import load_intrinsics, project, video_info  # noqa: E402
from project_independent_skeletons_icp import render_videos, frame_rms  # noqa: E402


CAMERAS = ("camera1", "camera2")
PARTS = {name: indices for name, indices in GROUPS["MediaPipe"].items()
         if name != "Face"}


def part_mask(mask: np.ndarray, indices: list[int]) -> np.ndarray:
    selected = np.zeros_like(mask)
    selected[:, indices] = mask[:, indices]
    return selected


def fit_methods(source: np.ndarray, target: np.ndarray, mask: np.ndarray,
                selected_frames: np.ndarray, max_distance_m: float,
                trim_fraction: float, icp_iters: int,
                ransac_iters: int) -> dict:
    initial = fit_rigid_ransac(source[selected_frames][mask[selected_frames]],
                               target[selected_frames][mask[selected_frames]],
                               iterations=ransac_iters)
    initial_kwargs = {"initial_rotation": initial["rotation"],
                      "initial_translation": initial["translation"],
                      "max_distance_m": max_distance_m,
                      "trim_fraction": trim_fraction,
                      "max_iterations": icp_iters}
    result = {"initial": initial}
    for method, groups in (("global_icp", None), ("part_constrained_icp", PARTS)):
        result[method] = fit_rigid_icp(
            source[selected_frames], target[selected_frames],
            mask[selected_frames], mask[selected_frames],
            joint_groups=groups, **initial_kwargs)
        print(f"{method}: {len(result[method]['history'])} iterations, "
              f"{result[method]['history'][-1]['used_pairs']} matched pairs",
              flush=True)
    result["piecewise_icp"] = {}
    for name, indices in PARTS.items():
        local_mask = part_mask(mask, indices)
        result["piecewise_icp"][name] = fit_rigid_icp(
            source[selected_frames], target[selected_frames],
            local_mask[selected_frames], local_mask[selected_frames],
            **initial_kwargs)
        fit = result["piecewise_icp"][name]
        print(f"piecewise {name}: {len(fit['history'])} iterations, "
              f"{fit['history'][-1]['used_pairs']} matched pairs", flush=True)
    return result


def projected_errors(source: np.ndarray, target: np.ndarray, observed: dict,
                     mask: np.ndarray, fit: dict, method: str,
                     scales: np.ndarray, centers: np.ndarray,
                     matrices: dict, distortion: dict) -> dict:
    projected = {camera: np.full_like(observed[camera], np.nan) for camera in CAMERAS}
    errors = {camera: np.full(mask.shape, np.nan) for camera in CAMERAS}
    valid = {camera: np.zeros(mask.shape, dtype=bool) for camera in CAMERAS}
    for frame in range(len(source)):
        toward2 = np.full_like(source[frame], np.nan)
        toward1 = np.full_like(target[frame], np.nan)
        if method == "piecewise_icp":
            members = ((indices, fit["piecewise_icp"][name])
                       for name, indices in PARTS.items())
        else:
            members = ((list(range(11, 33)), fit[method]),)
        for indices, local_fit in members:
            rotation = local_fit["rotation"]
            translation = local_fit["translation"]
            toward2[indices] = source[frame, indices] @ rotation.T + translation
            inverse = (target[frame, indices] - translation) @ rotation
            toward1[indices] = (centers[frame]
                                + (inverse - centers[frame]) / scales[frame])
        for camera, points in (("camera1", toward1), ("camera2", toward2)):
            pixels = project(points, matrices[camera], distortion[camera])
            projected[camera][frame] = pixels
            good = (mask[frame] & np.isfinite(pixels).all(axis=1)
                    & np.isfinite(observed[camera][frame]).all(axis=1))
            valid[camera][frame] = good
            errors[camera][frame, good] = np.linalg.norm(
                pixels[good] - observed[camera][frame, good], axis=1)
    return {"projected": projected, "errors": errors, "valid": valid}


def rms(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(finite ** 2))) if len(finite) else None


def summarize_errors(errors: dict, selected_frames: np.ndarray) -> dict:
    result = {}
    for camera in CAMERAS:
        values = errors[camera][selected_frames]
        result[camera] = {
            "body_rms_px": rms(values),
            "joint_observations": int(np.isfinite(values).sum()),
            "parts": {name: {"rms_px": rms(values[:, indices]),
                              "joint_observations": int(np.isfinite(values[:, indices]).sum())}
                      for name, indices in PARTS.items()},
        }
    return result


def save_error_plot(out: Path, frames: np.ndarray, fps: float,
                    results: dict, validation: np.ndarray) -> None:
    colors = {"global_icp": "#6b7280", "part_constrained_icp": "#2563eb",
              "piecewise_icp": "#dc2626"}
    time_s = frames / fps
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, sharey=True)
    for axis, camera in zip(axes, CAMERAS):
        for method, color in colors.items():
            axis.plot(time_s, frame_rms(results[method]["errors"][camera]),
                      color=color, linewidth=1.1,
                      label=method.replace("_", " "))
        axis.scatter(time_s[validation], np.zeros(int(validation.sum())),
                     color="black", s=3, alpha=0.4, label="held-out frame")
        axis.set_ylabel(f"{camera} body RMS (px)")
        axis.grid(alpha=0.3)
        axis.legend()
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Body-part-restricted 3D ICP cross-camera reprojection error")
    fig.tight_layout()
    fig.savefig(out / "error_over_time.png", dpi=160)
    plt.close(fig)


def save_group_comparison(out: Path, validation_metrics: dict) -> None:
    methods = ("global_icp", "part_constrained_icp", "piecewise_icp")
    colors = ("#6b7280", "#2563eb", "#dc2626")
    names = list(PARTS)
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for axis, camera in zip(axes, CAMERAS):
        for index, (method, color) in enumerate(zip(methods, colors)):
            heights = [validation_metrics[method][camera]["parts"][name]["rms_px"]
                       for name in names]
            axis.bar(x + (index - 1) * 0.25, heights, width=0.24,
                     color=color, label=method.replace("_", " "))
        axis.set_xticks(x, [name.replace("/hand", "") for name in names], rotation=20)
        axis.set_title(camera)
        axis.set_ylabel("Held-out joint reprojection RMS (px)")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    axes[0].legend(fontsize=9)
    fig.suptitle("3D matching within body parts: held-out 2D error")
    fig.tight_layout()
    fig.savefig(out / "heldout_group_error_comparison.png", dpi=160)
    plt.close(fig)


def save_outputs(out: Path, name: str, frames: np.ndarray,
                 source: np.ndarray, target: np.ndarray, observed: dict,
                 result: dict, fitted: dict, scales: np.ndarray,
                 centers: np.ndarray, recordings: Path, fps: float,
                 sizes: dict, output_width: int) -> None:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {"frames": frames,
              "camera1_xyz": source, "camera2_xyz": target,
              "scale_factors_camera1_to_camera2": scales,
              "camera1_body_centers": centers}
    for camera in CAMERAS:
        arrays[f"{camera}_uv"] = observed[camera]
        arrays[f"{camera}_error_px"] = result["errors"][camera]
        arrays[f"{camera}_valid"] = result["valid"][camera]
        arrays[f"{camera}_projected"] = result["projected"][camera]
    if name == "piecewise_icp":
        arrays["part_names"] = np.array(list(PARTS))
        arrays["part_rotations"] = np.stack(
            [fitted["piecewise_icp"][part]["rotation"] for part in PARTS])
        arrays["part_translations"] = np.stack(
            [fitted["piecewise_icp"][part]["translation"] for part in PARTS])
    else:
        arrays["R_12"] = fitted[name]["rotation"]
        arrays["t_12"] = fitted[name]["translation"]
    np.savez_compressed(folder / "cross_camera_joints.npz", **arrays)
    step = float(np.median(np.diff(frames))) if len(frames) > 1 else 1.0
    render_videos(recordings, folder, frames, fps / step, sizes, observed,
                  result["projected"], result["valid"], output_width,
                  method_label=name.replace("_", " "))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=PROJECT / "outputs/independent_3d_fit_no_face/cross_camera_joints.npz")
    parser.add_argument("--recordings", type=Path, default=PROJECT / "assets/recordings")
    parser.add_argument("--calibration", type=Path,
                        default=PROJECT / "outputs/video_camera_calibration")
    parser.add_argument("--out", type=Path,
                        default=PROJECT / "outputs/body_part_icp_pnp_no_face")
    parser.add_argument("--per-frame-scale", action="store_true")
    parser.add_argument("--holdout-modulo", type=int, default=5)
    parser.add_argument("--camera2-calibration-width", type=int, default=1214)
    parser.add_argument("--output-width", type=int, default=1280)
    parser.add_argument("--max-distance-m", type=float, default=0.2)
    parser.add_argument("--trim-fraction", type=float, default=0.9)
    parser.add_argument("--icp-iters", type=int, default=50)
    parser.add_argument("--ransac-iters", type=int, default=2000)
    args = parser.parse_args()
    if (args.holdout_modulo < 3 or args.output_width < 2
            or args.max_distance_m <= 0 or not 0 < args.trim_fraction <= 1
            or args.icp_iters < 1 or args.ransac_iters < 1):
        parser.error("Invalid holdout, ICP, RANSAC, or output parameters")
    with np.load(args.input) as data:
        frames = data["frames"].astype(int)
        source = data["camera1_xyz"].copy()
        target = data["camera2_xyz"].copy()
        observed = {camera: data[f"{camera}_uv"].copy() for camera in CAMERAS}
        mask = data["fit_mask"].copy()
        if "pnp_face_excluded" not in data or not bool(data["pnp_face_excluded"]):
            raise ValueError("Input must be generated with --no-face in the PnP stage")
    if len(frames) < args.holdout_modulo or np.any(np.diff(frames) <= 0):
        raise ValueError("Need sorted frames spanning the holdout split")
    if mask[:, :11].any() or set(j for indices in PARTS.values() for j in indices) != set(range(11, 33)):
        raise ValueError("Body parts must partition joints 11-32; face must be excluded")
    if mask.sum() < 6:
        raise ValueError("No paired body joints")
    info = {camera: video_info(args.recordings / f"{camera}.mov")
            for camera in CAMERAS}
    sizes = {camera: info[camera][1:] for camera in CAMERAS}
    matrices, distortion = load_intrinsics(
        args.calibration, args.camera2_calibration_width, sizes["camera2"][0])
    scales = np.ones(len(frames))
    centers = np.zeros((len(frames), 3))
    if args.per_frame_scale:
        normalized = normalize_skeleton_scale_per_frame(source, target, mask)
        source = normalized["normalized"]
        scales = normalized["scales"]
        centers = normalized["centers"]
    training = np.arange(len(frames)) % args.holdout_modulo != 0
    validation = ~training
    print(f"Fitting on {training.sum()} frames, evaluating on {validation.sum()} held-out frames",
          flush=True)
    train_fit = fit_methods(source, target, mask, training,
                            args.max_distance_m, args.trim_fraction,
                            args.icp_iters, args.ransac_iters)
    train_results = {method: projected_errors(
        source, target, observed, mask, train_fit, method,
        scales, centers, matrices, distortion)
        for method in ("global_icp", "part_constrained_icp", "piecewise_icp")}
    validation_metrics = {method: summarize_errors(result["errors"], validation)
                          for method, result in train_results.items()}
    print("Held-out body RMS (px): " + json.dumps({
        method: {camera: values[camera]["body_rms_px"] for camera in CAMERAS}
        for method, values in validation_metrics.items()}), flush=True)

    print("Refitting all frames for rendered videos", flush=True)
    final_fit = fit_methods(source, target, mask, np.ones(len(frames), dtype=bool),
                            args.max_distance_m, args.trim_fraction,
                            args.icp_iters, args.ransac_iters)
    final_results = {method: projected_errors(
        source, target, observed, mask, final_fit, method,
        scales, centers, matrices, distortion)
        for method in ("global_icp", "part_constrained_icp", "piecewise_icp")}
    final_metrics = {method: summarize_errors(result["errors"],
                                                np.ones(len(frames), dtype=bool))
                     for method, result in final_results.items()}
    summary = {
        "method": "frame-local 3D ICP matching restricted to named body parts",
        "frames": len(frames), "train_frames": int(training.sum()),
        "validation_frames": int(validation.sum()),
        "holdout_rule": f"every {args.holdout_modulo}th frame",
        "pnp_face_excluded": True,
        "per_frame_scale": args.per_frame_scale,
        "body_parts": PARTS,
        "icp_parameters": {"max_distance_m": args.max_distance_m,
                           "trim_fraction": args.trim_fraction,
                           "max_iterations": args.icp_iters},
        "validation_fit_metrics": validation_metrics,
        "all_frame_refit_metrics": final_metrics,
        "shared_rotation_camera1_to_camera2": final_fit["part_constrained_icp"]["rotation"].tolist(),
        "shared_translation_camera1_to_camera2": final_fit["part_constrained_icp"]["translation"].tolist(),
        "piecewise_transforms": {
            name: {"rotation": fit["rotation"].tolist(),
                   "translation": fit["translation"].tolist(),
                   "used_pairs": fit["history"][-1]["used_pairs"]}
            for name, fit in final_fit["piecewise_icp"].items()},
        "interpretation": "Shared grouped ICP yields one camera R,T. Piecewise ICP yields four distinct R,T transforms and is a diagnostic body warp, not a physically coherent camera calibration. Held-out frames are temporally adjacent to training frames; errors use MediaPipe 2D detections rather than anatomical ground truth.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    save_error_plot(args.out, frames, info["camera1"][0], final_results, validation)
    save_group_comparison(args.out, validation_metrics)
    for method in ("part_constrained_icp", "piecewise_icp"):
        save_outputs(args.out, method, frames, source, target, observed,
                     final_results[method], final_fit, scales, centers,
                     args.recordings, info["camera1"][0], sizes,
                     args.output_width)
    print(f"Saved body-part ICP outputs in {args.out}", flush=True)


if __name__ == "__main__":
    main()
