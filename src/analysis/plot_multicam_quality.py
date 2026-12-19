"""Plot directional cross-camera pixel errors and fusion weights."""

import argparse
import csv
import json
from pathlib import Path
import warnings

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np

from src.pipeline.multicam_config import OUTPUT_ROOT
from src.registration.fit_camera_transforms import MODES


CAMERAS = ("camera1", "camera2", "camera3")
SAMPLES = ("J", "K", "M", "Y", "J-Dance")
PAIRS = (("camera1", "camera2"), ("camera2", "camera1"),
         ("camera1", "camera3"), ("camera3", "camera1"),
         ("camera2", "camera3"), ("camera3", "camera2"))
COLORS = {"camera1_to_camera2": "#2874b2", "camera2_to_camera1": "#82b6dc",
          "camera1_to_camera3": "#238b55", "camera3_to_camera1": "#8aca9f",
          "camera2_to_camera3": "#b76b1e", "camera3_to_camera2": "#e4ad6f",
          "camera2_camera3_mean_to_camera1": "#a13d91",
          "camera1_camera3_mean_to_camera2": "#6d52b5",
          "camera1_camera2_mean_to_camera3": "#d14c50"}


def visual_mode_name(mode: str) -> str:
    """Put dimension and fitting scope before optional conditions."""
    parts = mode.split("_")
    dimension = next((part for part in parts if part in ("2d", "3d")), None)
    scope = next((part for part in parts if part in ("global", "bin", "frame")), None)
    if dimension is None or scope is None:
        raise ValueError(f"Unknown quality plot mode: {mode}")
    conditions = [part for part in parts if part not in (dimension, scope)]
    return "_".join((dimension, scope, *conditions))


def quality_filename(mode: str, suffix: str) -> str:
    return f"{visual_mode_name(mode)}_{suffix}.png"


def load_npz(path: Path) -> dict:
    with np.load(path) as loaded:
        return {key: loaded[key] for key in loaded.files}


def transforms_for_mode(mode: str, sequence: str, root: Path, count: int,
                        source_override: Path | None = None) -> dict:
    global_mode = mode in ("global_3d", "filtered_global_3d", "global_2d",
                           "global_2d_sift")
    source = (root / "transforms/rt.npz" if global_mode else
              root / "samples" / sequence / "local_transforms.npz")
    if source_override is not None:
        source = source_override
    elif global_mode:
        summary_path = root / "samples" / sequence / "fusion_summary.json"
        if summary_path.exists():
            recorded = json.loads(summary_path.read_text()).get(
                "fixed_camera_transform_source")
            if recorded:
                source = Path(recorded)
    loaded = load_npz(source)
    result = {}
    for camera in CAMERAS[1:]:
        rotation = loaded[f"{camera}_{mode}_R"]
        translation = loaded[f"{camera}_{mode}_t"]
        if len(rotation) != count:
            rotation = np.repeat(rotation[:1], count, axis=0)
            translation = np.repeat(translation[:1], count, axis=0)
        result[camera] = (rotation, translation)
    return result


def project_to_camera(aligned_xyz: np.ndarray, camera: str, transforms: dict,
                      matrix: np.ndarray, distortion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project camera-1-coordinate 3D joints into one target camera."""
    if camera == "camera1":
        target_xyz = aligned_xyz
    else:
        rotation, translation = transforms[camera]
        target_xyz = (np.einsum("fij,fkj->fki", rotation, aligned_xyz)
                      + translation[:, None, :])
    valid = np.isfinite(target_xyz).all(2) & (target_xyz[:, :, 2] > 0)
    projected = np.full((*target_xyz.shape[:2], 2), np.nan)
    if valid.any():
        image, _ = cv2.projectPoints(target_xyz[valid].reshape(-1, 1, 3),
                                     np.zeros(3), np.zeros(3), matrix, distortion)
        projected[valid] = image.reshape(-1, 2)
    return projected, valid


def project_direct_pair(source_xyz: np.ndarray, source: str, target: str,
                        pair_transforms: dict, matrix: np.ndarray,
                        distortion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project through a directly fitted pair transform, including its inverse."""
    if source == target:
        raise ValueError("Direct pair projection needs different cameras")
    first, second = sorted((source, target))
    key = f"{first}_to_{second}"
    rotation = np.asarray(pair_transforms[f"{key}_R"], dtype=float)
    translation = np.asarray(pair_transforms[f"{key}_global_t"], dtype=float)
    if source != first:
        rotation = rotation.T
        translation = -rotation @ translation
    target_xyz = np.einsum("ij,fkj->fki", rotation, source_xyz) + translation
    valid = np.isfinite(target_xyz).all(2) & (target_xyz[:, :, 2] > 0)
    projected = np.full((*target_xyz.shape[:2], 2), np.nan)
    if valid.any():
        image, _ = cv2.projectPoints(target_xyz[valid].reshape(-1, 1, 3),
                                     np.zeros(3), np.zeros(3), matrix, distortion)
        projected[valid] = image.reshape(-1, 2)
    return projected, valid


def frame_median(error: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = np.isfinite(error).sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(error, axis=1)
    return median, count


def calculate_errors(pose: dict, fused: dict, transforms: dict,
                     calibration: Path) -> dict:
    frames = fused["frames"]
    if not np.array_equal(frames, pose["frames"]):
        raise ValueError("Pose and fusion frame indices differ")
    matrices = {camera: np.load(calibration / f"{camera}_K.npy") for camera in CAMERAS}
    distortion = {camera: np.load(calibration / f"{camera}_dist.npy") for camera in CAMERAS}
    results = {}
    for source, target in PAIRS:
        key = f"{source}_to_{target}"
        projected, depth_valid = project_to_camera(
            fused[f"{source}_aligned_xyz"], target, transforms,
            matrices[target], distortion[target])
        observed = pose[f"{target}_uv"]
        valid = (depth_valid & (fused[f"{source}_weight"] > 0)
                 & (fused[f"{target}_weight"] > 0)
                 & np.isfinite(observed).all(2) & np.isfinite(projected).all(2))
        valid[:, :11] = False
        error = np.full(valid.shape, np.nan)
        error[valid] = np.linalg.norm(projected[valid] - observed[valid], axis=1)
        median, count = frame_median(error)
        results[key] = {"median_px": median, "joint_count": count,
                        "all_joint_px": error}
    # All arithmetic two-camera means are formed in camera 1 coordinates,
    # then projected into the held-out target camera.
    for first, second, target in (("camera2", "camera3", "camera1"),
                                  ("camera1", "camera3", "camera2"),
                                  ("camera1", "camera2", "camera3")):
        mean_xyz = (fused[f"{first}_aligned_xyz"]
                    + fused[f"{second}_aligned_xyz"]) / 2
        projected, depth_valid = project_to_camera(
            mean_xyz, target, transforms, matrices[target], distortion[target])
        observed = pose[f"{target}_uv"]
        valid = (depth_valid & (fused[f"{first}_weight"] > 0)
                 & (fused[f"{second}_weight"] > 0)
                 & (fused[f"{target}_weight"] > 0)
                 & np.isfinite(observed).all(2) & np.isfinite(projected).all(2))
        valid[:, :11] = False
        error = np.full(valid.shape, np.nan)
        error[valid] = np.linalg.norm(projected[valid] - observed[valid], axis=1)
        median, count = frame_median(error)
        results[f"{first}_{second}_mean_to_{target}"] = {
            "median_px": median, "joint_count": count, "all_joint_px": error}
    return results


def save_error_plot(sequence: str, mode: str, fused: dict, results: dict,
                    plot_path: Path, data_path: Path) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    frames = fused["frames"]
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True,
                             constrained_layout=True)
    labels = {"camera2_camera3_mean_to_camera1": "mean(C2,C3) → C1",
              "camera1_camera3_mean_to_camera2": "mean(C1,C3) → C2",
              "camera1_camera2_mean_to_camera3": "mean(C1,C2) → C3"}
    for source, target in PAIRS:
        labels[f"{source}_to_{target}"] = f"C{source[-1]} → C{target[-1]}"
    panels = (
        ("Camera 1 ↔ Camera 2", ("camera1_to_camera2", "camera2_to_camera1")),
        ("Camera 1 ↔ Camera 3", ("camera1_to_camera3", "camera3_to_camera1")),
        ("Camera 2 ↔ Camera 3", ("camera2_to_camera3", "camera3_to_camera2")),
        ("Two-camera means → held-out camera",
         ("camera2_camera3_mean_to_camera1",
          "camera1_camera3_mean_to_camera2",
          "camera1_camera2_mean_to_camera3")),
    )
    for axis, (panel_title, keys_in_panel) in zip(axes, panels):
        for key in keys_in_panel:
            values = results[key]["median_px"]
            label = labels[key]
            finite = np.isfinite(values)
            if finite.any():
                label += f"  (median {np.median(values[finite]):.0f} px)"
            axis.plot(frames, np.maximum(values, 0.1), color=COLORS[key],
                      linewidth=1.15, label=label)
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5), numticks=12))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_ylabel("Median error (px)")
        axis.set_title(panel_title, loc="left", fontsize=11)
        axis.grid(alpha=.22, which="both")
        axis.legend(ncol=3 if len(keys_in_panel) == 3 else 2,
                    fontsize=9, loc="upper right")
    axes[-1].set_xlabel("Source video frame")
    fig.suptitle(f"{sequence} · {mode} · cross-camera reprojection error (log scale)")
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    keys = list(results)
    with data_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "time_s", *[f"{key}_median_px" for key in keys],
                         *[f"{key}_joint_count" for key in keys]])
        for index, frame in enumerate(frames):
            writer.writerow([int(frame), float(fused["time_s"][index]),
                             *[float(results[key]["median_px"][index]) for key in keys],
                             *[int(results[key]["joint_count"][index]) for key in keys]])


def save_weight_plot(sequence: str, fused: dict, plot_path: Path,
                     data_path: Path) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    weights = np.stack([fused[f"{camera}_weight"][:, 11:] for camera in CAMERAS])
    sums = weights.sum(axis=2)
    total = sums.sum(axis=0)
    share = np.divide(sums, total[None, :], out=np.zeros_like(sums),
                      where=total[None, :] > 0)
    coverage = (weights > 0).mean(axis=2)
    frames = fused["frames"]
    colors = ("#7b61a8", "#e5a84d", "#3ca770")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                                      constrained_layout=True)
    for index, camera in enumerate(CAMERAS):
        top.plot(frames, share[index], color=colors[index], linewidth=1.4,
                 label=f"Camera {index+1}")
        bottom.plot(frames, coverage[index], color=colors[index], linewidth=1.1)
    top.set_ylim(0, 1)
    top.set_ylabel("Share of total fusion weight")
    top.legend(ncol=3, loc="upper right")
    bottom.set_ylim(0, 1.02)
    bottom.set_ylabel("Fraction of 22 body joints used")
    bottom.set_xlabel("Source video frame")
    for axis in (top, bottom):
        axis.grid(alpha=.22)
    fig.suptitle(f"{sequence} · visibility-based fusion weights")
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    with data_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "time_s", *[f"{camera}_share" for camera in CAMERAS],
                         *[f"{camera}_coverage" for camera in CAMERAS]])
        for index, frame in enumerate(frames):
            writer.writerow([int(frame), float(fused["time_s"][index]),
                             *[float(share[c, index]) for c in range(3)],
                             *[float(coverage[c, index]) for c in range(3)]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", nargs="+", default=SAMPLES)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    for sequence in args.samples:
        pose = load_npz(args.root / "poses" / f"{sequence}.npz")
        first_weights = None
        for mode in args.modes:
            fused = load_npz(args.root / "samples" / sequence / mode / "fused.npz")
            if first_weights is None:
                first_weights = {camera: fused[f"{camera}_weight"] for camera in CAMERAS}
                weight_plot = (args.root / "plots/quality" / sequence
                               / "3d_global_all_modes_fusion_weights.png")
                weight_data = args.root / "samples" / sequence / "fusion_weights.csv"
                if not weight_plot.exists() or not weight_data.exists():
                    save_weight_plot(sequence, fused, weight_plot, weight_data)
            elif any(not np.array_equal(first_weights[camera], fused[f"{camera}_weight"])
                     for camera in CAMERAS):
                raise ValueError(f"Fusion weights vary by mode for {sequence}; use mode-specific plots")
            transforms = transforms_for_mode(mode, sequence, args.root, len(fused["frames"]))
            results = calculate_errors(pose, fused, transforms, args.root / "calibration")
            save_error_plot(
                sequence, mode, fused, results,
                args.root / "plots/quality" / sequence
                / quality_filename(mode, "cross_camera_pixel_error"),
                args.root / "samples" / sequence / mode / "cross_camera_pixel_error.csv")
            print(f"Saved {sequence} {mode} pixel errors", flush=True)
    print(json.dumps({"samples": args.samples, "modes": args.modes,
                      "plots_root": str(args.root / "plots")}, indent=2))


if __name__ == "__main__":
    main()
