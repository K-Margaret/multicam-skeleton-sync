"""Refine independent 3D skeleton alignment with ICP and rerender both videos.

This consumes the joint array saved by project_independent_skeletons.py, so
MediaPipe inference does not have to run again. RANSAC supplies the initial
camera pose; ICP discovers mutual nearest-neighbor 3D point matches within
each synchronized frame and refines one global rigid transform.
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

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from rigid_registration import (  # noqa: E402
    fit_rigid_icp, fit_rigid_ransac, normalize_skeleton_scale_per_frame,
)
from project_independent_skeletons import (  # noqa: E402
    draw_overlay, load_intrinsics, overlay_size, project, video_info,
)

CAMERAS = ("camera1", "camera2")


def render_videos(recordings: Path, out: Path, frames: np.ndarray, fps: float,
                  sizes: dict, observed: dict, projected: dict, valid: dict,
                  output_width: int, method_label: str = "ICP",
                  file_suffix: str = "icp") -> None:
    """Decode both sources in order, avoiding a costly seek on every frame."""
    captures = {camera: cv2.VideoCapture(str(recordings / f"{camera}.mov"))
                for camera in CAMERAS}
    writers = {}
    next_frame = {camera: 0 for camera in CAMERAS}
    try:
        for camera in CAMERAS:
            if not captures[camera].isOpened():
                raise ValueError(f"Cannot open {camera} recording")
            path = out / f"{camera}_from_other_3d_{file_suffix}.mp4"
            writers[camera] = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                overlay_size(*sizes[camera], output_width),
            )
            if not writers[camera].isOpened():
                raise RuntimeError(f"Cannot open video writer: {path}")
        for index, frame_number in enumerate(frames):
            frame_number = int(frame_number)
            for camera in CAMERAS:
                capture = captures[camera]
                while next_frame[camera] <= frame_number:
                    if not capture.grab():
                        raise RuntimeError(f"Cannot grab {camera} frame {next_frame[camera]}")
                    next_frame[camera] += 1
                ok, image = capture.retrieve()
                if not ok:
                    raise RuntimeError(f"Cannot retrieve {camera} frame {frame_number}")
                overlay = draw_overlay(
                    image, observed[camera][index], projected[camera][index],
                    valid[camera][index], f"{camera} | {method_label} frame {frame_number}",
                    output_width,
                )
                writers[camera].write(overlay)
            if (index + 1) % 100 == 0 or index + 1 == len(frames):
                print(f"Rendered {index + 1}/{len(frames)} paired frames", flush=True)
    finally:
        for capture in captures.values():
            capture.release()
        for writer in writers.values():
            writer.release()


def frame_rms(errors: np.ndarray) -> np.ndarray:
    squared = np.where(np.isfinite(errors), errors ** 2, 0.0)
    counts = np.isfinite(errors).sum(axis=1)
    return np.sqrt(np.divide(squared.sum(axis=1), counts,
                             out=np.full(len(errors), np.nan), where=counts > 0))


def save_error_plot(out: Path, frames: np.ndarray, fps: float,
                    baseline: dict, icp: dict, icp_label: str = "ICP",
                    comparison: dict | None = None) -> None:
    time_s = frames / fps
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for axis, camera in zip(axes, CAMERAS):
        axis.plot(time_s, frame_rms(baseline[camera]), label="RANSAC", linewidth=1.2)
        if comparison is not None:
            axis.plot(time_s, frame_rms(comparison[camera]),
                      label="ICP without scale", linewidth=1.2)
        axis.plot(time_s, frame_rms(icp[camera]), label=icp_label, linewidth=1.2)
        axis.set_ylabel(f"{camera} RMS (px)")
        axis.grid(alpha=0.3)
        axis.legend()
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Cross-camera skeleton reprojection error")
    fig.tight_layout()
    fig.savefig(out / "error_over_time.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=PROJECT / "outputs/independent_3d_fit/cross_camera_joints.npz")
    parser.add_argument("--recordings", type=Path, default=PROJECT / "assets/recordings")
    parser.add_argument("--calibration", type=Path,
                        default=PROJECT / "outputs/video_camera_calibration")
    parser.add_argument("--out", type=Path, default=PROJECT / "outputs/independent_3d_icp")
    parser.add_argument("--camera2-calibration-width", type=int, default=1214)
    parser.add_argument("--output-width", type=int, default=1280)
    parser.add_argument("--max-distance-m", type=float, default=0.2)
    parser.add_argument("--trim-fraction", type=float, default=0.9)
    parser.add_argument("--icp-iters", type=int, default=50)
    parser.add_argument("--include-face-in-fit", action="store_true")
    parser.add_argument("--no-face", action="store_true",
                        help="Exclude face joints 0-10 from error metrics and overlay videos")
    parser.add_argument("--per-frame-scale", action="store_true",
                        help="Scale camera 1's 3D body skeleton about its center in each frame "
                             "to match camera 2's centered RMS body size")
    parser.add_argument("--ransac-threshold-m", type=float, default=0.15,
                        help="RANSAC threshold when refitting the scaled initial transform")
    parser.add_argument("--ransac-iters", type=int, default=2000,
                        help="RANSAC iterations when refitting the scaled initial transform")
    parser.add_argument("--compare-to-icp", type=Path,
                        help="Prior unscaled ICP joint NPZ for a three-way error comparison")
    args = parser.parse_args()
    if args.output_width < 2:
        parser.error("--output-width must be at least 2")
    if args.no_face and args.include_face_in_fit:
        parser.error("--no-face cannot be combined with --include-face-in-fit")

    with np.load(args.input) as data:
        frames = data["frames"].astype(int)
        xyz = {camera: data[f"{camera}_xyz"].copy() for camera in CAMERAS}
        observed = {camera: data[f"{camera}_uv"].copy() for camera in CAMERAS}
        baseline_error = {camera: data[f"{camera}_error_px"].copy() for camera in CAMERAS}
        baseline_valid = {camera: data[f"{camera}_valid"].copy() for camera in CAMERAS}
        fit_mask = (baseline_valid["camera1"] & baseline_valid["camera2"]
                    if args.include_face_in_fit else data["fit_mask"].copy())
        unscaled_rotation = data["R_12"].copy()
        unscaled_translation = data["t_12"].copy()
    if args.no_face:
        for camera in CAMERAS:
            baseline_error[camera][:, :11] = np.nan
    if len(frames) == 0 or np.any(np.diff(frames) <= 0):
        raise ValueError("Input frame indices must be nonempty and strictly increasing")
    if fit_mask.sum() < 6:
        raise ValueError("Fewer than six valid 3D joints for ICP")
    comparison_error = None
    if args.compare_to_icp is not None:
        with np.load(args.compare_to_icp) as prior:
            if not np.array_equal(frames, prior["frames"]):
                raise ValueError("Comparison ICP must contain the same frame indices")
            comparison_error = {
                camera: prior[f"{camera}_error_px"].copy() for camera in CAMERAS
            }
            if args.no_face:
                for camera in CAMERAS:
                    comparison_error[camera][:, :11] = np.nan

    scales = np.ones(len(frames))
    centers = np.zeros((len(frames), 3))
    source_sizes = np.full(len(frames), np.nan)
    target_sizes = np.full(len(frames), np.nan)
    normalized_source = xyz["camera1"].copy()
    initial_rotation, initial_translation = unscaled_rotation, unscaled_translation
    if args.per_frame_scale:
        body_mask = fit_mask.copy()
        body_mask[:, :11] = False
        scale_fit = normalize_skeleton_scale_per_frame(
            xyz["camera1"], xyz["camera2"], body_mask,
        )
        normalized_source = scale_fit["normalized"]
        scales = scale_fit["scales"]
        centers = scale_fit["centers"]
        source_sizes = scale_fit["source_sizes"]
        target_sizes = scale_fit["target_sizes"]
        initial_fit = fit_rigid_ransac(
            normalized_source[fit_mask], xyz["camera2"][fit_mask],
            threshold_m=args.ransac_threshold_m, iterations=args.ransac_iters,
        )
        initial_rotation = initial_fit["rotation"]
        initial_translation = initial_fit["translation"]
        print(f"Per-frame camera1->camera2 body scale: mean={np.mean(scales):.5f}, "
              f"median={np.median(scales):.5f}, range={scales.min():.5f}..{scales.max():.5f}")

    info = {camera: video_info(args.recordings / f"{camera}.mov") for camera in CAMERAS}
    sizes = {camera: info[camera][1:] for camera in CAMERAS}
    matrices, distortion = load_intrinsics(args.calibration,
                                           args.camera2_calibration_width,
                                           sizes["camera2"][0])
    print(f"ICP on {len(frames)} paired frames and {int(fit_mask.sum())} eligible body joints")
    fit = fit_rigid_icp(
        normalized_source, xyz["camera2"], fit_mask, fit_mask,
        initial_rotation=initial_rotation, initial_translation=initial_translation,
        max_distance_m=args.max_distance_m, trim_fraction=args.trim_fraction,
        max_iterations=args.icp_iters,
    )
    rotation, translation = fit["rotation"], fit["translation"]
    common = baseline_valid["camera1"] & baseline_valid["camera2"]
    if args.no_face:
        common[:, :11] = False
    projected = {camera: np.full_like(observed[camera], np.nan) for camera in CAMERAS}
    error = {camera: np.full(common.shape, np.nan) for camera in CAMERAS}
    valid = {camera: np.zeros(common.shape, dtype=bool) for camera in CAMERAS}
    for index in range(len(frames)):
        camera2_from_1 = normalized_source[index] @ rotation.T + translation
        camera1_from_2_normalized = (xyz["camera2"][index] - translation) @ rotation
        camera1_from_2 = centers[index] + (
            camera1_from_2_normalized - centers[index]
        ) / scales[index]
        for camera, transformed in (("camera1", camera1_from_2),
                                    ("camera2", camera2_from_1)):
            projected[camera][index] = project(transformed, matrices[camera],
                                                distortion[camera])
            mask = common[index] & np.isfinite(projected[camera][index]).all(axis=1)
            valid[camera][index] = mask
            error[camera][index, mask] = np.linalg.norm(
                projected[camera][index, mask] - observed[camera][index, mask], axis=1)

    def rms(values):
        finite = values[np.isfinite(values)]
        return float(np.sqrt(np.mean(finite ** 2))) if len(finite) else None

    initial_residual = np.linalg.norm(
        normalized_source @ initial_rotation.T + initial_translation - xyz["camera2"], axis=2)
    icp_residual = np.linalg.norm(
        normalized_source @ rotation.T + translation - xyz["camera2"], axis=2)
    scale_summary = None
    if args.per_frame_scale:
        normalized_sizes = source_sizes * scales
        scale_summary = {
            "reference_camera": "camera2",
            "size_definition": "centered RMS distance of corresponding visible body joints (11-32)",
            "camera1_to_camera2_scale_mean": float(np.mean(scales)),
            "camera1_to_camera2_scale_median": float(np.median(scales)),
            "camera1_to_camera2_scale_std": float(np.std(scales, ddof=1)),
            "mean_signed_size_difference_percent": float(100 * np.mean(scales - 1)),
            "mean_absolute_size_difference_percent": float(100 * np.mean(np.abs(scales - 1))),
            "scale_min": float(scales.min()),
            "scale_max": float(scales.max()),
            "max_relative_size_difference_after_normalization": float(
                np.max(np.abs(normalized_sizes - target_sizes) / target_sizes)
            ),
        }
    summary = {
        "method": ("per-frame centered RMS body-size normalization; frame-local mutual-nearest-neighbor "
                   "trimmed ICP initialized by refitted labeled-joint RANSAC"
                   if args.per_frame_scale else
                   "frame-local mutual-nearest-neighbor trimmed ICP, initialized by labeled-joint RANSAC"),
        "frames_paired": int(len(frames)),
        "face_excluded_from_outputs": args.no_face,
        "icp_iterations": len(fit["history"]),
        "icp_candidate_pairs_final": fit["history"][-1]["candidate_pairs"],
        "icp_used_pairs_final": fit["history"][-1]["used_pairs"],
        "icp_match_rms_m_final": fit["history"][-1]["rms_m"],
        "max_distance_m": args.max_distance_m,
        "trim_fraction": args.trim_fraction,
        "scale_normalization": scale_summary,
        "labeled_3d_rms_m": {
            "ransac": rms(initial_residual[fit_mask]),
            "icp": rms(icp_residual[fit_mask]),
        },
        "cross_reprojection_rms_px": {
            camera: {"ransac": rms(baseline_error[camera]), "icp": rms(error[camera]),
                     **({"icp_without_scale": rms(comparison_error[camera])}
                        if comparison_error is not None else {})}
            for camera in CAMERAS
        },
        "cross_reprojection_observations": {
            camera: int(valid[camera].sum()) for camera in CAMERAS
        },
        "rotation_camera1_to_camera2": rotation.tolist(),
        "translation_camera1_to_camera2_m_approx": translation.tolist(),
        "icp_history": fit["history"],
        "limitations": "ICP finds unlabeled nearest neighbors only within each synchronized frame. "
                       "Nearby or symmetric joints can be mismatched; the RANSAC start uses labeled "
                       "joints. Per-frame size normalization is a diagnostic correction, "
                       "not a physical camera scale calibration. MediaPipe 3D and PnP are approximate.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(args.out / "cross_camera_joints_icp.npz",
                        frames=frames, camera1_xyz=xyz["camera1"],
                        camera1_xyz_normalized=normalized_source,
                        camera2_xyz=xyz["camera2"],
                        camera1_uv=observed["camera1"],
                        camera2_uv=observed["camera2"],
                        camera1_from_camera2_uv=projected["camera1"],
                        camera2_from_camera1_uv=projected["camera2"],
                        camera1_error_px=error["camera1"],
                        camera2_error_px=error["camera2"],
                        camera1_valid=valid["camera1"],
                        camera2_valid=valid["camera2"],
                        fit_mask=fit_mask, R_12=rotation, t_12=translation,
                        R_12_ransac=initial_rotation, t_12_ransac=initial_translation,
                        R_12_unscaled_ransac=unscaled_rotation,
                        t_12_unscaled_ransac=unscaled_translation,
                        scale_factors_camera1_to_camera2=scales,
                        camera1_body_centers=centers,
                        camera1_body_size_before=source_sizes,
                        camera2_body_size=target_sizes,
                        icp_match_rms_m=np.array([item["rms_m"] for item in fit["history"]]))
    label = "ICP + per-frame scale" if args.per_frame_scale else "ICP"
    if args.no_face:
        label = "Body " + label
    save_error_plot(args.out, frames, info["camera1"][0], baseline_error, error,
                    label, comparison_error)
    step = float(np.median(np.diff(frames))) if len(frames) > 1 else 1.0
    render_videos(args.recordings, args.out, frames, info["camera1"][0] / step,
                  sizes, observed, projected, valid, args.output_width, label)
    print(json.dumps({key: value for key, value in summary.items() if key != "icp_history"},
                     indent=2))


if __name__ == "__main__":
    main()
