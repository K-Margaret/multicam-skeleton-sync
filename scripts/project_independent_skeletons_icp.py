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
from rigid_registration import fit_rigid_icp  # noqa: E402
from project_independent_skeletons import (  # noqa: E402
    draw_overlay, load_intrinsics, overlay_size, project, video_info,
)

CAMERAS = ("camera1", "camera2")


def render_videos(recordings: Path, out: Path, frames: np.ndarray, fps: float,
                  sizes: dict, observed: dict, projected: dict, valid: dict,
                  output_width: int) -> None:
    """Decode both sources in order, avoiding a costly seek on every frame."""
    captures = {camera: cv2.VideoCapture(str(recordings / f"{camera}.mov"))
                for camera in CAMERAS}
    writers = {}
    next_frame = {camera: 0 for camera in CAMERAS}
    try:
        for camera in CAMERAS:
            if not captures[camera].isOpened():
                raise ValueError(f"Cannot open {camera} recording")
            path = out / f"{camera}_from_other_3d_icp.mp4"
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
                    valid[camera][index], f"{camera} | ICP frame {frame_number}",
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
                    baseline: dict, icp: dict) -> None:
    time_s = frames / fps
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for axis, camera in zip(axes, CAMERAS):
        axis.plot(time_s, frame_rms(baseline[camera]), label="RANSAC", linewidth=1.2)
        axis.plot(time_s, frame_rms(icp[camera]), label="ICP", linewidth=1.2)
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
    args = parser.parse_args()
    if args.output_width < 2:
        parser.error("--output-width must be at least 2")

    with np.load(args.input) as data:
        frames = data["frames"].astype(int)
        xyz = {camera: data[f"{camera}_xyz"].copy() for camera in CAMERAS}
        observed = {camera: data[f"{camera}_uv"].copy() for camera in CAMERAS}
        baseline_error = {camera: data[f"{camera}_error_px"].copy() for camera in CAMERAS}
        baseline_valid = {camera: data[f"{camera}_valid"].copy() for camera in CAMERAS}
        fit_mask = (baseline_valid["camera1"] & baseline_valid["camera2"]
                    if args.include_face_in_fit else data["fit_mask"].copy())
        initial_rotation = data["R_12"].copy()
        initial_translation = data["t_12"].copy()
    if len(frames) == 0 or np.any(np.diff(frames) <= 0):
        raise ValueError("Input frame indices must be nonempty and strictly increasing")
    if fit_mask.sum() < 6:
        raise ValueError("Fewer than six valid 3D joints for ICP")

    info = {camera: video_info(args.recordings / f"{camera}.mov") for camera in CAMERAS}
    sizes = {camera: info[camera][1:] for camera in CAMERAS}
    matrices, distortion = load_intrinsics(args.calibration,
                                           args.camera2_calibration_width,
                                           sizes["camera2"][0])
    print(f"ICP on {len(frames)} paired frames and {int(fit_mask.sum())} eligible body joints")
    fit = fit_rigid_icp(
        xyz["camera1"], xyz["camera2"], fit_mask, fit_mask,
        initial_rotation=initial_rotation, initial_translation=initial_translation,
        max_distance_m=args.max_distance_m, trim_fraction=args.trim_fraction,
        max_iterations=args.icp_iters,
    )
    rotation, translation = fit["rotation"], fit["translation"]
    common = baseline_valid["camera1"] & baseline_valid["camera2"]
    projected = {camera: np.full_like(observed[camera], np.nan) for camera in CAMERAS}
    error = {camera: np.full(common.shape, np.nan) for camera in CAMERAS}
    valid = {camera: np.zeros(common.shape, dtype=bool) for camera in CAMERAS}
    for index in range(len(frames)):
        camera2_from_1 = xyz["camera1"][index] @ rotation.T + translation
        camera1_from_2 = (xyz["camera2"][index] - translation) @ rotation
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
        xyz["camera1"] @ initial_rotation.T + initial_translation - xyz["camera2"], axis=2)
    icp_residual = np.linalg.norm(
        xyz["camera1"] @ rotation.T + translation - xyz["camera2"], axis=2)
    summary = {
        "method": "frame-local mutual-nearest-neighbor trimmed ICP, initialized by labeled-joint RANSAC",
        "frames_paired": int(len(frames)),
        "icp_iterations": len(fit["history"]),
        "icp_candidate_pairs_final": fit["history"][-1]["candidate_pairs"],
        "icp_used_pairs_final": fit["history"][-1]["used_pairs"],
        "icp_match_rms_m_final": fit["history"][-1]["rms_m"],
        "max_distance_m": args.max_distance_m,
        "trim_fraction": args.trim_fraction,
        "labeled_3d_rms_m": {
            "ransac": rms(initial_residual[fit_mask]),
            "icp": rms(icp_residual[fit_mask]),
        },
        "cross_reprojection_rms_px": {
            camera: {"ransac": rms(baseline_error[camera]), "icp": rms(error[camera])}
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
                       "joints. MediaPipe 3D scale and per-camera PnP are approximate.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(args.out / "cross_camera_joints_icp.npz",
                        frames=frames, camera1_xyz=xyz["camera1"],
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
                        icp_match_rms_m=np.array([item["rms_m"] for item in fit["history"]]))
    save_error_plot(args.out, frames, info["camera1"][0], baseline_error, error)
    step = float(np.median(np.diff(frames))) if len(frames) > 1 else 1.0
    render_videos(args.recordings, args.out, frames, info["camera1"][0] / step,
                  sizes, observed, projected, valid, args.output_width)
    print(json.dumps({key: value for key, value in summary.items() if key != "icp_history"},
                     indent=2))


if __name__ == "__main__":
    main()
