"""Three-frame mean 3D skeleton followed by per-frame RANSAC translation."""

import json
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from src.registration.ransac_translation_mode import fit_ransac_translation, per_frame_rms, rms


def mean_three_frames(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average joint positions at t-1, t, t+1 with replicated edge frames.

    Invalid 3D joints are omitted. A joint with no finite sample stays NaN.
    """
    if xyz.ndim != 3 or xyz.shape[1:] != (17, 3) or len(xyz) < 2:
        raise ValueError("Expected at least two frames of (17, 3) joints")
    padded = np.pad(xyz, ((1, 1), (0, 0), (0, 0)), mode="edge")
    triplets = np.stack((padded[:-2], padded[1:-1], padded[2:]), axis=0)
    finite = np.isfinite(triplets).all(axis=-1)
    count = finite.sum(axis=0)
    summed = np.where(finite[..., None], triplets, 0.0).sum(axis=0)
    averaged = np.full_like(xyz, np.nan)
    np.divide(summed, count[..., None], out=averaged, where=count[..., None] > 0)
    return averaged, count


def save_plot(out: Path, fps: float, fit_valid: np.ndarray,
              raw_error1: np.ndarray, raw_error2: np.ndarray,
              mean_error1: np.ndarray, mean_error2: np.ndarray,
              mean_inlier1: np.ndarray, mean_inlier2: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = np.arange(len(fit_valid)) / fps
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    for axis, camera, raw_error, mean_error, mean_inliers in (
        (axes[0], "camera1", raw_error1, mean_error1, mean_inlier1),
        (axes[1], "camera2", raw_error2, mean_error2, mean_inlier2),
    ):
        for values, mask, color, label in (
            (raw_error, fit_valid, "#1768ac", "Raw 3D + RANSAC, all valid"),
            (mean_error, fit_valid, "#df6b16", "3-frame mean 3D + RANSAC, all valid"),
            (mean_error, mean_inliers, "#008b75", "3-frame mean 3D, inliers only"),
        ):
            series = per_frame_rms(values, mask)
            axis.plot(times, series, color=color, linewidth=1.2, alpha=0.9,
                      label=f"{label} (median {np.nanmedian(series):.1f} px)")
        axis.set_title(f"{camera} camera")
        axis.set_ylabel("Reprojection RMS (source pixels)")
        axis.set_ylim(bottom=0)
        axis.set_xlim(times[0], times[-1])
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right")
    axes[-1].set_xlabel("Time from video start (seconds)")
    fig.suptitle("Three-frame averaged 3D joints: translation error over time", fontsize=15)
    fig.savefig(out / "temporal_mean3_error_over_time.png", dpi=170)
    plt.close(fig)


def run_temporal_average_mode(*, recordings: Path, out: Path, fps: float,
                              output_size: tuple[int, int], geometry: dict,
                              camera1_uv: np.ndarray, camera2_uv: np.ndarray,
                              camera1_xyz: np.ndarray, camera2_xyz: np.ndarray,
                              valid: np.ndarray, n_points: int | None,
                              threshold_px: float, n_iters: int,
                              exclude_face: bool, draw_frame: Callable) -> None:
    """Average 3D joints, fit RANSAC translations, plot, and render MP4s."""
    if threshold_px <= 0 or n_iters < 1 or (n_points is not None and n_points < 3):
        raise ValueError("RANSAC threshold/iterations must be positive and n_points >= 3")
    frame_count = len(valid)
    mean1, neighbor_count1 = mean_three_frames(camera1_xyz)
    mean2, neighbor_count2 = mean_three_frames(camera2_xyz)
    fit_valid = valid.copy()
    if exclude_face:
        fit_valid[:, :5] = False
    raw_error1 = np.full((frame_count, 17), np.nan)
    raw_error2 = np.full((frame_count, 17), np.nan)
    mean_error1 = np.full((frame_count, 17), np.nan)
    mean_error2 = np.full((frame_count, 17), np.nan)
    mean_projected1 = np.full_like(camera1_uv, np.nan)
    mean_projected2 = np.full_like(camera2_uv, np.nan)
    mean_inlier1 = np.zeros((frame_count, 17), dtype=bool)
    mean_inlier2 = np.zeros((frame_count, 17), dtype=bool)
    mean_translation1 = np.full((frame_count, 3), np.nan)
    mean_translation2 = np.full((frame_count, 3), np.nan)
    mean_transform1 = np.full((frame_count, 4, 4), np.nan)
    mean_transform2 = np.full((frame_count, 4, 4), np.nan)
    sample_sizes = np.zeros((frame_count, 2), dtype=int)
    refinement_counts = np.zeros((frame_count, 2), dtype=int)
    start = time.monotonic()
    for frame in range(frame_count):
        for camera, column, raw_xyz, smoothed_xyz, uv, K, dist, raw_error, mean_error, projected, inliers, translations, transforms in (
            ("camera1", 0, camera1_xyz, mean1, camera1_uv, geometry["camera1_K"],
             geometry["camera1_dist"], raw_error1, mean_error1, mean_projected1,
             mean_inlier1, mean_translation1, mean_transform1),
            ("camera2", 1, camera2_xyz, mean2, camera2_uv, geometry["camera2_K"],
             geometry["camera2_dist"], raw_error2, mean_error2, mean_projected2,
             mean_inlier2, mean_translation2, mean_transform2),
        ):
            seed = frame * 2 + column
            raw = fit_ransac_translation(
                raw_xyz[frame], uv[frame], fit_valid[frame], K, dist,
                n_points, threshold_px, n_iters, seed,
            )
            smoothed = fit_ransac_translation(
                smoothed_xyz[frame], uv[frame], fit_valid[frame], K, dist,
                n_points, threshold_px, n_iters, seed,
            )
            raw_error[frame] = raw["errors"]
            mean_error[frame] = smoothed["errors"]
            projected[frame] = smoothed["projected"]
            inliers[frame] = smoothed["inliers"]
            translations[frame] = smoothed["translation"]
            transforms[frame] = smoothed["transform"]
            sample_sizes[frame, column] = smoothed["sample_size"]
            refinement_counts[frame, column] = smoothed["refinement_count"]
        if (frame + 1) % 100 == 0 or frame + 1 == frame_count:
            print(f"Temporal RANSAC fitted {frame + 1}/{frame_count} pairs; {time.monotonic() - start:.1f}s", flush=True)

    suffix = "_no_face" if exclude_face else ""
    raw_frame_rms1 = per_frame_rms(raw_error1, fit_valid)
    raw_frame_rms2 = per_frame_rms(raw_error2, fit_valid)
    mean_frame_rms1 = per_frame_rms(mean_error1, fit_valid)
    mean_frame_rms2 = per_frame_rms(mean_error2, fit_valid)
    summary = {
        "mode": "3-frame mean 3D joints followed by RANSAC translation",
        "frames_total": frame_count, "fps": fps,
        "window": "t-1, t, t+1",
        "boundary_policy": "replicate first and last frame",
        "missing_joint_policy": "average finite 3D positions; no valid positions gives NaN",
        "fit_excludes_face": exclude_face,
        "ransac_n_points_requested": n_points,
        "ransac_n_points_default_rule": "max(3, min(6, ceil(valid_joints / 3)))",
        "ransac_threshold_source_px": threshold_px, "ransac_iters": n_iters,
        "average_finite_3d_samples_per_valid_joint": {
            "camera1": float(neighbor_count1[fit_valid].mean()),
            "camera2": float(neighbor_count2[fit_valid].mean()),
        },
        "average_sampled_joints_per_trial": {
            "camera1": float(sample_sizes[:, 0].mean()),
            "camera2": float(sample_sizes[:, 1].mean()),
        },
        "average_refinement_joints_per_frame": {
            "camera1": float(refinement_counts[:, 0].mean()),
            "camera2": float(refinement_counts[:, 1].mean()),
        },
        "raw_ransac_all_valid_rms_px": {
            "camera1": rms(raw_error1, fit_valid), "camera2": rms(raw_error2, fit_valid),
        },
        "temporal_ransac_all_valid_rms_px": {
            "camera1": rms(mean_error1, fit_valid), "camera2": rms(mean_error2, fit_valid),
        },
        "temporal_ransac_inlier_rms_px": {
            "camera1": rms(mean_error1, mean_inlier1),
            "camera2": rms(mean_error2, mean_inlier2),
        },
        "average_temporal_inliers_per_frame": {
            "camera1": float(mean_inlier1.sum(axis=1).mean()),
            "camera2": float(mean_inlier2.sum(axis=1).mean()),
        },
        "frames_temporal_lower_all_valid_error": {
            "camera1": int((mean_frame_rms1 < raw_frame_rms1).sum()),
            "camera2": int((mean_frame_rms2 < raw_frame_rms2).sum()),
        },
        "interpretation": "Temporal averaging can reduce 3D landmark jitter but can blur fast motion. The 3D points were triangulated from the same 2D detections used for fitting, so these are in-sample pixel errors. Compare all-valid RMS for a fair raw-versus-averaged comparison.",
    }
    (out / f"temporal_mean3_summary{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        out / f"temporal_mean3_joints{suffix}.npz",
        camera1_mean_xyz=mean1, camera2_mean_xyz=mean2,
        camera1_neighbor_count=neighbor_count1, camera2_neighbor_count=neighbor_count2,
        camera1_uv=camera1_uv, camera2_uv=camera2_uv,
        camera1_projected=mean_projected1, camera2_projected=mean_projected2,
        camera1_error=mean_error1, camera2_error=mean_error2,
        camera1_raw_ransac_error=raw_error1, camera2_raw_ransac_error=raw_error2,
        camera1_inlier=mean_inlier1, camera2_inlier=mean_inlier2,
        camera1_translation=mean_translation1, camera2_translation=mean_translation2,
        camera1_transform=mean_transform1, camera2_transform=mean_transform2,
        ransac_sample_sizes=sample_sizes, ransac_refinement_counts=refinement_counts,
        valid=fit_valid,
    )
    save_plot(out, fps, fit_valid, raw_error1, raw_error2,
              mean_error1, mean_error2, mean_inlier1, mean_inlier2)
    print(json.dumps({key: summary[key] for key in (
        "average_finite_3d_samples_per_valid_joint",
        "raw_ransac_all_valid_rms_px",
        "temporal_ransac_all_valid_rms_px",
        "temporal_ransac_inlier_rms_px",
    )}, indent=2), flush=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writers = {}
    for camera in ("camera1", "camera2"):
        path = out / f"{camera}_temporal_mean3_ransac{suffix}.mp4"
        writer = cv2.VideoWriter(str(path), fourcc, fps, output_size)
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open MP4 writer: {path}")
        writers[camera] = writer
    captures = {"camera1": cv2.VideoCapture(str(recordings / "camera1.mov")),
                "camera2": cv2.VideoCapture(str(recordings / "camera2.mov"))}
    start = time.monotonic()
    try:
        for frame in range(frame_count):
            for camera, uv, projected, error, inlier in (
                ("camera1", camera1_uv, mean_projected1, mean_error1, mean_inlier1),
                ("camera2", camera2_uv, mean_projected2, mean_error2, mean_inlier2),
            ):
                ok, image = captures[camera].read()
                if not ok:
                    raise RuntimeError(f"Could not read frame {frame} from {camera} video")
                value = rms(error[frame], fit_valid[frame])
                overlay = draw_frame(
                    image, uv[frame], projected[frame], fit_valid[frame],
                    f"{camera} | 3-frame mean + RANSAC", frame, frame_count,
                    value, output_size,
                )
                bottom = output_size[1]
                cv2.rectangle(overlay, (10, bottom - 53), (660, bottom - 10), (20, 20, 20), -1)
                cv2.putText(overlay, "3D mean: t-1, t, t+1   |   Red X: RANSAC outlier",
                            (24, bottom - 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 2, cv2.LINE_AA)
                scale = np.array([output_size[0] / image.shape[1], output_size[1] / image.shape[0]])
                for joint in np.flatnonzero(fit_valid[frame] & ~inlier[frame]):
                    x, y = np.rint(uv[frame, joint] * scale).astype(int)
                    cv2.line(overlay, (x - 6, y - 6), (x + 6, y + 6), (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.line(overlay, (x - 6, y + 6), (x + 6, y - 6), (0, 0, 255), 2, cv2.LINE_AA)
                writers[camera].write(overlay)
            if (frame + 1) % 100 == 0 or frame + 1 == frame_count:
                print(f"Temporal RANSAC rendered {frame + 1}/{frame_count} pairs; {time.monotonic() - start:.1f}s", flush=True)
    finally:
        for capture in captures.values():
            capture.release()
        for writer in writers.values():
            writer.release()
    print(f"Temporal-average outputs complete in {out}", flush=True)
