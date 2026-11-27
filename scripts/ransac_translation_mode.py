"""Per-frame translation-only 3D-to-2D fitting with joint-sampled RANSAC."""

import json
import math
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


def adaptive_sample_size(valid_count: int, requested: int | None) -> int:
    """Use 3–6 points by default, scaling with the available joint count."""
    if valid_count < 3:
        raise ValueError("At least three valid joints are required")
    if requested is not None:
        if requested < 3:
            raise ValueError("--ransac_n_points must be at least 3")
        return min(requested, valid_count)
    return max(3, min(6, math.ceil(valid_count / 3)))


def linear_translation(xyz: np.ndarray, rays: np.ndarray) -> np.ndarray | None:
    """Solve X + T = depth × (x_normalized, y_normalized, 1)."""
    count = len(xyz)
    if count < 3:
        return None
    A = np.zeros((2 * count, 3), dtype=np.float64)
    b = np.empty(2 * count, dtype=np.float64)
    A[0::2, 0] = 1.0
    A[0::2, 2] = -rays[:, 0]
    b[0::2] = rays[:, 0] * xyz[:, 2] - xyz[:, 0]
    A[1::2, 1] = 1.0
    A[1::2, 2] = -rays[:, 1]
    b[1::2] = rays[:, 1] * xyz[:, 2] - xyz[:, 1]
    translation, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    return translation if rank == 3 and np.isfinite(translation).all() else None


def projection_errors(xyz: np.ndarray, uv: np.ndarray, translation: np.ndarray,
                      camera_K: np.ndarray, distortion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    projected, _ = cv2.projectPoints(xyz, np.zeros(3), translation, camera_K, distortion)
    projected = projected.reshape(-1, 2)
    errors = np.linalg.norm(projected - uv, axis=1)
    errors[xyz[:, 2] + translation[2] <= 0] = np.inf
    return projected, errors


def refine_translation(xyz: np.ndarray, uv: np.ndarray, translation: np.ndarray,
                       camera_K: np.ndarray, distortion: np.ndarray) -> np.ndarray:
    """Run six Gauss–Newton steps on fixed-rotation inlier reprojection error."""
    estimate = translation.copy()
    for _ in range(6):
        projected, jacobian = cv2.projectPoints(
            xyz, np.zeros(3), estimate, camera_K, distortion,
        )
        residual = (projected.reshape(-1, 2) - uv).reshape(-1)
        delta = np.linalg.lstsq(jacobian[:, 3:6], -residual, rcond=None)[0]
        if not np.isfinite(delta).all() or np.any(xyz[:, 2] + estimate[2] + delta[2] <= 0):
            break
        estimate += delta
        if np.linalg.norm(delta) < 1e-8:
            break
    return estimate


def fit_ransac_translation(xyz_absolute: np.ndarray, uv: np.ndarray, valid: np.ndarray,
                           camera_K: np.ndarray, distortion: np.ndarray,
                           n_points: int | None, threshold_px: float, n_iters: int,
                           seed: int) -> dict:
    """Fit one 4×4 identity-rotation translation transform for a camera frame."""
    projected_all = np.full((17, 2), np.nan)
    errors_all = np.full(17, np.nan)
    inliers_all = np.zeros(17, dtype=bool)
    result = {
        "translation": np.full(3, np.nan), "transform": np.full((4, 4), np.nan),
        "projected": projected_all, "errors": errors_all,
        "inliers": inliers_all, "sample_size": 0, "refinement_count": 0,
        "fallback": False,
    }
    ids = np.flatnonzero(valid & np.isfinite(xyz_absolute).all(axis=1) & np.isfinite(uv).all(axis=1))
    if len(ids) < 3:
        return result
    sample_size = adaptive_sample_size(len(ids), n_points)
    result["sample_size"] = sample_size
    hips = [joint for joint in (11, 12) if joint in ids]
    center = np.mean(xyz_absolute[hips], axis=0) if hips else np.mean(xyz_absolute[ids], axis=0)
    xyz = xyz_absolute[ids] - center
    pixels = uv[ids]
    rays = cv2.undistortPoints(pixels.reshape(-1, 1, 2), camera_K, distortion).reshape(-1, 2)
    rng = np.random.default_rng(seed)
    best_mask = None
    best_translation = None
    best_score = (-1, -np.inf)
    for _ in range(n_iters):
        sample = rng.choice(len(ids), sample_size, replace=False)
        candidate = linear_translation(xyz[sample], rays[sample])
        if candidate is None or np.any(xyz[sample, 2] + candidate[2] <= 0):
            continue
        _, candidate_errors = projection_errors(xyz, pixels, candidate, camera_K, distortion)
        inliers = candidate_errors <= threshold_px
        count = int(inliers.sum())
        if count < 3:
            continue
        score = (count, -float(np.mean(candidate_errors[inliers] ** 2)))
        if score > best_score:
            best_mask, best_translation, best_score = inliers, candidate, score
    if best_mask is None:
        result["fallback"] = True
        best_mask = np.ones(len(ids), dtype=bool)
        best_translation = linear_translation(xyz, rays)
        if best_translation is None or np.any(xyz[:, 2] + best_translation[2] <= 0):
            return result

    estimate = linear_translation(xyz[best_mask], rays[best_mask])
    result["refinement_count"] = int(best_mask.sum())
    if estimate is None or np.any(xyz[best_mask, 2] + estimate[2] <= 0):
        estimate = best_translation
    estimate = refine_translation(xyz[best_mask], pixels[best_mask], estimate,
                                  camera_K, distortion)
    projected, errors = projection_errors(xyz, pixels, estimate, camera_K, distortion)
    final_inliers = errors <= threshold_px
    if final_inliers.sum() < 3 and not result["fallback"]:
        estimate = best_translation
        projected, errors = projection_errors(xyz, pixels, estimate, camera_K, distortion)
        final_inliers = errors <= threshold_px
    transform = np.eye(4)
    transform[:3, 3] = estimate
    result["translation"] = estimate
    result["transform"] = transform
    result["projected"][ids] = projected
    result["errors"][ids] = errors
    result["inliers"][ids] = final_inliers
    return result


def rms(values: np.ndarray, mask: np.ndarray) -> float | None:
    selected = values[mask & np.isfinite(values)]
    return float(np.sqrt(np.mean(selected ** 2))) if len(selected) else None


def per_frame_rms(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = np.full(len(values), np.nan)
    for index in range(len(values)):
        value = rms(values[index], mask[index])
        if value is not None:
            result[index] = value
    return result


def save_error_figures(out: Path, fps: float, valid: np.ndarray,
                       baseline1: np.ndarray, baseline2: np.ndarray,
                       error1: np.ndarray, error2: np.ndarray,
                       inlier1: np.ndarray, inlier2: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = np.arange(len(valid)) / fps
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    for axis, camera, baseline, error, inliers in (
        (axes[0], "camera1", baseline1, error1, inlier1),
        (axes[1], "camera2", baseline2, error2, inlier2),
    ):
        for values, mask, color, label in (
            (baseline, valid, "#1768ac", "Triangulated baseline, all valid"),
            (error, valid, "#df6b16", "RANSAC translation, all valid"),
            (error, inliers, "#008b75", "RANSAC translation, inliers only"),
        ):
            series = per_frame_rms(values, mask)
            axis.plot(times, series, color=color, linewidth=1.2, alpha=0.88,
                      label=f"{label} (median {np.nanmedian(series):.1f} px)")
        axis.set_title(f"{camera} camera")
        axis.set_ylabel("Reprojection RMS (source pixels)")
        axis.set_ylim(bottom=0)
        axis.set_xlim(times[0], times[-1])
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right")
    axes[-1].set_xlabel("Time from video start (seconds)")
    fig.suptitle("RANSAC translation: pixel error over time", fontsize=15)
    fig.savefig(out / "ransac_translation_error_over_time.png", dpi=170)
    plt.close(fig)

    group_fig, group_axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    for axis, camera, error in ((group_axes[0], "camera1", error1), (group_axes[1], "camera2", error2)):
        for group, color, label in (("face", "#8e44ad", "Face (5)"),
                                    ("body", "#008b75", "Body (12)")):
            selected = valid.copy()
            if group == "face":
                selected[:, 5:] = False
            else:
                selected[:, :5] = False
            if not selected.any():
                axis.plot([], [], color=color, label=f"{label}: excluded from fit")
                continue
            series = per_frame_rms(error, selected)
            axis.plot(times, series, color=color, linewidth=1.2, alpha=0.9,
                      label=f"{label} (median {np.nanmedian(series):.1f} px)")
        axis.set_title(f"{camera} camera")
        axis.set_ylabel("Reprojection RMS (source pixels)")
        axis.set_ylim(bottom=0)
        axis.set_xlim(times[0], times[-1])
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right")
    group_axes[-1].set_xlabel("Time from video start (seconds)")
    group_fig.suptitle("RANSAC translation: face versus body error", fontsize=15)
    group_fig.savefig(out / "ransac_translation_face_vs_body_over_time.png", dpi=170)
    plt.close(group_fig)


def run_ransac_translation(*, recordings: Path, out: Path, fps: float,
                           output_size: tuple[int, int], geometry: dict,
                           camera1_uv: np.ndarray, camera2_uv: np.ndarray,
                           camera1_xyz: np.ndarray, camera2_xyz: np.ndarray,
                           valid: np.ndarray, baseline_error1: np.ndarray,
                           baseline_error2: np.ndarray, n_points: int | None,
                           threshold_px: float, n_iters: int, exclude_face: bool,
                           draw_frame: Callable) -> None:
    """Fit, save, plot, and render the additional RANSAC translation mode."""
    if threshold_px <= 0 or n_iters < 1 or (n_points is not None and n_points < 3):
        raise ValueError("RANSAC threshold/iterations must be positive and n_points >= 3")
    frame_count = len(valid)
    fit_valid = valid.copy()
    if exclude_face:
        fit_valid[:, :5] = False
    projected1 = np.full_like(camera1_uv, np.nan)
    projected2 = np.full_like(camera2_uv, np.nan)
    error1 = np.full((frame_count, 17), np.nan)
    error2 = np.full((frame_count, 17), np.nan)
    inlier1 = np.zeros((frame_count, 17), dtype=bool)
    inlier2 = np.zeros((frame_count, 17), dtype=bool)
    translation1 = np.full((frame_count, 3), np.nan)
    translation2 = np.full((frame_count, 3), np.nan)
    transform1 = np.full((frame_count, 4, 4), np.nan)
    transform2 = np.full((frame_count, 4, 4), np.nan)
    sample_sizes = np.zeros((frame_count, 2), dtype=int)
    refinement_counts = np.zeros((frame_count, 2), dtype=int)
    fallback_count = {"camera1": 0, "camera2": 0}
    start = time.monotonic()
    for frame in range(frame_count):
        for camera, xyz, uv, K, dist, projected, error, inlier, translation, transform, column in (
            ("camera1", camera1_xyz, camera1_uv, geometry["camera1_K"], geometry["camera1_dist"],
             projected1, error1, inlier1, translation1, transform1, 0),
            ("camera2", camera2_xyz, camera2_uv, geometry["camera2_K"], geometry["camera2_dist"],
             projected2, error2, inlier2, translation2, transform2, 1),
        ):
            fitted = fit_ransac_translation(
                xyz[frame], uv[frame], fit_valid[frame], K, dist, n_points,
                threshold_px, n_iters, seed=frame * 2 + column,
            )
            projected[frame] = fitted["projected"]
            error[frame] = fitted["errors"]
            inlier[frame] = fitted["inliers"]
            translation[frame] = fitted["translation"]
            transform[frame] = fitted["transform"]
            sample_sizes[frame, column] = fitted["sample_size"]
            refinement_counts[frame, column] = fitted["refinement_count"]
            fallback_count[camera] += int(fitted["fallback"])
        if (frame + 1) % 100 == 0 or frame + 1 == frame_count:
            print(f"RANSAC fitted {frame + 1}/{frame_count} pairs; {time.monotonic() - start:.1f}s", flush=True)

    mode_suffix = "_no_face" if exclude_face else ""
    summary = {
        "mode": "translation-only RANSAC", "frames_total": frame_count, "fps": fps,
        "fit_excludes_face": exclude_face,
        "ransac_n_points_requested": n_points,
        "ransac_n_points_default_rule": "max(3, min(6, ceil(valid_joints / 3)))",
        "sample_size_range": {"camera1": [int(sample_sizes[:, 0].min()), int(sample_sizes[:, 0].max())],
                              "camera2": [int(sample_sizes[:, 1].min()), int(sample_sizes[:, 1].max())]},
        "ransac_threshold_source_px": threshold_px, "ransac_iters": n_iters,
        "fallback_frames": fallback_count,
        "baseline_all_valid_rms_px": {
            "camera1": rms(baseline_error1, fit_valid), "camera2": rms(baseline_error2, fit_valid),
        },
        "ransac_all_valid_rms_px": {"camera1": rms(error1, fit_valid), "camera2": rms(error2, fit_valid)},
        "ransac_inlier_rms_px": {"camera1": rms(error1, inlier1), "camera2": rms(error2, inlier2)},
        "inlier_joint_observations": {"camera1": int(inlier1.sum()), "camera2": int(inlier2.sum())},
        "valid_joint_observations": int(fit_valid.sum()),
        "average_valid_joints_per_frame": float(fit_valid.sum(axis=1).mean()),
        "average_sampled_joints_per_trial": {
            "camera1": float(sample_sizes[:, 0].mean()),
            "camera2": float(sample_sizes[:, 1].mean()),
        },
        "average_refinement_joints_per_frame": {
            "camera1": float(refinement_counts[:, 0].mean()),
            "camera2": float(refinement_counts[:, 1].mean()),
        },
        "average_final_inliers_per_frame": {
            "camera1": float(inlier1.sum(axis=1).mean()),
            "camera2": float(inlier2.sum(axis=1).mean()),
        },
        "final_inlier_fraction_of_valid": {
            "camera1": float(inlier1.sum() / fit_valid.sum()),
            "camera2": float(inlier2.sum() / fit_valid.sum()),
        },
        "interpretation": "The 3D joints were triangulated from these same two 2D videos. The RANSAC fit estimates only camera-frame translation around a hip-centered 3D skeleton, with rotation fixed to identity. Reprojection and inlier errors are in-sample diagnostics, not independent 3D accuracy.",
    }
    (out / f"ransac_translation_summary{mode_suffix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        out / f"ransac_translation_joints{mode_suffix}.npz",
        camera1_uv=camera1_uv, camera2_uv=camera2_uv,
        camera1_projected=projected1, camera2_projected=projected2,
        camera1_error=error1, camera2_error=error2,
        camera1_inlier=inlier1, camera2_inlier=inlier2,
        camera1_translation=translation1, camera2_translation=translation2,
        camera1_transform=transform1, camera2_transform=transform2,
        ransac_sample_sizes=sample_sizes, ransac_refinement_counts=refinement_counts,
        valid=fit_valid,
    )
    save_error_figures(out, fps, fit_valid, baseline_error1, baseline_error2,
                       error1, error2, inlier1, inlier2)
    print(json.dumps({key: summary[key] for key in (
        "baseline_all_valid_rms_px", "ransac_all_valid_rms_px",
        "ransac_inlier_rms_px", "inlier_joint_observations", "sample_size_range",
    )}, indent=2), flush=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writers = {}
    for camera in ("camera1", "camera2"):
        path = out / f"{camera}_ransac_translation{mode_suffix}.mp4"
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
                ("camera1", camera1_uv, projected1, error1, inlier1),
                ("camera2", camera2_uv, projected2, error2, inlier2),
            ):
                ok, image = captures[camera].read()
                if not ok:
                    raise RuntimeError(f"Could not read frame {frame} from {camera} video")
                value = rms(error[frame], fit_valid[frame])
                overlay = draw_frame(
                    image, uv[frame], projected[frame], fit_valid[frame],
                    f"{camera} | RANSAC translation", frame, frame_count,
                    value, output_size,
                )
                bottom = output_size[1]
                cv2.rectangle(overlay, (10, bottom - 53), (400, bottom - 10),
                              (20, 20, 20), -1)
                cv2.putText(overlay, "Red X: RANSAC outlier", (24, bottom - 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
                scale = np.array([output_size[0] / image.shape[1], output_size[1] / image.shape[0]])
                for joint in np.flatnonzero(fit_valid[frame] & ~inlier[frame]):
                    x, y = np.rint(uv[frame, joint] * scale).astype(int)
                    cv2.line(overlay, (x - 6, y - 6), (x + 6, y + 6), (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.line(overlay, (x - 6, y + 6), (x + 6, y - 6), (0, 0, 255), 2, cv2.LINE_AA)
                writers[camera].write(overlay)
            if (frame + 1) % 100 == 0 or frame + 1 == frame_count:
                print(f"RANSAC rendered {frame + 1}/{frame_count} pairs; {time.monotonic() - start:.1f}s", flush=True)
    finally:
        for capture in captures.values():
            capture.release()
        for writer in writers.values():
            writer.release()
    print(f"RANSAC outputs complete in {out}", flush=True)
