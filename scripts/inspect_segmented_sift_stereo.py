"""Fit stereo R from SIFT matches restricted to segmented people in 10 frames.

For each synchronized frame index, MediaPipe segments the person independently
in both views. SIFT detects/describes only inside those masks. Mutual k=2 ratio
matching supplies same-frame pixel correspondences; essential-matrix RANSAC fits
one camera-1-to-camera-2 rotation from the pooled 10-frame matches.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from camera_calibration import load_intrinsics  # noqa: E402
from mediapipe_pose import initialize_pose_model_new  # noqa: E402
from rigid_registration import fit_rigid_ransac, rotation_angle_deg  # noqa: E402
from estimate_stereo_pose_2d import fit_essential_pose, knn_ratio_matches  # noqa: E402
from evaluate_stereo_pose_projection import cross_project, fit_translation_scale  # noqa: E402

CAMERAS = ("camera1", "camera2")


def read_frame(capture: cv2.VideoCapture, index: int) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, image = capture.read()
    if not ok:
        raise RuntimeError(f"Could not decode synchronized frame {index}")
    return image


def chest_text_region(landmarks, person_mask: np.ndarray) -> np.ndarray:
    """Approximate the printed upper-chest band from shoulders and hips.

    The region spans 16%–52% of shoulder-to-hip distance and extends 22% of
    shoulder width past each side. It is intersected with the person mask.
    The polygon deliberately removes the entire printed band, not individual
    letter pixels, so SIFT cannot use text edges adjacent to a masked letter.
    """
    height, width = person_mask.shape
    shoulder_a = np.array([landmarks[11].x * width, landmarks[11].y * height])
    shoulder_b = np.array([landmarks[12].x * width, landmarks[12].y * height])
    hip_a = np.array([landmarks[23].x * width, landmarks[23].y * height])
    hip_b = np.array([landmarks[24].x * width, landmarks[24].y * height])
    if not np.isfinite(np.stack((shoulder_a, shoulder_b, hip_a, hip_b))).all():
        raise ValueError("Invalid shoulder/hip landmarks for chest masking")
    top_a = .84 * shoulder_a + .16 * hip_a
    top_b = .84 * shoulder_b + .16 * hip_b
    bottom_a = .48 * shoulder_a + .52 * hip_a
    bottom_b = .48 * shoulder_b + .52 * hip_b

    def extend(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        delta = second - first
        return first - .22 * delta, second + .22 * delta

    top_a, top_b = extend(top_a, top_b)
    bottom_a, bottom_b = extend(bottom_a, bottom_b)
    polygon = np.rint(np.stack((top_a, top_b, bottom_b, bottom_a))).astype(np.int32)
    excluded = np.zeros_like(person_mask)
    cv2.fillConvexPoly(excluded, polygon, 255)
    return cv2.bitwise_and(excluded, person_mask)


def segment_person(image: np.ndarray, landmarker, *, inference_width: int,
                   feature_width: int, confidence: float,
                   exclude_chest_text: bool) -> tuple[np.ndarray, np.ndarray,
                                                      np.ndarray, float]:
    """Return resized BGR image, SIFT person mask, chest exclusion, and scale.

    Input image is native (H,W,3). Output image/masks are (h,w,3)/(h,w), with
    ``scale = w/W``. Mask values are 0 or 255 after thresholding probabilities.
    """
    native_width = image.shape[1]
    scale = min(1., feature_width / native_width)
    feature_size = (int(round(image.shape[1] * scale)),
                    int(round(image.shape[0] * scale)))
    inference_scale = min(1., inference_width / native_width)
    inference_size = (int(round(image.shape[1] * inference_scale)),
                      int(round(image.shape[0] * inference_scale)))
    small = cv2.resize(image, inference_size, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.pose_landmarks or not result.segmentation_masks:
        raise ValueError("MediaPipe did not segment a person in this frame")
    probability = result.segmentation_masks[0].numpy_view()
    probability = cv2.resize(probability, feature_size, interpolation=cv2.INTER_LINEAR)
    mask = (probability >= confidence).astype(np.uint8) * 255
    chest = (chest_text_region(result.pose_landmarks[0], mask)
             if exclude_chest_text else np.zeros_like(mask))
    mask[chest > 0] = 0
    # Keep feature centers away from the uncertain person/background boundary.
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    feature_image = cv2.resize(image, feature_size, interpolation=cv2.INTER_AREA)
    return feature_image, mask, chest, scale


def draw_frame_matches(images: dict, masks: dict, pairs: dict,
                       inliers: np.ndarray, frame: int, scales: dict,
                       out: Path) -> dict:
    """Draw all masked SIFT matches for one frame; green=inlier, red=outlier."""
    views = []
    for camera in CAMERAS:
        image = images[camera]
        mask = masks[camera] > 0
        dim = np.rint(image.astype(np.float32) * .18).astype(np.uint8)
        dim[mask] = image[mask]
        views.append(dim)
    height = max(view.shape[0] for view in views)
    canvas = np.zeros((height, sum(view.shape[1] for view in views), 3), np.uint8)
    canvas[:views[0].shape[0], :views[0].shape[1]] = views[0]
    canvas[:views[1].shape[0], views[0].shape[1]:] = views[1]
    selected = np.flatnonzero(pairs["frame"] == frame)
    for index in selected:
        first = tuple(np.rint(pairs["camera1"][index] * scales["camera1"]).astype(int))
        second_xy = np.rint(pairs["camera2"][index] * scales["camera2"]).astype(int)
        second = (int(second_xy[0] + views[0].shape[1]), int(second_xy[1]))
        color = (40, 210, 40) if inliers[index] else (40, 40, 230)
        cv2.line(canvas, first, second, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, first, 3, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, second, 3, color, 1, cv2.LINE_AA)
    kept = int(inliers[selected].sum())
    label = f"Frame {frame} | body SIFT {kept}/{len(selected)} inliers | green=inlier red=outlier"
    cv2.rectangle(canvas, (0, 0), (min(len(label) * 11, canvas.shape[1]), 36), (0, 0, 0), -1)
    cv2.putText(canvas, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .65,
                (255, 255, 255), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(out), canvas):
        raise RuntimeError(f"Could not save {out}")
    return {"frame": frame, "matches": int(len(selected)), "inliers": kept,
            "outliers": int(len(selected) - kept), "preview": str(out)}


def save_location_plot(pairs: dict, inliers: np.ndarray, masks: dict,
                       scales: dict, out: Path) -> dict:
    """Count inlier match locations within a 3x3 grid of each person bounding box."""
    counts = {camera: np.zeros((3, 3), int) for camera in CAMERAS}
    for index in np.flatnonzero(inliers):
        frame = int(pairs["frame"][index])
        for camera in CAMERAS:
            y, x = np.nonzero(masks[frame][camera])
            if not len(x):
                continue
            point = pairs[camera][index] * scales[frame][camera]
            column = np.clip(int(3 * (point[0] - x.min()) / max(1, x.max() - x.min())), 0, 2)
            row = np.clip(int(3 * (point[1] - y.min()) / max(1, y.max() - y.min())), 0, 2)
            counts[camera][row, column] += 1
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axis, camera in zip(axes, CAMERAS):
        values = counts[camera]
        axis.imshow(values, cmap="YlGn", vmin=0)
        for row in range(3):
            for column in range(3):
                axis.text(column, row, str(values[row, column]), ha="center", va="center")
        axis.set(title=f"{camera}: {values.sum()} inlier locations",
                 xlabel="left → right across person", ylabel="top → bottom")
        axis.set_xticks(range(3)); axis.set_yticks(range(3))
    fig.suptitle("Body SIFT inlier coverage relative to each segmented person")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return {camera: counts[camera].tolist() for camera in CAMERAS}


def compare_projection(cache_path: Path, frames: np.ndarray, body_fit: dict,
                       scene_fit: dict, matrices: dict, distortion: dict,
                       out: Path) -> dict:
    """Score three rotations on identical 10-frame 3D/2D body observations.

    Protocol ``method_pose`` uses each stereo t direction with its metric
    magnitude fitted from these same 3D joints, and the 3D fit's own t.
    Protocol ``common_t_rule`` fits the coordinate-wise median 3D translation
    separately for each fixed R; its translation *estimator* is identical.
    Both protocols use one shared positive-depth, finite-joint pixel mask.
    """
    with np.load(cache_path) as data:
        source = data["camera1_camera_xyz"][frames]  # (10, 33, 3)
        target = data["camera2_camera_xyz"][frames]  # (10, 33, 3)
        fit_mask = data["fit_mask"][frames].astype(bool)  # (10, 33)
        observed = {camera: data[f"{camera}_uv"][frames] for camera in CAMERAS}
        fps = float(data["fps"])
    three_d = fit_rigid_ransac(source[fit_mask], target[fit_mask],
                               threshold_m=.15, iterations=2000)
    np.save(out / "skeleton_3d_R_12.npy", three_d["rotation"])
    np.save(out / "skeleton_3d_t_12_m.npy", three_d["translation"])
    fitted = {"person_sift": body_fit, "whole_scene_sift": scene_fit}
    rotations = {name: pose["rotation"] for name, pose in fitted.items()}
    rotations["skeleton_3d"] = three_d["rotation"]
    method_t = {name: fit_translation_scale(
        source, target, fit_mask, pose["rotation"], pose["translation_unit"])
        * pose["translation_unit"] for name, pose in fitted.items()}
    method_t["skeleton_3d"] = three_d["translation"]
    common_rule_t = {name: np.median(target[fit_mask] - source[fit_mask] @ R.T, axis=0)
                     for name, R in rotations.items()}
    translations = {"method_pose": method_t, "common_t_rule": common_rule_t}
    predictions, positive = {}, {}
    for protocol, t_values in translations.items():
        for name, R in rotations.items():
            key = (protocol, name)
            predictions[key], positive[key] = cross_project(
                source, target, R, t_values[name], matrices, distortion)
    common = fit_mask.copy()
    for key in predictions:
        for camera in CAMERAS:
            common &= positive[key][camera]
            common &= np.isfinite(predictions[key][camera]).all(axis=2)
            common &= np.isfinite(observed[camera]).all(axis=2)
    if not common.any():
        raise ValueError("No common positive-depth body joints to score")
    rows = []
    scores = {}
    for protocol, t_values in translations.items():
        scores[protocol] = {}
        for name, R in rotations.items():
            pixel_errors = {camera: np.linalg.norm(
                predictions[(protocol, name)][camera] - observed[camera], axis=2)
                for camera in CAMERAS}
            both = np.concatenate([pixel_errors[camera][common] for camera in CAMERAS])
            scores[protocol][name] = {
                "mean_px": float(np.mean(both)),
                "median_px": float(np.median(both)),
                "rms_px": float(np.sqrt(np.mean(both ** 2))),
                "p90_px": float(np.percentile(both, 90)),
                "camera1_mean_px": float(np.mean(pixel_errors["camera1"][common])),
                "camera2_mean_px": float(np.mean(pixel_errors["camera2"][common])),
                "translation_m": t_values[name].tolist(),
            }
            for index, frame in enumerate(frames):
                valid = common[index]
                values = np.concatenate([pixel_errors[camera][index, valid]
                                         for camera in CAMERAS])
                rows.append({"protocol": protocol, "method": name,
                             "frame": int(frame), "time_s": float(frame / fps),
                             "joints": int(valid.sum()), "mean_px": float(values.mean()),
                             "rms_px": float(np.sqrt(np.mean(values ** 2)))})
    with (out / "projection_errors_per_frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    colors = {"person_sift": "#7c3aed", "whole_scene_sift": "#dc2626",
              "skeleton_3d": "#2563eb"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for axis, protocol in zip(axes, translations):
        for name in rotations:
            subset = [row for row in rows if row["protocol"] == protocol
                      and row["method"] == name]
            axis.plot([row["time_s"] for row in subset],
                      [row["mean_px"] for row in subset], marker="o",
                      label=name.replace("_", " "), color=colors[name])
        axis.set_ylabel("Mean pixel error, both cameras")
        axis.set_title(protocol.replace("_", " "), loc="left")
        axis.grid(alpha=.25)
        axis.legend(ncol=3, fontsize=9)
    axes[-1].set_xlabel("Video time (s); exactly the same 10 frames")
    fig.suptitle("Cross-projection of MediaPipe camera-3D skeletons onto 2D joints")
    fig.tight_layout()
    fig.savefig(out / "projection_pixel_error_10_frames.png", dpi=160)
    plt.close(fig)
    return {"frames": frames.tolist(), "common_body_joint_pairs": int(common.sum()),
            "pixel_observations_per_method": int(2 * common.sum()),
            "skeleton_3d_fit_pairs": int(fit_mask.sum()),
            "skeleton_3d_ransac_inliers": int(three_d["inliers"].sum()),
            "skeleton_3d_R_12": three_d["rotation"].tolist(),
            "skeleton_3d_t_12_m": three_d["translation"].tolist(),
            "rotation_differences_deg": {
                "person_sift_vs_whole_scene": rotation_angle_deg(
                    rotations["person_sift"], rotations["whole_scene_sift"]),
                "person_sift_vs_skeleton_3d": rotation_angle_deg(
                    rotations["person_sift"], rotations["skeleton_3d"]),
                "whole_scene_vs_skeleton_3d": rotation_angle_deg(
                    rotations["whole_scene_sift"], rotations["skeleton_3d"]),
            }, "scores": scores,
            "evaluation": "In-sample, same 10 frames and same valid body joints in both camera directions. "
                          "Stereo translation scale and the common translation rule use MediaPipe 3D."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=ROOT / "assets/recordings")
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "outputs/video_camera_calibration")
    parser.add_argument("--full-sift-pairs", type=Path,
                        default=ROOT / "outputs/binned_pose/sift_pairs_stride8.npz")
    parser.add_argument("--reference-transforms", type=Path,
                        default=ROOT / "outputs/binned_pose/analysis/four_pose_comparison/continuous_transforms.npz")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--exclude-chest-text", action="store_true",
                        help="Mask the printed upper-chest band after person segmentation")
    parser.add_argument("--baseline-body-R", type=Path,
                        default=ROOT / "outputs/binned_pose/analysis/body_sift_10_frames/body_sift_R_12.npy")
    parser.add_argument("--pose-cache", type=Path,
                        default=ROOT / "outputs/binned_pose/continuous_pose.npz")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--inference-width", type=int, default=640)
    parser.add_argument("--feature-width", type=int, default=1280)
    parser.add_argument("--mask-confidence", type=float, default=.5)
    parser.add_argument("--knn-ratio", type=float, default=.75)
    parser.add_argument("--max-features", type=int, default=2000)
    parser.add_argument("--max-matches-per-frame", type=int, default=300)
    parser.add_argument("--threshold-px", type=float, default=3.)
    parser.add_argument("--ransac-iters", type=int, default=3000)
    parser.add_argument("--camera2-calibration-width", type=int, default=1214)
    parser.add_argument("--camera2-video-width", type=int, default=3840)
    args = parser.parse_args()
    if (args.frames < 1 or args.inference_width < 16 or args.feature_width < 16
            or not 0 < args.mask_confidence < 1 or not 0 < args.knn_ratio < 1
            or args.max_features < 8 or args.max_matches_per_frame < 8
            or args.threshold_px <= 0 or args.ransac_iters < 1):
        parser.error("Invalid segmentation, SIFT, or RANSAC settings")
    if args.out is None:
        suffix = "body_sift_10_frames_no_chest_text" if args.exclude_chest_text else "body_sift_10_frames"
        args.out = ROOT / "outputs/binned_pose/analysis" / suffix
    with np.load(args.full_sift_pairs) as data:
        available = np.unique(data["frame"])
        raw_pairs = {key: data[key].copy() for key in ("camera1", "camera2", "frame")}
    if len(available) < args.frames:
        raise ValueError(f"Only {len(available)} sampled frames available")
    chosen = available[np.rint(np.linspace(0, len(available) - 1, args.frames)).astype(int)]
    args.out.mkdir(parents=True, exist_ok=True)
    for folder in ("segmented_frames", "person_masks", "matches", "chest_exclusions"):
        (args.out / folder).mkdir(exist_ok=True)
    matrices, distortion = load_intrinsics(
        args.calibration, args.camera2_calibration_width, args.camera2_video_width)
    captures = {camera: cv2.VideoCapture(str(args.recordings / f"{camera}.mov"))
                for camera in CAMERAS}
    if any(not capture.isOpened() for capture in captures.values()):
        raise ValueError("Cannot open both recordings")
    landmarker = initialize_pose_model_new(1, is_video=False,
                                           output_segmentation_masks=True)
    sift = cv2.SIFT_create(nfeatures=args.max_features)
    collected = {"camera1": [], "camera2": [], "frame": [],
                 "descriptor_distance": []}
    masks_by_frame, scales_by_frame, feature_counts = {}, {}, {}
    try:
        for frame in chosen:
            images, masks, chests, scales, keypoints, descriptors = {}, {}, {}, {}, {}, {}
            for camera in CAMERAS:
                native = read_frame(captures[camera], int(frame))
                images[camera], masks[camera], chests[camera], scales[camera] = segment_person(
                    native, landmarker, inference_width=args.inference_width,
                    feature_width=args.feature_width, confidence=args.mask_confidence,
                    exclude_chest_text=args.exclude_chest_text)
                gray = cv2.cvtColor(images[camera], cv2.COLOR_BGR2GRAY)
                keypoints[camera], descriptors[camera] = sift.detectAndCompute(gray, masks[camera])
                cutout = np.zeros_like(images[camera])
                cutout[masks[camera] > 0] = images[camera][masks[camera] > 0]
                cv2.imwrite(str(args.out / "segmented_frames" / f"{camera}_{frame:04d}.png"), cutout)
                cv2.imwrite(str(args.out / "person_masks" / f"{camera}_{frame:04d}.png"), masks[camera])
                if args.exclude_chest_text:
                    cv2.imwrite(str(args.out / "chest_exclusions" / f"{camera}_{frame:04d}.png"),
                                chests[camera])
            matches = sorted(knn_ratio_matches(
                descriptors["camera1"], descriptors["camera2"], args.knn_ratio),
                key=lambda match: match.distance)[:args.max_matches_per_frame]
            for match in matches:
                collected["camera1"].append(np.array(
                    keypoints["camera1"][match.queryIdx].pt) / scales["camera1"])
                collected["camera2"].append(np.array(
                    keypoints["camera2"][match.trainIdx].pt) / scales["camera2"])
                collected["frame"].append(int(frame))
                collected["descriptor_distance"].append(float(match.distance))
            masks_by_frame[int(frame)] = masks
            scales_by_frame[int(frame)] = scales
            feature_counts[int(frame)] = {camera: len(keypoints[camera]) for camera in CAMERAS}
            print(f"Frame {frame}: body SIFT {len(keypoints['camera1'])}/"
                  f"{len(keypoints['camera2'])} keypoints, {len(matches)} matches", flush=True)
    finally:
        landmarker.close()
        for capture in captures.values():
            capture.release()
    pairs = {key: np.asarray(value, dtype=int if key == "frame" else float)
             for key, value in collected.items()}
    if len(pairs["frame"]) < 8:
        raise ValueError("Fewer than eight body SIFT pairs across the 10 frames")
    np.savez_compressed(args.out / "body_sift_pairs.npz", **pairs)
    body = fit_essential_pose(pairs, np.ones(len(pairs["frame"]), bool),
                              matrices, distortion, args.threshold_px, args.ransac_iters)
    np.save(args.out / "body_sift_R_12.npy", body["rotation"])
    np.save(args.out / "body_sift_t_unit_12.npy", body["translation_unit"])
    selected_raw = np.isin(raw_pairs["frame"], chosen)
    reference = fit_essential_pose(raw_pairs, selected_raw, matrices, distortion,
                                   args.threshold_px, args.ransac_iters)
    np.save(args.out / "unmasked_10_frame_R_12.npy", reference["rotation"])
    with np.load(args.reference_transforms) as data:
        full_sift_r = data["sift_R_12_per_frame"][0]
        pooled_3d_r = data["global_3d_R_12_per_frame"][0]
    previews, per_frame = [], []
    for frame in chosen:
        frame = int(frame)
        previews.append(draw_frame_matches(
            {camera: cv2.imread(str(args.out / "segmented_frames" / f"{camera}_{frame:04d}.png"))
             for camera in CAMERAS},
            masks_by_frame[frame], pairs, body["ransac_inlier_mask"], frame,
            scales_by_frame[frame], args.out / "matches" / f"frame_{frame:04d}.png"))
        frame_select = pairs["frame"] == frame
        row = {**previews[-1], **{f"{camera}_keypoints": feature_counts[frame][camera]
                                for camera in CAMERAS},
               "frame_R_vs_body_global_deg": None, "frame_R_12": None}
        if frame_select.sum() >= 8:
            try:
                local = fit_essential_pose(pairs, frame_select, matrices, distortion,
                                           args.threshold_px, args.ransac_iters)
                row["frame_R_vs_body_global_deg"] = rotation_angle_deg(
                    local["rotation"], body["rotation"])
                row["frame_R_12"] = local["rotation"].tolist()
            except ValueError:
                pass
        per_frame.append(row)
    with (args.out / "per_frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[key for key in per_frame[0]
                                                  if key != "frame_R_12"])
        writer.writeheader()
        writer.writerows([{key: value for key, value in row.items()
                           if key != "frame_R_12"} for row in per_frame])
    leave_one_out = []
    for frame in chosen:
        selected = pairs["frame"] != frame
        row = {"excluded_frame": int(frame), "remaining_matches": int(selected.sum()),
               "rotation_change_deg": None, "ransac_inliers": None}
        if selected.sum() >= 8:
            try:
                fitted = fit_essential_pose(pairs, selected, matrices, distortion,
                                             args.threshold_px, args.ransac_iters)
                row["rotation_change_deg"] = rotation_angle_deg(
                    fitted["rotation"], body["rotation"])
                row["ransac_inliers"] = fitted["ransac_inliers"]
            except ValueError:
                pass
        leave_one_out.append(row)
    with (args.out / "leave_one_frame_out.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=leave_one_out[0].keys())
        writer.writeheader()
        writer.writerows(leave_one_out)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    labels = [str(row["frame"]) for row in per_frame]
    angles = [row["frame_R_vs_body_global_deg"] for row in per_frame]
    axes[0].plot(labels, [np.nan if value is None else value for value in angles],
                 marker="o", color="#7c3aed")
    axes[0].set_ylabel("Frame R vs pooled body R (degrees)")
    axes[1].bar(labels, [row["inliers"] for row in per_frame], color="#16a34a",
                label="RANSAC inliers")
    axes[1].bar(labels, [row["outliers"] for row in per_frame],
                bottom=[row["inliers"] for row in per_frame], color="#dc2626",
                label="RANSAC outliers")
    axes[1].set(xlabel="Video frame index", ylabel="Body SIFT matches")
    axes[1].legend()
    for axis in axes:
        axis.grid(axis="y", alpha=.25)
    fig.suptitle("Per-frame body-feature rotation estimates and match counts")
    fig.tight_layout()
    fig.savefig(args.out / "per_frame_rotation.png", dpi=160)
    plt.close(fig)
    coverage = save_location_plot(pairs, body["ransac_inlier_mask"], masks_by_frame,
                                  scales_by_frame, args.out / "inlier_location_grid.png")
    report = {"frames": chosen.tolist(), "chest_text_excluded": args.exclude_chest_text,
              "total_body_matches": int(len(pairs["frame"])),
              "body_ransac_inliers": body["ransac_inliers"],
              "body_positive_depth_inliers": body["positive_depth"],
              "body_R_12": body["rotation"].tolist(),
              "body_t_unit_12": body["translation_unit"].tolist(),
              "unmasked_10_frame_matches": int(selected_raw.sum()),
              "unmasked_10_frame_ransac_inliers": reference["ransac_inliers"],
              "unmasked_10_frame_R_12": reference["rotation"].tolist(),
              "body_vs_unmasked_10_frame_R_deg": rotation_angle_deg(
                  body["rotation"], reference["rotation"]),
              "body_vs_full_sift_R_deg": rotation_angle_deg(
                  body["rotation"], full_sift_r),
              "body_vs_pooled_3d_R_deg": rotation_angle_deg(
                  body["rotation"], pooled_3d_r),
              "coverage_3x3_person_bbox": coverage, "per_frame": per_frame,
              "leave_one_frame_out": leave_one_out,
              "notes": "Body-only 2D correspondences give R and unit t direction, not metric T. "
                       "Frames and matches used to fit R are also inspected here; this is in-sample."}
    if args.exclude_chest_text and args.baseline_body_R.is_file():
        previous_r = np.load(args.baseline_body_R)
        report["no_chest_vs_original_body_R_deg"] = rotation_angle_deg(
            body["rotation"], previous_r)
    report["projection_comparison"] = compare_projection(
        args.pose_cache, chosen, body, reference, matrices, distortion, args.out)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("per_frame", "coverage_3x3_person_bbox")}, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
