"""Estimate one stereo pose from 2D joints and SIFT k-nearest-neighbor matches.

Both routes undistort points with the independently calibrated intrinsics,
fit an essential matrix with RANSAC, and recover camera1-to-camera2 R and
unit-length t. The translation magnitude is not observable from two views.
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
CAMERAS = ("camera1", "camera2")
sys.path.insert(0, str(ROOT / "src"))
from camera_calibration import load_intrinsics  # noqa: E402
from rigid_registration import rotation_angle_deg  # noqa: E402


def normalized_points(points: np.ndarray, matrix: np.ndarray,
                      distortion: np.ndarray) -> np.ndarray:
    """Convert (N, 2) pixels to (N, 2) normalized image coordinates.

    ``matrix`` is K with shape (3, 3); ``distortion`` has D coefficients.
    Returned coordinates are normalized, so their focal length is 1.
    """
    return cv2.undistortPoints(np.asarray(points, np.float64).reshape(-1, 1, 2),
                               matrix, distortion).reshape(-1, 2)


def joint_correspondences(npz_path: Path) -> dict:
    """Flatten paired body detections from (F, 33, 2) to (N, 2) pixels.

    The returned ``frame`` and ``joint`` arrays are (N,), so each pixel pair
    retains its original frame and MediaPipe joint index.
    """
    with np.load(npz_path) as data:
        frames = data["frames"].astype(int)
        one, two = data["camera1_uv"], data["camera2_uv"]
    if one.shape != two.shape or one.ndim != 3 or one.shape[1:] != (33, 2):
        raise ValueError("Expected paired MediaPipe 2D joint arrays [frame, 33, 2]")
    # Pose landmark numbering 11-32 is body only. 2D validity is independent
    # of the estimated 3D points and their previous registration mask.
    valid = np.isfinite(one).all(2) & np.isfinite(two).all(2)
    valid[:, :11] = False
    frame_index, joint_index = np.nonzero(valid)
    return {"camera1": one[valid], "camera2": two[valid],
            "frame": frames[frame_index], "joint": joint_index}


def knn_ratio_matches(descriptors1: np.ndarray | None,
                      descriptors2: np.ndarray | None,
                      ratio: float) -> list[cv2.DMatch]:
    """Match (K1, 128)/(K2, 128) SIFT descriptors with mutual k=2 ratio.

    Either descriptor array may be None when its image has no keypoints.
    The result is a list of M one-to-one OpenCV matches, M <= min(K1, K2).
    """
    if descriptors1 is None or descriptors2 is None or min(len(descriptors1), len(descriptors2)) < 2:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(descriptors1, descriptors2, k=2)
    reverse = matcher.knnMatch(descriptors2, descriptors1, k=2)
    accepted_reverse = {pair[0].queryIdx: pair[0].trainIdx for pair in reverse
                        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance}
    return [pair[0] for pair in forward
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
            and accepted_reverse.get(pair[0].trainIdx) == pair[0].queryIdx]


def feature_correspondences(recordings: Path, *, stride: int, width: int,
                            max_features: int, ratio: float,
                            max_matches_per_frame: int) -> dict:
    """Match SIFT features in synchronized video frames.

    The returned ``camera1`` and ``camera2`` arrays are (N, 2) matched
    native-pixel coordinates; ``frame`` and ``descriptor_distance`` are (N,).
    N is the total number of retained matches across sampled frames.
    """
    captures = {camera: cv2.VideoCapture(str(recordings / f"{camera}.mov"))
                for camera in CAMERAS}
    if any(not capture.isOpened() for capture in captures.values()):
        raise ValueError("Cannot open both recordings")
    sift = cv2.SIFT_create(nfeatures=max_features)
    points1, points2, frame_ids, match_distances = [], [], [], []
    frame_count = int(min(capture.get(cv2.CAP_PROP_FRAME_COUNT)
                          for capture in captures.values()))
    try:
        for frame in range(0, frame_count, stride):
            images = {}
            scales = {}
            for camera, capture in captures.items():
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot decode {camera} frame {frame}")
                scale = min(1., width / image.shape[1])
                gray = cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale,
                                               interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2GRAY)
                images[camera] = gray  # (resized_height, resized_width) uint8
                scales[camera] = scale
            key1, desc1 = sift.detectAndCompute(images["camera1"], None)
            key2, desc2 = sift.detectAndCompute(images["camera2"], None)
            # key*: lists of 2D keypoints; desc*: (keypoint_count, 128) or None.
            matches = sorted(knn_ratio_matches(desc1, desc2, ratio),
                             key=lambda match: match.distance)[:max_matches_per_frame]
            for match in matches:
                # Undo resizing so saved points match the native-pixel K matrices.
                points1.append(np.array(key1[match.queryIdx].pt) / scales["camera1"])
                points2.append(np.array(key2[match.trainIdx].pt) / scales["camera2"])
                frame_ids.append(frame)
                match_distances.append(match.distance)
            print(f"SIFT frame {frame}: {len(matches)} mutual k=2 matches", flush=True)
    finally:
        for capture in captures.values():
            capture.release()
    if len(points1) < 8:
        raise ValueError("Too few feature correspondences for an essential matrix")
    return {"camera1": np.asarray(points1), "camera2": np.asarray(points2),
            "frame": np.asarray(frame_ids), "descriptor_distance": np.asarray(match_distances)}


def fit_essential_pose(pairs: dict, selected: np.ndarray, matrices: dict,
                       distortion: dict, threshold_px: float, max_iters: int) -> dict:
    """Fit one camera-1-to-camera-2 R and unit t from matched image points.

    Inputs:
        pairs["camera1"], pairs["camera2"]: (N, 2) native-pixel matches.
        selected: (N,) bool; M = selected.sum() pairs enter the fit.
        matrices[camera]: (3, 3) intrinsic K; distortion[camera]: (D,).
        threshold_px: scalar RANSAC threshold in pixels; max_iters: scalar.

    Returns a dict with essential (3, 3), rotation (3, 3),
    translation_unit (3,), RANSAC and pose inlier masks (M,), and scalar
    counts/focal_px.
    The unit translation is only a direction; 2D pairs cannot set its scale.
    """
    # Select the pairs entering this fit; OpenCV chooses RANSAC trials internally.
    # Each (M, 2) output represents an undistorted ray (x, y, 1).
    camera1_normalized = normalized_points(
        pairs["camera1"][selected], matrices["camera1"], distortion["camera1"])
    camera2_normalized = normalized_points(
        pairs["camera2"][selected], matrices["camera2"], distortion["camera2"])
    if len(camera1_normalized) < 8:
        raise ValueError("At least eight 2D correspondences are required")

    # focal: scalar pixels. Convert the pixel RANSAC threshold to normalized
    # units because OpenCV sees the already-undistorted normalized points.
    focal = np.mean([matrices[camera][axis, axis]
                     for camera in CAMERAS for axis in (0, 1)])

    # essential: (3, 3) or stacked (3*K, 3);
    # ransac_mask: (M, 1) inlier flags from the 2D epipolar fit.
    essential, ransac_mask = cv2.findEssentialMat(
        camera1_normalized, camera2_normalized,
        focal=1., pp=(0., 0.), method=cv2.RANSAC,
        prob=0.999, threshold=threshold_px / focal, maxIters=max_iters)
    if essential is None:
        raise ValueError("Essential-matrix RANSAC failed")
    # OpenCV may return several 3x3 candidates for minimal five-point samples.
    candidates = essential.reshape(-1, 3, 3)  # (K, 3, 3)
    best_pose = None
    for candidate_E in candidates:
        # rotation: (3, 3); translation: (3, 1) unit direction;
        # cheirality_mask: (M, 1) after positive-depth filtering;
        # positive_depth_count: scalar count of surviving matches.
        positive_depth_count, rotation, translation, cheirality_mask = cv2.recoverPose(
            candidate_E, camera1_normalized, camera2_normalized,
            np.eye(3), mask=ransac_mask.copy())
        if best_pose is None or positive_depth_count > best_pose["positive_depth"]:
            best_pose = {"essential": candidate_E, "rotation": rotation,
                         "translation_unit": translation.ravel(),
                         "ransac_inlier_mask": ransac_mask.ravel() > 0,
                         "ransac_inliers": int(np.count_nonzero(ransac_mask)),
                         "positive_depth": int(positive_depth_count),
                         "pose_inliers": cheirality_mask.ravel() > 0,
                         "focal_px": float(focal)}
    return best_pose


def sampson_errors_px(pairs: dict, pose: dict, matrices: dict,
                      distortion: dict) -> np.ndarray:
    """Return an (N,) approximate symmetric epipolar error in pixels.

    Input pixel pairs are (N, 2). ``pose['essential']`` is (3, 3) and
    ``pose['focal_px']`` is the scalar used to convert normalized residuals
    back to approximately pixel units.
    """
    first = normalized_points(pairs["camera1"], matrices["camera1"],
                              distortion["camera1"])
    second = normalized_points(pairs["camera2"], matrices["camera2"],
                               distortion["camera2"])
    one = np.column_stack((first, np.ones(len(first))))  # (N, 3) homogeneous rays
    two = np.column_stack((second, np.ones(len(second))))  # (N, 3)
    essential = pose["essential"]
    e_one = one @ essential.T  # (N, 3) epipolar lines in camera 2
    et_two = two @ essential  # (N, 3) epipolar lines in camera 1
    numerator = np.sum(two * e_one, axis=1) ** 2
    denominator = e_one[:, 0] ** 2 + e_one[:, 1] ** 2 + et_two[:, 0] ** 2 + et_two[:, 1] ** 2
    return np.sqrt(numerator / np.maximum(denominator, 1e-18)) * pose["focal_px"]


def direction_angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
    """Angle in degrees between two nonzero translation vectors of shape (3,)."""
    cosine = np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def essential_from_pose(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Form E=[t_unit]x R; input R is (3, 3), t is (3,), output E is (3, 3)."""
    unit = translation / np.linalg.norm(translation)
    skew = np.array([[0., -unit[2], unit[1]],
                     [unit[2], 0., -unit[0]],
                     [-unit[1], unit[0], 0.]])
    return skew @ rotation


def save_feature_preview(recordings: Path, pairs: dict, inliers: np.ndarray,
                         out: Path, width: int = 960,
                         frame: int | None = None) -> dict:
    """Draw same-frame SIFT pairs: green RANSAC inliers, red outliers.

    ``inliers`` must align with the full (N, 2) pair arrays. Counts describe
    every match on the selected frame, not a sampled subset of lines.
    """
    if frame is None:
        frame = int(pairs["frame"][0])
    if len(inliers) != len(pairs["frame"]):
        raise ValueError("Inlier mask and feature pairs must have the same length")
    images = []
    scales = []
    for camera in CAMERAS:
        capture = cv2.VideoCapture(str(recordings / f"{camera}.mov"))
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError(f"Cannot decode {camera} frame {frame} for preview")
        scale = width / image.shape[1]
        images.append(cv2.resize(image, None, fx=scale, fy=scale,
                                 interpolation=cv2.INTER_AREA))
        scales.append(scale)
    height = max(image.shape[0] for image in images)
    canvas = np.zeros((height, sum(image.shape[1] for image in images), 3), np.uint8)
    canvas[:images[0].shape[0], :images[0].shape[1]] = images[0]
    canvas[:images[1].shape[0], images[0].shape[1]:] = images[1]
    selected = np.flatnonzero(pairs["frame"] == frame)
    for index in selected:
        first = tuple(np.rint(pairs["camera1"][index] * scales[0]).astype(int))
        second_xy = np.rint(pairs["camera2"][index] * scales[1]).astype(int)
        second = (int(second_xy[0] + images[0].shape[1]), int(second_xy[1]))
        color = (40, 210, 40) if inliers[index] else (40, 40, 230)
        cv2.line(canvas, first, second, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, first, 3, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, second, 3, color, 1, cv2.LINE_AA)
    kept = int(inliers[selected].sum())
    title = f"Frame {frame} | RANSAC inliers {kept}/{len(selected)} | green=inlier red=outlier"
    cv2.rectangle(canvas, (0, 0), (min(len(title) * 11, canvas.shape[1]), 36), (0, 0, 0), -1)
    cv2.putText(canvas, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .65,
                (255, 255, 255), 2, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    return {"frame": frame, "matches": int(len(selected)), "inliers": kept,
            "outliers": int(len(selected) - kept), "path": str(out)}


def read_reference_pose(path: Path) -> dict:
    """Read reference camera-1-to-camera-2 R (3, 3) and t (3,)."""
    with np.load(path) as data:
        return {"rotation": data["R_12"], "translation": data["t_12"]}


def main() -> None:
    """Fit 2D joint and SIFT poses, then save rotation and unit translation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joints", type=Path, default=ROOT / "outputs/independent_3d_fit_no_face/cross_camera_joints.npz")
    parser.add_argument("--recordings", type=Path, default=ROOT / "assets/recordings")
    parser.add_argument("--calibration", type=Path, default=ROOT / "outputs/video_camera_calibration")
    parser.add_argument("--reference-3d", type=Path, default=ROOT / "outputs/independent_3d_fit_no_face/cross_camera_joints.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/stereo_pose_2d")
    parser.add_argument("--camera2-calibration-width", type=int, default=1214)
    parser.add_argument("--feature-stride", type=int, default=24)
    parser.add_argument("--feature-width", type=int, default=1280)
    parser.add_argument("--max-features", type=int, default=2000)
    parser.add_argument("--max-matches-per-frame", type=int, default=300)
    parser.add_argument("--knn-ratio", type=float, default=0.75)
    parser.add_argument("--joint-threshold-px", type=float, default=8.)
    parser.add_argument("--feature-threshold-px", type=float, default=3.)
    parser.add_argument("--ransac-iters", type=int, default=3000)
    parser.add_argument("--holdout-modulo", type=int, default=5)
    args = parser.parse_args()
    if (args.feature_stride < 1 or args.feature_width < 16 or args.max_features < 8
            or args.max_matches_per_frame < 8 or not 0 < args.knn_ratio < 1
            or args.joint_threshold_px <= 0 or args.feature_threshold_px <= 0
            or args.ransac_iters < 1 or args.holdout_modulo < 2):
        parser.error("Invalid feature or RANSAC settings")
    capture = cv2.VideoCapture(str(args.recordings / "camera2.mov"))
    if not capture.isOpened():
        raise ValueError("Cannot open camera2 recording")
    camera2_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if video_fps <= 0:
        raise ValueError("Cannot read camera2 frame rate")
    matrices, distortion = load_intrinsics(args.calibration,
                                                 args.camera2_calibration_width,
                                                 camera2_width)
    # Each route supplies (N, 2) matched native-pixel points and (N,) frames.
    pairs = {"joints": joint_correspondences(args.joints),
             "features": feature_correspondences(
                 args.recordings, stride=args.feature_stride, width=args.feature_width,
                 max_features=args.max_features, ratio=args.knn_ratio,
                 max_matches_per_frame=args.max_matches_per_frame)}
    reference = read_reference_pose(args.reference_3d)
    reference_essential = essential_from_pose(reference["rotation"], reference["translation"])
    report = {"method": "calibrated essential matrix RANSAC and recoverPose",
              "camera2_principal_point_crop_offset_px": (camera2_width - args.camera2_calibration_width) / 2,
              "translation_scale": "unknown from 2D correspondences",
              "reference_3d": str(args.reference_3d), "methods": {}}
    arrays = {}
    fitted_poses = {}
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
    # Hold out entire frames so feature and joint pairs from one frame stay together.
    for axis, (method, corresponding) in zip(axes, pairs.items()):
        unique_frames = np.unique(corresponding["frame"])
        validation_frames = unique_frames[::args.holdout_modulo]
        train = ~np.isin(corresponding["frame"], validation_frames)
        validation = ~train
        threshold = args.joint_threshold_px if method == "joints" else args.feature_threshold_px
        if train.sum() < 8 or validation.sum() < 8:
            raise ValueError(f"Insufficient {method} train/validation pairs")
        train_pose = fit_essential_pose(corresponding, train, matrices, distortion,
                                        threshold, args.ransac_iters)
        validation_errors = sampson_errors_px(corresponding, train_pose, matrices,
                                               distortion)[validation]
        final_pose = fit_essential_pose(corresponding, np.ones(len(train), bool),
                                        matrices, distortion, threshold, args.ransac_iters)
        fitted_poses[method] = final_pose
        all_errors = sampson_errors_px(corresponding, final_pose, matrices, distortion)
        reference_errors = sampson_errors_px(
            corresponding, {"essential": reference_essential,
                            "focal_px": final_pose["focal_px"]}, matrices, distortion)
        reference_direction = reference["translation"] / np.linalg.norm(reference["translation"])
        result = {"pairs": len(train), "frames": len(unique_frames),
                  "train_pairs": int(train.sum()), "validation_pairs": int(validation.sum()),
                  "threshold_px": threshold, "ransac_inliers_all": final_pose["ransac_inliers"],
                  "positive_depth_inliers_all": final_pose["positive_depth"],
                  "validation_sampson_median_px": float(np.median(validation_errors)),
                  "validation_sampson_p90_px": float(np.percentile(validation_errors, 90)),
                  "all_sampson_median_px": float(np.median(all_errors)),
                  "reference_3d_sampson_median_px_on_same_pairs": float(np.median(reference_errors)),
                  "rotation_camera1_to_camera2": final_pose["rotation"].tolist(),
                  "translation_direction_camera1_to_camera2": final_pose["translation_unit"].tolist(),
                  "rotation_difference_from_3d_deg": rotation_angle_deg(final_pose["rotation"], reference["rotation"]),
                  "translation_direction_difference_from_3d_deg": direction_angle_degrees(final_pose["translation_unit"], reference_direction)}
        report["methods"][method] = result
        arrays[f"{method}_R_12"] = final_pose["rotation"]
        arrays[f"{method}_t_unit_12"] = final_pose["translation_unit"]
        arrays[f"{method}_E"] = final_pose["essential"]
        arrays[f"{method}_frame"] = corresponding["frame"]
        arrays[f"{method}_camera1_uv"] = corresponding["camera1"]
        arrays[f"{method}_camera2_uv"] = corresponding["camera2"]
        arrays[f"{method}_sampson_error_px"] = all_errors
        arrays[f"{method}_reference_3d_sampson_error_px"] = reference_errors
        args.out.mkdir(parents=True, exist_ok=True)
        np.save(args.out / f"{method}_R_12.npy", final_pose["rotation"])
        np.save(args.out / f"{method}_t_unit_12.npy", final_pose["translation_unit"])
        frame_median = [np.median(all_errors[corresponding["frame"] == frame])
                        for frame in unique_frames]
        axis.plot(unique_frames / video_fps, frame_median,
                  marker="." if method == "features" else None)
        axis.set_ylabel(f"{method} median\nSampson error (px)")
        axis.grid(alpha=.3)
        print(f"{method}: {json.dumps(result)}", flush=True)
    axes[-1].set_xlabel("Time (s)")
    report["rotation_difference_joints_vs_features_deg"] = rotation_angle_deg(
        fitted_poses["joints"]["rotation"], fitted_poses["features"]["rotation"])
    report["translation_direction_difference_joints_vs_features_deg"] = direction_angle_degrees(
        fitted_poses["joints"]["translation_unit"],
        fitted_poses["features"]["translation_unit"])
    save_feature_preview(args.recordings, pairs["features"],
                         fitted_poses["features"]["ransac_inlier_mask"],
                         args.out / "feature_matches_preview.png")
    fig.suptitle("2D stereo epipolar residuals using one camera pose per method")
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "epipolar_error_over_time.png", dpi=160)
    plt.close(fig)
    np.savez_compressed(args.out / "stereo_pose_2d.npz", **arrays)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved stereo pose comparison in {args.out}", flush=True)


if __name__ == "__main__":
    main()
