"""Overlay observed 2D joints and triangulated 3D joints on both first frames.

The first-frame checkerboard supplies the relative camera pose. If camera 2
was calibrated from a centered crop, its principal point is shifted to the
recording width. This crop interpretation is an assumption recorded in JSON.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision


JOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6),
]


def first_frame(path: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    ok, image = capture.read()
    capture.release()
    if not ok:
        raise ValueError(f"Cannot read first frame: {path}")
    return image


def board_pose(image: np.ndarray, roi: tuple[int, int, int, int],
               camera_K: np.ndarray, distortion: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return board-to-camera R, t and board-corner reprojection RMS."""
    x0, y0, x1, y1 = roi
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, (6, 3))
    if not found:
        raise ValueError(f"No 6-by-3 inner-corner checkerboard in ROI {roi}")
    corners += np.array([x0, y0], dtype=np.float32)
    board = np.zeros((18, 3), dtype=np.float32)
    board[:, :2] = np.mgrid[0:6, 0:3].T.reshape(-1, 2) * 0.02
    solved, rotation_vector, translation_vector = cv2.solvePnP(
        board, corners, camera_K, distortion,
    )
    if not solved:
        raise ValueError("Checkerboard PnP failed")
    projected, _ = cv2.projectPoints(board, rotation_vector, translation_vector, camera_K, distortion)
    rms = float(np.sqrt(np.mean(np.sum((projected - corners).reshape(-1, 2) ** 2, axis=1))))
    return cv2.Rodrigues(rotation_vector)[0], translation_vector.ravel(), rms


def detect_keypoints(model: torch.nn.Module, image: np.ndarray,
                     confidence_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Detect the strongest person and return 17 COCO joints in native pixels."""
    height, width = image.shape[:2]
    scale = min(1.0, 1280.0 / width)
    small = cv2.resize(image, (round(width * scale), round(height * scale)))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    with torch.inference_mode():
        detections = model([tensor])[0]
    if len(detections["scores"]) == 0 or float(detections["scores"][0]) < confidence_threshold:
        raise ValueError("No sufficiently confident person in first frame")
    joints = detections["keypoints"][0, :, :2].cpu().numpy().astype(np.float64) / scale
    scores = detections["keypoints_scores"][0].cpu().numpy().astype(np.float64)
    return joints, scores


def draw_overlay(image: np.ndarray, observed: np.ndarray, projected: np.ndarray,
                 valid: np.ndarray, title: str) -> np.ndarray:
    """Draw original 2D in green and 3D back-projection in magenta."""
    result = image.copy()
    green, magenta, yellow = (35, 210, 45), (215, 45, 220), (0, 225, 255)
    for a, b in EDGES:
        if valid[a] and valid[b]:
            cv2.line(result, tuple(np.rint(observed[a]).astype(int)),
                     tuple(np.rint(observed[b]).astype(int)), green, 7, cv2.LINE_AA)
            cv2.line(result, tuple(np.rint(projected[a]).astype(int)),
                     tuple(np.rint(projected[b]).astype(int)), magenta, 4, cv2.LINE_AA)
    for joint in np.flatnonzero(valid):
        original = tuple(np.rint(observed[joint]).astype(int))
        reproj = tuple(np.rint(projected[joint]).astype(int))
        cv2.line(result, original, reproj, yellow, 2, cv2.LINE_AA)
        cv2.circle(result, original, 10, green, -1, cv2.LINE_AA)
        cv2.circle(result, original, 11, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.circle(result, reproj, 9, magenta, 3, cv2.LINE_AA)
    cv2.rectangle(result, (35, 35), (1460, 215), (20, 20, 20), -1)
    cv2.putText(result, title, (60, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(result, "Green filled: original 2D detection", (60, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, green, 3, cv2.LINE_AA)
    cv2.putText(result, "Magenta ring: triangulated 3D projected back", (60, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, magenta, 3, cv2.LINE_AA)
    return result


def zoom_person(overlay: np.ndarray, observed: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Crop a person-centered diagnostic image without changing coordinates."""
    points = observed[valid]
    left, top = np.floor(points.min(axis=0) - 140).astype(int)
    right, bottom = np.ceil(points.max(axis=0) + 140).astype(int)
    height, width = overlay.shape[:2]
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    return overlay[top:bottom, left:right]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=Path(__file__).resolve().parents[1] / "assets/recordings")
    parser.add_argument("--calibration", type=Path, default=Path(__file__).resolve().parents[1] / "outputs/video_camera_calibration")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "outputs/first_frame_stereo")
    parser.add_argument("--weights", type=Path, default=Path.home() / ".cache/torch/hub/checkpoints/keypointrcnn_resnet50_fpn_coco-fc266e95.pth")
    parser.add_argument("--joint-confidence", type=float, default=0.5)
    parser.add_argument("--camera2-calibration-width", type=int, default=1214,
                        help="Width of the centered crop used to calibrate camera 2")
    parser.add_argument("--camera1-board-roi", nargs=4, type=int, default=(1150, 1160, 1400, 1320),
                        metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--camera2-board-roi", nargs=4, type=int, default=(1550, 1400, 1780, 1580),
                        metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--no-face", action="store_true", help="Exclude nose, eyes, and ears from the overlay and error")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.weights.is_file():
        raise FileNotFoundError(f"Keypoint R-CNN weights missing: {args.weights}")

    camera1_image = first_frame(args.recordings / "camera1.mov")
    camera2_image = first_frame(args.recordings / "camera2.mov")
    camera1_K = np.load(args.calibration / "camera1_K.npy")
    camera2_K = np.load(args.calibration / "camera2_K.npy")
    camera1_dist = np.load(args.calibration / "camera1_dist.npy")
    camera2_dist = np.load(args.calibration / "camera2_dist.npy")
    # Adjust the principal point if calibration used a centered horizontal crop.
    camera2_K = camera2_K.copy()
    principal_point_shift_px = (camera2_image.shape[1] - args.camera2_calibration_width) / 2.0
    camera2_K[0, 2] += principal_point_shift_px

    camera1_R_board, camera1_t_board, board_rms1 = board_pose(
        camera1_image, tuple(args.camera1_board_roi), camera1_K, camera1_dist,
    )
    camera2_R_board, camera2_t_board, board_rms2 = board_pose(
        camera2_image, tuple(args.camera2_board_roi), camera2_K, camera2_dist,
    )
    # Board-to-camera poses imply X_camera2 = R_12 X_camera1 + t_12.
    R_12 = camera2_R_board @ camera1_R_board.T
    t_12 = camera2_t_board - R_12 @ camera1_t_board

    model = torchvision.models.detection.keypointrcnn_resnet50_fpn(
        weights=None, weights_backbone=None,
    )
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    camera1_uv, camera1_scores = detect_keypoints(model, camera1_image, 0.8)
    camera2_uv, camera2_scores = detect_keypoints(model, camera2_image, 0.8)
    valid = (camera1_scores >= args.joint_confidence) & (camera2_scores >= args.joint_confidence)
    if args.no_face:
        valid[:5] = False
    if int(valid.sum()) < 4:
        raise ValueError(f"Only {int(valid.sum())} common confident joints")

    # Undistort to normalized rays, triangulate, and keep positive-depth 3D joints.
    ray1 = cv2.undistortPoints(camera1_uv.reshape(-1, 1, 2), camera1_K, camera1_dist).reshape(-1, 2)
    ray2 = cv2.undistortPoints(camera2_uv.reshape(-1, 1, 2), camera2_K, camera2_dist).reshape(-1, 2)
    essential = np.array([
        [0, -t_12[2], t_12[1]],
        [t_12[2], 0, -t_12[0]],
        [-t_12[1], t_12[0], 0],
    ]) @ R_12
    fundamental = np.linalg.inv(camera2_K).T @ essential @ np.linalg.inv(camera1_K)
    undistorted1 = cv2.undistortPoints(
        camera1_uv.reshape(-1, 1, 2), camera1_K, camera1_dist, P=camera1_K,
    ).reshape(-1, 2)
    undistorted2 = cv2.undistortPoints(
        camera2_uv.reshape(-1, 1, 2), camera2_K, camera2_dist, P=camera2_K,
    ).reshape(-1, 2)
    hom1 = np.column_stack([undistorted1, np.ones(len(undistorted1))])
    hom2 = np.column_stack([undistorted2, np.ones(len(undistorted2))])
    lines1 = (fundamental.T @ hom2.T).T
    lines2 = (fundamental @ hom1.T).T
    numerator = np.abs(np.sum(hom2 * lines2, axis=1))
    epipolar_distance1 = numerator / np.linalg.norm(lines1[:, :2], axis=1)
    epipolar_distance2 = numerator / np.linalg.norm(lines2[:, :2], axis=1)
    P1 = np.column_stack([np.eye(3), np.zeros(3)])
    P2 = np.column_stack([R_12, t_12])
    homogeneous = cv2.triangulatePoints(P1, P2, ray1.T, ray2.T).T
    camera1_xyz = homogeneous[:, :3] / homogeneous[:, 3:4]
    camera2_xyz = (R_12 @ camera1_xyz.T).T + t_12
    valid &= (camera1_xyz[:, 2] > 0) & (camera2_xyz[:, 2] > 0)

    camera1_projected, _ = cv2.projectPoints(
        camera1_xyz, np.zeros(3), np.zeros(3), camera1_K, camera1_dist,
    )
    camera2_projected, _ = cv2.projectPoints(
        camera1_xyz, cv2.Rodrigues(R_12)[0], t_12, camera2_K, camera2_dist,
    )
    camera1_projected = camera1_projected.reshape(-1, 2)
    camera2_projected = camera2_projected.reshape(-1, 2)
    camera1_error = np.linalg.norm(camera1_uv - camera1_projected, axis=1)
    camera2_error = np.linalg.norm(camera2_uv - camera2_projected, axis=1)

    suffix = "_no_face" if args.no_face else ""
    for name, image, observed, projected in (
        ("camera1", camera1_image, camera1_uv, camera1_projected),
        ("camera2", camera2_image, camera2_uv, camera2_projected),
    ):
        overlay = draw_overlay(image, observed, projected, valid, f"{name}: first frame{suffix.replace('_', ' ')}")
        cv2.imwrite(str(args.out / f"{name}{suffix}_observed_vs_reprojected.png"), overlay)
        cv2.imwrite(str(args.out / f"{name}{suffix}_person_zoom.png"), zoom_person(overlay, observed, valid))

    np.savez_compressed(
        args.out / f"first_frame_joints{suffix}.npz", camera1_uv=camera1_uv, camera2_uv=camera2_uv,
        camera1_projected=camera1_projected, camera2_projected=camera2_projected,
        camera1_xyz=camera1_xyz, camera2_xyz=camera2_xyz, valid=valid,
        camera1_K=camera1_K, camera2_K=camera2_K, R_12=R_12, t_12=t_12,
    )
    summary = {
        "camera1": "camera1", "camera2": "camera2", "frame_index": 0,
        "no_face": args.no_face,
        "method": "checkerboard PnP extrinsics; Keypoint R-CNN 2D joints; stereo triangulation",
        "camera1_K": camera1_K.tolist(), "camera2_K": camera2_K.tolist(),
        "camera2_center_crop_principal_point_shift_px": principal_point_shift_px,
        "checkerboard_square_size_m_placeholder": 0.02,
        "checkerboard_rms_px": {"camera1": board_rms1, "camera2": board_rms2},
        "R_12": R_12.tolist(), "t_12_m_placeholder_scale": t_12.tolist(),
        "common_valid_joints": [name for name, keep in zip(JOINT_NAMES, valid) if keep],
        "reprojection_rms_px": {
            "camera1": float(np.sqrt(np.mean(camera1_error[valid] ** 2))),
            "camera2": float(np.sqrt(np.mean(camera2_error[valid] ** 2))),
        },
        "epipolar_rms_px": {
            "camera1": float(np.sqrt(np.mean(epipolar_distance1[valid] ** 2))),
            "camera2": float(np.sqrt(np.mean(epipolar_distance2[valid] ** 2))),
        },
        "reprojection_per_joint_px": {
            "camera1": dict(zip(JOINT_NAMES, camera1_error.tolist())),
            "camera2": dict(zip(JOINT_NAMES, camera2_error.tolist())),
        },
        "interpretation": "Triangulation uses both 2D skeletons, so reprojection error is an in-sample stereo consistency diagnostic, not independent pose accuracy.",
    }
    (args.out / f"first_frame_alignment{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(args.out), "valid_joints": int(valid.sum()),
                      "rms_px": summary["reprojection_rms_px"],
                      "board_rms_px": summary["checkerboard_rms_px"]}, indent=2))


if __name__ == "__main__":
    main()
