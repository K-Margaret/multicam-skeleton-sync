"""Compare all joints with --no-face and export stereo overlays for every frame.

By default, this writes four MP4s: both modes for camera1 and camera2. --no-face
selects only the face-free MP4s. Detections are cached so both modes use the
same 2D poses and an interrupted run can resume without repeating inference.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

from src.visualization.overlay_first_frame_stereo import EDGES, JOINT_NAMES, board_pose, first_frame


def video_info(path: Path) -> tuple[int, float, tuple[int, int]]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    capture.release()
    if frames < 1 or fps <= 0:
        raise ValueError(f"Invalid frame count or FPS: {path}")
    return frames, fps, size


def load_geometry(recordings: Path, calibration: Path,
                  camera2_calibration_width: int = 1214,
                  camera1_board_roi: tuple[int, int, int, int] = (1150, 1160, 1400, 1320),
                  camera2_board_roi: tuple[int, int, int, int] = (1550, 1400, 1780, 1580)) -> dict:
    camera1_image = first_frame(recordings / "camera1.mov")
    camera2_image = first_frame(recordings / "camera2.mov")
    camera1_K = np.load(calibration / "camera1_K.npy")
    camera2_K = np.load(calibration / "camera2_K.npy").copy()
    camera1_dist = np.load(calibration / "camera1_dist.npy")
    camera2_dist = np.load(calibration / "camera2_dist.npy")
    shift = (camera2_image.shape[1] - camera2_calibration_width) / 2.0
    camera2_K[0, 2] += shift
    camera1_R_board, camera1_t_board, board_rms1 = board_pose(
        camera1_image, camera1_board_roi, camera1_K, camera1_dist,
    )
    camera2_R_board, camera2_t_board, board_rms2 = board_pose(
        camera2_image, camera2_board_roi, camera2_K, camera2_dist,
    )
    R_12 = camera2_R_board @ camera1_R_board.T
    t_12 = camera2_t_board - R_12 @ camera1_t_board
    skew = np.array([[0, -t_12[2], t_12[1]],
                     [t_12[2], 0, -t_12[0]],
                     [-t_12[1], t_12[0], 0]])
    F_12 = np.linalg.inv(camera2_K).T @ skew @ R_12 @ np.linalg.inv(camera1_K)
    return {
        "camera1_K": camera1_K, "camera2_K": camera2_K,
        "camera1_dist": camera1_dist, "camera2_dist": camera2_dist,
        "R_12": R_12, "t_12": t_12, "F_12": F_12,
        "board_rms": {"camera1": board_rms1, "camera2": board_rms2},
        "camera2_principal_point_shift_px": shift,
    }


def detect(model: torch.nn.Module, image: np.ndarray, width: int = 960) -> tuple[np.ndarray, np.ndarray]:
    """Return 17 native-pixel joints and raw keypoint heatmap scores."""
    height, native_width = image.shape[:2]
    small = cv2.resize(image, (width, round(height * width / native_width)))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
    with torch.inference_mode():
        output = model([tensor])[0]
    if len(output["scores"]) == 0 or float(output["scores"][0]) < 0.8:
        return np.full((17, 2), np.nan), np.full(17, np.nan)
    points = output["keypoints"][0, :, :2].cpu().numpy().astype(np.float64)
    scores = output["keypoints_scores"][0].cpu().numpy().astype(np.float64)
    return points * (native_width / width), scores


def detect_all(recordings: Path, out: Path, weights: Path, frame_count: int,
               detector_width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache = out / "detections_cache.npz"
    camera1_uv = np.full((frame_count, 17, 2), np.nan)
    camera2_uv = np.full((frame_count, 17, 2), np.nan)
    camera1_scores = np.full((frame_count, 17), np.nan)
    camera2_scores = np.full((frame_count, 17), np.nan)
    processed = 0
    if cache.exists():
        with np.load(cache) as data:
            if int(data["frame_count"]) == frame_count and int(data["detector_width"]) == detector_width:
                processed = int(data["processed"])
                camera1_uv[:] = data["camera1_uv"]
                camera2_uv[:] = data["camera2_uv"]
                camera1_scores[:] = data["camera1_scores"]
                camera2_scores[:] = data["camera2_scores"]
                print(f"Resuming cached detections at frame {processed}/{frame_count}", flush=True)
    if processed == frame_count:
        return camera1_uv, camera2_uv, camera1_scores, camera2_scores

    model = torchvision.models.detection.keypointrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, min_size=round(detector_width * 9 / 16),
        max_size=detector_width,
    )
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    camera1_capture = cv2.VideoCapture(str(recordings / "camera1.mov"))
    camera2_capture = cv2.VideoCapture(str(recordings / "camera2.mov"))
    camera1_capture.set(cv2.CAP_PROP_POS_FRAMES, processed)
    camera2_capture.set(cv2.CAP_PROP_POS_FRAMES, processed)
    start = time.monotonic()
    try:
        for index in range(processed, frame_count):
            ok1, image1 = camera1_capture.read()
            ok2, image2 = camera2_capture.read()
            if not ok1 or not ok2:
                raise RuntimeError(f"Could not read frame {index} from both videos")
            camera1_uv[index], camera1_scores[index] = detect(model, image1, detector_width)
            camera2_uv[index], camera2_scores[index] = detect(model, image2, detector_width)
            completed = index + 1
            if completed % 25 == 0 or completed == frame_count:
                np.savez_compressed(
                    cache, frame_count=frame_count, detector_width=detector_width,
                    processed=completed, camera1_uv=camera1_uv, camera2_uv=camera2_uv,
                    camera1_scores=camera1_scores, camera2_scores=camera2_scores,
                )
                elapsed = time.monotonic() - start
                print(f"Detected {completed}/{frame_count} pairs; {elapsed:.1f}s since resume", flush=True)
    finally:
        camera1_capture.release()
        camera2_capture.release()
    return camera1_uv, camera2_uv, camera1_scores, camera2_scores


def reconstruct(camera1_uv: np.ndarray, camera2_uv: np.ndarray,
                camera1_scores: np.ndarray, camera2_scores: np.ndarray,
                geometry: dict, joint_threshold: float) -> dict:
    """Triangulate one pair and return each camera's projection and errors."""
    valid = (camera1_scores >= joint_threshold) & (camera2_scores >= joint_threshold)
    valid &= np.isfinite(camera1_uv).all(axis=1) & np.isfinite(camera2_uv).all(axis=1)
    empty = np.full((17, 2), np.nan)
    empty_xyz = np.full((17, 3), np.nan)
    errors = np.full(17, np.nan)
    result = {"camera1_projected": empty.copy(), "camera2_projected": empty.copy(),
              "camera1_xyz": empty_xyz.copy(), "camera2_xyz": empty_xyz.copy(),
              "camera1_error": errors.copy(), "camera2_error": errors.copy(),
              "camera1_epipolar": errors.copy(), "camera2_epipolar": errors.copy(),
              "valid": valid.copy()}
    if valid.sum() < 2:
        result["valid"][:] = False
        return result
    ids = np.flatnonzero(valid)
    K1, K2 = geometry["camera1_K"], geometry["camera2_K"]
    d1, d2 = geometry["camera1_dist"], geometry["camera2_dist"]
    R, t = geometry["R_12"], geometry["t_12"]
    ray1 = cv2.undistortPoints(camera1_uv[ids].reshape(-1, 1, 2), K1, d1).reshape(-1, 2)
    ray2 = cv2.undistortPoints(camera2_uv[ids].reshape(-1, 1, 2), K2, d2).reshape(-1, 2)
    P1 = np.column_stack([np.eye(3), np.zeros(3)])
    P2 = np.column_stack([R, t])
    homogeneous = cv2.triangulatePoints(P1, P2, ray1.T, ray2.T).T
    xyz1 = homogeneous[:, :3] / homogeneous[:, 3:4]
    xyz2 = (R @ xyz1.T).T + t
    positive = (xyz1[:, 2] > 0) & (xyz2[:, 2] > 0) & np.isfinite(xyz1).all(axis=1)
    result["valid"][ids[~positive]] = False
    ids = ids[positive]
    if len(ids) == 0:
        return result
    xyz1 = xyz1[positive]
    result["camera1_xyz"][ids] = xyz1
    result["camera2_xyz"][ids] = xyz2[positive]
    projected1, _ = cv2.projectPoints(xyz1, np.zeros(3), np.zeros(3), K1, d1)
    projected2, _ = cv2.projectPoints(xyz1, cv2.Rodrigues(R)[0], t, K2, d2)
    result["camera1_projected"][ids] = projected1.reshape(-1, 2)
    result["camera2_projected"][ids] = projected2.reshape(-1, 2)
    result["camera1_error"][ids] = np.linalg.norm(camera1_uv[ids] - projected1.reshape(-1, 2), axis=1)
    result["camera2_error"][ids] = np.linalg.norm(camera2_uv[ids] - projected2.reshape(-1, 2), axis=1)
    pinhole1 = cv2.undistortPoints(camera1_uv[ids].reshape(-1, 1, 2), K1, d1, P=K1).reshape(-1, 2)
    pinhole2 = cv2.undistortPoints(camera2_uv[ids].reshape(-1, 1, 2), K2, d2, P=K2).reshape(-1, 2)
    hom1 = np.column_stack([pinhole1, np.ones(len(ids))])
    hom2 = np.column_stack([pinhole2, np.ones(len(ids))])
    F = geometry["F_12"]
    line1 = (F.T @ hom2.T).T
    line2 = (F @ hom1.T).T
    numerator = np.abs(np.sum(hom2 * line2, axis=1))
    result["camera1_epipolar"][ids] = numerator / np.linalg.norm(line1[:, :2], axis=1)
    result["camera2_epipolar"][ids] = numerator / np.linalg.norm(line2[:, :2], axis=1)
    return result


def summarize_mode(mode: str, valid: np.ndarray, error1: np.ndarray,
                   error2: np.ndarray, epi1: np.ndarray, epi2: np.ndarray) -> dict:
    selected = valid.copy()
    if mode == "no_face":
        selected[:, :5] = False
    def rms(values: np.ndarray) -> float | None:
        points = values[selected]
        return float(np.sqrt(np.mean(points ** 2))) if len(points) else None
    return {
        "frames_with_joints": int(np.any(selected, axis=1).sum()),
        "joint_observations": int(selected.sum()),
        "reprojection_rms_px": {"camera1": rms(error1), "camera2": rms(error2)},
        "epipolar_rms_px": {"camera1": rms(epi1), "camera2": rms(epi2)},
    }


def draw_frame(image: np.ndarray, observed: np.ndarray, projected: np.ndarray,
               valid: np.ndarray, label: str, frame_index: int, frame_count: int,
               rms_px: float | None, output_size: tuple[int, int]) -> np.ndarray:
    width, height = output_size
    result = cv2.resize(image, output_size, interpolation=cv2.INTER_AREA)
    scale = np.array([width / image.shape[1], height / image.shape[0]])
    observed = observed * scale
    projected = projected * scale
    green, magenta, yellow = (35, 210, 45), (215, 45, 220), (0, 225, 255)
    for a, b in EDGES:
        if valid[a] and valid[b]:
            cv2.line(result, tuple(np.rint(observed[a]).astype(int)),
                     tuple(np.rint(observed[b]).astype(int)), green, 4, cv2.LINE_AA)
            cv2.line(result, tuple(np.rint(projected[a]).astype(int)),
                     tuple(np.rint(projected[b]).astype(int)), magenta, 2, cv2.LINE_AA)
    for joint in np.flatnonzero(valid):
        original = tuple(np.rint(observed[joint]).astype(int))
        reproj = tuple(np.rint(projected[joint]).astype(int))
        cv2.line(result, original, reproj, yellow, 1, cv2.LINE_AA)
        cv2.circle(result, original, 5, green, -1, cv2.LINE_AA)
        cv2.circle(result, reproj, 5, magenta, 2, cv2.LINE_AA)
    cv2.rectangle(result, (10, 10), (min(width - 10, 1090), 110), (20, 20, 20), -1)
    value = f"{rms_px:.1f} px" if rms_px is not None else "no common joints"
    cv2.putText(result, f"{label}  frame {frame_index + 1}/{frame_count}  RMS {value} (source)",
                (25, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(result, "green: original 2D     magenta: 3D projected back",
                (25, 89), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return result


def render_videos(recordings: Path, out: Path, fps: float, frame_count: int,
                  camera1_uv: np.ndarray, camera2_uv: np.ndarray,
                  projected1: np.ndarray, projected2: np.ndarray,
                  valid: np.ndarray, error1: np.ndarray, error2: np.ndarray,
                  modes: list[str], output_size: tuple[int, int]) -> None:
    writers = {}
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for mode in modes:
        for camera in ("camera1", "camera2"):
            path = out / f"{camera}_{mode}.mp4"
            writer = cv2.VideoWriter(str(path), fourcc, fps, output_size)
            if not writer.isOpened():
                raise RuntimeError(f"Could not open MP4 writer: {path}")
            writers[camera, mode] = writer
    capture1 = cv2.VideoCapture(str(recordings / "camera1.mov"))
    capture2 = cv2.VideoCapture(str(recordings / "camera2.mov"))
    start = time.monotonic()
    try:
        for index in range(frame_count):
            ok1, image1 = capture1.read()
            ok2, image2 = capture2.read()
            if not ok1 or not ok2:
                raise RuntimeError(f"Could not read video frame {index} during rendering")
            for mode in modes:
                selected = valid[index].copy()
                if mode == "no_face":
                    selected[:5] = False
                for camera, image, original, projected, errors in (
                    ("camera1", image1, camera1_uv[index], projected1[index], error1[index]),
                    ("camera2", image2, camera2_uv[index], projected2[index], error2[index]),
                ):
                    frame_rms = float(np.sqrt(np.mean(errors[selected] ** 2))) if selected.any() else None
                    frame = draw_frame(image, original, projected, selected,
                                       f"{camera} | {mode.replace('_', ' ')}", index,
                                       frame_count, frame_rms, output_size)
                    writers[camera, mode].write(frame)
            if (index + 1) % 50 == 0 or index + 1 == frame_count:
                print(f"Rendered {index + 1}/{frame_count} frames; {time.monotonic() - start:.1f}s", flush=True)
    finally:
        capture1.release()
        capture2.release()
        for writer in writers.values():
            writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parents[2]
    parser.add_argument("--recordings", type=Path, default=project / "assets/recordings")
    parser.add_argument("--calibration", type=Path, default=project / "outputs/video_camera_calibration")
    parser.add_argument("--out", type=Path, default=project / "outputs/all_frames_stereo")
    parser.add_argument("--weights", type=Path, default=Path.home() / ".cache/torch/hub/checkpoints/keypointrcnn_resnet50_fpn_coco-fc266e95.pth")
    parser.add_argument("--no-face", action="store_true", help="Export only the no-face videos; metrics still compare both modes")
    parser.add_argument("--joint-score-threshold", type=float, default=0.5)
    parser.add_argument("--detector-width", type=int, default=960)
    parser.add_argument("--output-width", type=int, default=1920)
    parser.add_argument("--camera2-calibration-width", type=int, default=1214,
                        help="Width of the centered crop used to calibrate camera 2")
    parser.add_argument("--camera1-board-roi", nargs=4, type=int, default=(1150, 1160, 1400, 1320),
                        metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--camera2-board-roi", nargs=4, type=int, default=(1550, 1400, 1780, 1580),
                        metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--ransac-translation", action="store_true", help="Fit per-camera translation with RANSAC and export its videos and error plots")
    parser.add_argument("--temporal-average-3d", action="store_true", help="Average 3D joints over t-1, t, t+1, then fit RANSAC translations and export videos and errors")
    parser.add_argument("--ransac_n_points", "--ransac-n-points", type=int, default=None,
                        help="Joints sampled per RANSAC trial; default adapts to each frame as max(3, min(6, ceil(valid/3)))")
    parser.add_argument("--ransac-threshold-px", type=float, default=15.0)
    parser.add_argument("--ransac-iters", type=int, default=300)
    args = parser.parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(f"Keypoint R-CNN weights missing: {args.weights}")
    if args.detector_width < 320 or args.output_width < 320:
        raise ValueError("Detector and output widths must be at least 320 pixels")
    if args.ransac_translation and args.temporal_average_3d:
        raise ValueError("Choose one additional mode: --ransac-translation or --temporal-average-3d")
    args.out.mkdir(parents=True, exist_ok=True)
    video1 = args.recordings / "camera1.mov"
    video2 = args.recordings / "camera2.mov"
    count1, fps1, size1 = video_info(video1)
    count2, fps2, size2 = video_info(video2)
    if count1 != count2 or abs(fps1 - fps2) > 0.01 or size1 != size2:
        raise ValueError("Videos must have equal frame count, FPS, and frame dimensions")
    geometry = load_geometry(
        args.recordings, args.calibration, args.camera2_calibration_width,
        tuple(args.camera1_board_roi), tuple(args.camera2_board_roi),
    )
    torch.set_num_threads(4)
    camera1_uv, camera2_uv, camera1_scores, camera2_scores = detect_all(
        args.recordings, args.out, args.weights, count1, args.detector_width,
    )
    projected1 = np.full_like(camera1_uv, np.nan)
    projected2 = np.full_like(camera2_uv, np.nan)
    xyz1 = np.full((count1, 17, 3), np.nan)
    xyz2 = np.full((count1, 17, 3), np.nan)
    error1 = np.full((count1, 17), np.nan)
    error2 = np.full((count1, 17), np.nan)
    epi1 = np.full((count1, 17), np.nan)
    epi2 = np.full((count1, 17), np.nan)
    valid = np.zeros((count1, 17), dtype=bool)
    for index in range(count1):
        result = reconstruct(camera1_uv[index], camera2_uv[index],
                             camera1_scores[index], camera2_scores[index],
                             geometry, args.joint_score_threshold)
        projected1[index] = result["camera1_projected"]
        projected2[index] = result["camera2_projected"]
        xyz1[index] = result["camera1_xyz"]
        xyz2[index] = result["camera2_xyz"]
        error1[index] = result["camera1_error"]
        error2[index] = result["camera2_error"]
        epi1[index] = result["camera1_epipolar"]
        epi2[index] = result["camera2_epipolar"]
        valid[index] = result["valid"]
    modes_summary = {
        mode: summarize_mode(mode, valid, error1, error2, epi1, epi2)
        for mode in ("all_joints", "no_face")
    }
    summary = {
        "frames_total": count1, "fps": fps1, "source_resolution": list(size1),
        "output_resolution": [args.output_width, round(args.output_width * size1[1] / size1[0])],
        "camera1": "camera1", "camera2": "camera2",
        "detector": "Keypoint R-CNN ResNet50 FPN, COCO 17 joints",
        "joint_score_threshold": args.joint_score_threshold,
        "excluded_no_face_joints": JOINT_NAMES[:5],
        "camera1_K": geometry["camera1_K"].tolist(),
        "camera2_K": geometry["camera2_K"].tolist(),
        "R_12": geometry["R_12"].tolist(),
        "t_12_m_placeholder_scale": geometry["t_12"].tolist(),
        "checkerboard_rms_px": geometry["board_rms"],
        "camera2_center_crop_principal_point_shift_px": geometry["camera2_principal_point_shift_px"],
        "modes": modes_summary,
        "interpretation": "Both modes use identical 2D detections and triangulation. Reprojection error is in-sample stereo consistency, not independent 3D pose accuracy. Camera pose is fixed from the first-frame checkerboard; camera2's principal point shift assumes a centered crop.",
    }
    (args.out / "error_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(args.out / "all_frames_joints.npz",
                        camera1_uv=camera1_uv, camera2_uv=camera2_uv,
                        camera1_xyz=xyz1, camera2_xyz=xyz2,
                        camera1_projected=projected1, camera2_projected=projected2,
                        camera1_error=error1, camera2_error=error2,
                        camera1_epipolar=epi1, camera2_epipolar=epi2, valid=valid,
                        camera1_K=geometry["camera1_K"], camera2_K=geometry["camera2_K"],
                        R_12=geometry["R_12"], t_12=geometry["t_12"])
    print(json.dumps(modes_summary, indent=2), flush=True)
    output_size = (args.output_width, round(args.output_width * size1[1] / size1[0]))
    if args.temporal_average_3d:
        from src.registration.temporal_3d_average_mode import run_temporal_average_mode
        run_temporal_average_mode(
            recordings=args.recordings, out=args.out, fps=fps1,
            output_size=output_size, geometry=geometry,
            camera1_uv=camera1_uv, camera2_uv=camera2_uv,
            camera1_xyz=xyz1, camera2_xyz=xyz2, valid=valid,
            n_points=args.ransac_n_points, threshold_px=args.ransac_threshold_px,
            n_iters=args.ransac_iters, exclude_face=args.no_face,
            draw_frame=draw_frame,
        )
        return
    if args.ransac_translation:
        from src.registration.ransac_translation_mode import run_ransac_translation
        run_ransac_translation(
            recordings=args.recordings, out=args.out, fps=fps1,
            output_size=output_size, geometry=geometry,
            camera1_uv=camera1_uv, camera2_uv=camera2_uv,
            camera1_xyz=xyz1, camera2_xyz=xyz2, valid=valid,
            baseline_error1=error1, baseline_error2=error2,
            n_points=args.ransac_n_points, threshold_px=args.ransac_threshold_px,
            n_iters=args.ransac_iters, exclude_face=args.no_face,
            draw_frame=draw_frame,
        )
        return
    modes_to_render = ["no_face"] if args.no_face else ["all_joints", "no_face"]
    render_videos(args.recordings, args.out, fps1, count1,
                  camera1_uv, camera2_uv, projected1, projected2, valid,
                  error1, error2, modes_to_render, output_size)
    print(f"Finished MP4s in {args.out}", flush=True)


if __name__ == "__main__":
    main()
