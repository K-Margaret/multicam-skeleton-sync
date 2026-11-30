"""Fit camera pose from independent MediaPipe 3D skeletons and cross-project.

Each camera's 3D pose is generated from that camera's video alone. Corresponding
MediaPipe joint indices across synchronized frames supply the 3D point pairs.
One global rigid transform is fitted with RANSAC, then each pose is projected
into the other camera's image. These are model-based, in-sample diagnostics.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from camera import mp_cache_to_camera_coords  # noqa: E402
from core import POSE_EDGES, extract_all_poses, initialize_pose_model_new  # noqa: E402
from rigid_registration import fit_rigid_ransac  # noqa: E402

JOINT_COUNT = 33


def load_intrinsics(calibration: Path, camera2_width: int | None,
                    recording2_width: int) -> tuple[dict, dict]:
    matrices = {}
    distortion = {}
    for camera in ("camera1", "camera2"):
        matrices[camera] = np.load(calibration / f"{camera}_K.npy").astype(np.float64)
        distortion[camera] = np.load(calibration / f"{camera}_dist.npy").astype(np.float64)
        if matrices[camera].shape != (3, 3):
            raise ValueError(f"Invalid intrinsic matrix for {camera}")
    # Keep the same centered-crop convention as overlay_all_frames_stereo.py.
    if camera2_width is not None:
        matrices["camera2"][0, 2] += (recording2_width - camera2_width) / 2.0
    return matrices, distortion


def video_info(path: Path) -> tuple[float, int, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if fps <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"Invalid video metadata: {path}")
    return fps, width, height


def extract_camera_pose(video: Path, model_complexity: int, target_fps: float,
                        target_width: int, max_frames: int | None) -> dict:
    landmarker = initialize_pose_model_new(model_complexity, is_video=True)
    try:
        return extract_all_poses(video, landmarker, target_fps=target_fps,
                                 target_width=target_width, max_frames=max_frames)
    finally:
        landmarker.close()


def observed_pixels(cache: dict, frame: int) -> tuple[np.ndarray, np.ndarray]:
    pixels = np.full((JOINT_COUNT, 2), np.nan)
    visible = np.zeros(JOINT_COUNT, dtype=bool)
    landmarks = cache["landmarks_2d"].get(frame)
    if landmarks is None:
        return pixels, visible
    width, height = cache["video_size"]
    for joint, landmark in enumerate(landmarks):
        pixels[joint] = [landmark["x"] * width, landmark["y"] * height]
        visible[joint] = np.isfinite(pixels[joint]).all() and np.isfinite(landmark["visibility"])
    return pixels, visible


def project(xyz: np.ndarray, matrix: np.ndarray, distortion: np.ndarray) -> np.ndarray:
    pixels = np.full((JOINT_COUNT, 2), np.nan)
    valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
    if np.any(valid):
        projected, _ = cv2.projectPoints(xyz[valid], np.zeros(3), np.zeros(3),
                                         matrix, distortion)
        pixels[valid] = projected.reshape(-1, 2)
    return pixels


def overlay_size(width: int, height: int, max_width: int) -> tuple[int, int]:
    scale = min(1.0, max_width / width)
    # mp4v expects even dimensions on common OpenCV/FFmpeg builds.
    return (max(2, 2 * (round(width * scale) // 2)),
            max(2, 2 * (round(height * scale) // 2)))


def draw_overlay(image: np.ndarray, observed: np.ndarray, projected: np.ndarray,
                 valid: np.ndarray, label: str, output_width: int) -> np.ndarray:
    width, height = overlay_size(image.shape[1], image.shape[0], output_width)
    frame = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    scale = np.array([width / image.shape[1], height / image.shape[0]])
    observed = observed * scale
    projected = projected * scale
    green, magenta = (35, 210, 45), (215, 45, 220)
    for first, second in POSE_EDGES:
        if valid[first] and valid[second]:
            a = tuple(np.rint(observed[first]).astype(int))
            b = tuple(np.rint(observed[second]).astype(int))
            c = tuple(np.rint(projected[first]).astype(int))
            d = tuple(np.rint(projected[second]).astype(int))
            cv2.line(frame, a, b, green, 3, cv2.LINE_AA)
            cv2.line(frame, c, d, magenta, 2, cv2.LINE_AA)
    for joint in np.flatnonzero(valid):
        a = tuple(np.rint(observed[joint]).astype(int))
        b = tuple(np.rint(projected[joint]).astype(int))
        cv2.circle(frame, a, 4, green, -1, cv2.LINE_AA)
        cv2.circle(frame, b, 5, magenta, 2, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (width, 63), (20, 20, 20), -1)
    cv2.putText(frame, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "green: observed | magenta: other camera 3D projected",
                (12, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def render_videos(recordings: Path, out: Path, frames: list[int], fps: float,
                  sizes: dict, observed: dict, projected: dict, valid: dict,
                  output_width: int) -> None:
    captures = {camera: cv2.VideoCapture(str(recordings / f"{camera}.mov"))
                for camera in ("camera1", "camera2")}
    writers = {}
    next_frame = {camera: 0 for camera in captures}
    try:
        for camera in captures:
            if not captures[camera].isOpened():
                raise RuntimeError(f"Cannot open {camera} recording")
            width, height = sizes[camera]
            target_size = overlay_size(width, height, output_width)
            path = out / f"{camera}_from_other_3d.mp4"
            writers[camera] = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, target_size,
            )
            if not writers[camera].isOpened():
                raise RuntimeError(f"Cannot open video writer: {path}")
        for index, frame_number in enumerate(frames):
            for camera in captures:
                capture = captures[camera]
                while next_frame[camera] <= frame_number:
                    if not capture.grab():
                        raise RuntimeError(f"Cannot grab {camera} frame {next_frame[camera]}")
                    next_frame[camera] += 1
                ok, image = capture.retrieve()
                if not ok:
                    raise RuntimeError(f"Cannot read {camera} frame {frame_number}")
                overlay = draw_overlay(image, observed[camera][index],
                                       projected[camera][index], valid[camera][index],
                                       f"{camera} | frame {frame_number}", output_width)
                writers[camera].write(overlay)
            if (index + 1) % 100 == 0 or index + 1 == len(frames):
                print(f"Rendered {index + 1}/{len(frames)} paired frames", flush=True)
    finally:
        for capture in captures.values():
            capture.release()
        for writer in writers.values():
            writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=PROJECT / "assets/recordings")
    parser.add_argument("--calibration", type=Path,
                        default=PROJECT / "outputs/video_camera_calibration")
    parser.add_argument("--out", type=Path, default=PROJECT / "outputs/independent_3d_fit")
    parser.add_argument("--camera2-calibration-width", type=int, default=1214,
                        help="Original width of centered camera-2 calibration crop; "
                             "pass recording width if no crop was used")
    parser.add_argument("--target-fps", type=float, default=10.0)
    parser.add_argument("--inference-width", type=int, default=640)
    parser.add_argument("--output-width", type=int, default=1280)
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Maximum source video frames to inspect")
    parser.add_argument("--model-complexity", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--visibility", type=float, default=0.5)
    parser.add_argument("--ransac-threshold-m", type=float, default=0.15)
    parser.add_argument("--ransac-iters", type=int, default=2000)
    parser.add_argument("--include-face-in-fit", action="store_true",
                        help="Use MediaPipe face landmarks 0-10 in registration")
    parser.add_argument("--no-face", action="store_true",
                        help="Exclude face joints 0-10 from per-camera PnP, cross-camera "
                             "RANSAC, error metrics, and overlay videos")
    args = parser.parse_args()
    if args.target_fps <= 0 or args.inference_width <= 0 or args.output_width <= 0:
        parser.error("FPS and widths must be positive")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if not 0 <= args.visibility <= 1:
        parser.error("--visibility must be between 0 and 1")
    if args.no_face and args.include_face_in_fit:
        parser.error("--no-face cannot be combined with --include-face-in-fit")

    videos = {camera: args.recordings / f"{camera}.mov"
              for camera in ("camera1", "camera2")}
    info = {camera: video_info(path) for camera, path in videos.items()}
    # Container FPS metadata can differ slightly for recordings with the same
    # nominal frame rate (for example, 23.9984 versus 24.0).
    if abs(info["camera1"][0] - info["camera2"][0]) > 0.001 * max(
        info["camera1"][0], info["camera2"][0]
    ):
        raise ValueError("Recordings must have matching frame rates")
    sizes = {camera: data[1:] for camera, data in info.items()}
    matrices, distortion = load_intrinsics(args.calibration,
                                           args.camera2_calibration_width,
                                           sizes["camera2"][0])
    caches = {camera: extract_camera_pose(videos[camera], args.model_complexity,
                                          args.target_fps, args.inference_width,
                                          args.max_frames)
              for camera in videos}
    frames = sorted(set(caches["camera1"]["frame_indices"]) &
                    set(caches["camera2"]["frame_indices"]))
    if not frames:
        raise ValueError("No paired sampled frames; check video timing and FPS")
    coords = {camera: mp_cache_to_camera_coords(caches[camera], matrices[camera],
                                                distortion[camera], args.visibility,
                                                exclude_face=args.no_face)[0]
              for camera in videos}

    count = len(frames)
    xyz = {camera: np.full((count, JOINT_COUNT, 3), np.nan) for camera in videos}
    observed = {camera: np.full((count, JOINT_COUNT, 2), np.nan) for camera in videos}
    visible = {camera: np.zeros((count, JOINT_COUNT), dtype=bool) for camera in videos}
    for index, frame in enumerate(frames):
        for camera in videos:
            if coords[camera][frame] is not None:
                xyz[camera][index] = coords[camera][frame]
            observed[camera][index], finite = observed_pixels(caches[camera], frame)
            landmarks = caches[camera]["landmarks_2d"].get(frame)
            if landmarks is not None:
                visible[camera][index] = finite & np.array(
                    [lm["visibility"] >= args.visibility for lm in landmarks], dtype=bool)
    if args.no_face:
        for camera in videos:
            xyz[camera][:, :11] = np.nan
            observed[camera][:, :11] = np.nan
            visible[camera][:, :11] = False

    common = visible["camera1"] & visible["camera2"]
    common &= np.isfinite(xyz["camera1"]).all(axis=2)
    common &= np.isfinite(xyz["camera2"]).all(axis=2)
    common &= (xyz["camera1"][:, :, 2] > 0) & (xyz["camera2"][:, :, 2] > 0)
    fit_mask = common.copy()
    if not args.include_face_in_fit:
        fit_mask[:, :11] = False
    if fit_mask.sum() < 6:
        raise ValueError("Fewer than six paired 3D joints; cannot estimate camera pose")
    fit = fit_rigid_ransac(xyz["camera1"][fit_mask],
                           xyz["camera2"][fit_mask],
                           threshold_m=args.ransac_threshold_m,
                           iterations=args.ransac_iters)
    rotation, translation = fit["rotation"], fit["translation"]
    projected = {camera: np.full((count, JOINT_COUNT, 2), np.nan) for camera in videos}
    error = {camera: np.full((count, JOINT_COUNT), np.nan) for camera in videos}
    valid = {camera: np.zeros((count, JOINT_COUNT), dtype=bool) for camera in videos}
    for index in range(count):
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

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "independent MediaPipe 3D poses; 3D-3D rigid RANSAC; cross projection",
        "frames_paired": count,
        "face_excluded_from_pnp_fit_and_outputs": args.no_face,
        "pnp_joint_indices": list(range(11, 33)) if args.no_face else list(range(33)),
        "registration_joint_indices": (list(range(33)) if args.include_face_in_fit
                                       else list(range(11, 33))),
        "fit_correspondences": int(fit_mask.sum()),
        "fit_inliers": int(fit["inliers"].sum()),
        "fit_inlier_rms_m": fit["inlier_rms_m"],
        "fit_threshold_m": args.ransac_threshold_m,
        "rotation_camera1_to_camera2": rotation.tolist(),
        "translation_camera1_to_camera2_m_approx": translation.tolist(),
        "cross_reprojection_rms_px": {
            camera: (float(np.sqrt(np.nanmean(error[camera] ** 2)))
                     if np.isfinite(error[camera]).any() else None)
            for camera in videos
        },
        "cross_reprojection_observations": {
            camera: int(valid[camera].sum()) for camera in videos
        },
        "limitations": "Requires synchronized single-person videos and compatible metric "
                       "scale from both independent MediaPipe poses. MediaPipe 3D and "
                       "PnP are approximate; errors use joints also involved in fitting.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(args.out / "cross_camera_joints.npz",
                        frames=np.asarray(frames), camera1_xyz=xyz["camera1"],
                        camera2_xyz=xyz["camera2"], camera1_uv=observed["camera1"],
                        camera2_uv=observed["camera2"],
                        camera1_from_camera2_uv=projected["camera1"],
                        camera2_from_camera1_uv=projected["camera2"],
                        camera1_error_px=error["camera1"],
                        camera2_error_px=error["camera2"],
                        camera1_valid=valid["camera1"],
                        camera2_valid=valid["camera2"],
                        fit_mask=fit_mask, fit_inliers=fit["inliers"],
                        fit_residual_m=fit["residual_m"],
                        pnp_face_excluded=np.array(args.no_face),
                        R_12=rotation, t_12=translation)
    render_videos(args.recordings, args.out, frames,
                  caches["camera1"]["effective_fps"], sizes,
                  observed, projected, valid, args.output_width)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
