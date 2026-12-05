import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import matplotlib.pyplot as plt
import urllib.request
import glob, os

POSE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19), (12, 14), (14, 16),
    (16, 18), (16, 20), (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25),
    (24, 26), (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32), (27, 31),
    (28, 32)
]

DATA_ROOT = "data"


def initialize_pose_model_new(model_complexity=1, is_video=False):
    """
    Downloads the correct model (if needed) and initializes the MediaPipe Pose Landmarker.
    - model_complexity: 0 (lite), 1 (full), 2 (heavy)
    - is_video: Set to True for video processing, False for single images.
    """
    if model_complexity == 0:
        model_name = "pose_landmarker_lite"
    elif model_complexity == 1:
        model_name = "pose_landmarker_full"
    else:
        model_name = "pose_landmarker_heavy"

    model_url = f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/{model_name}/float16/latest/{model_name}.task"
    local_model_path = f"{model_name}.task"

    if not os.path.exists(local_model_path):
        print(f"Downloading {local_model_path}... (this may take a minute)")
        urllib.request.urlretrieve(model_url, local_model_path)
        print("Download complete!")
    else:
        print(f"Using cached {local_model_path}")

    base_options = python.BaseOptions(model_asset_path=local_model_path)
    running_mode = vision.RunningMode.VIDEO if is_video else vision.RunningMode.IMAGE

    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=running_mode,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return vision.PoseLandmarker.create_from_options(options)


def extract_pose_from_image(image_path, pose_landmarker):
    """
    Extracts pose landmarks from a single image.
    (Requires pose_landmarker initialized with is_video=False)
    """
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image at {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    detection_result = pose_landmarker.detect(mp_image)

    landmarks_list = None
    if detection_result.pose_landmarks:
        landmarks_list = [
            {"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
            for lm in detection_result.pose_landmarks[0]
        ]

    return image, detection_result, landmarks_list


def visualize_pose(image, landmarks_data, title="MediaPipe Pose (New API)"):
    """
    Custom drawing function since mp_drawing is deprecated in the new API.
    Accepts either the full detection_result object OR the extracted list of dicts.
    """
    annotated_image = image.copy()
    h, w, _ = annotated_image.shape

    points = []
    if isinstance(landmarks_data, list) and len(landmarks_data) > 0 and isinstance(landmarks_data[0], dict):
        for lm in landmarks_data:
            points.append((int(lm["x"] * w), int(lm["y"] * h)))
    elif hasattr(landmarks_data, "pose_landmarks") and landmarks_data.pose_landmarks:
        for lm in landmarks_data.pose_landmarks[0]:
            points.append((int(lm.x * w), int(lm.y * h)))
    else:
        print("No landmarks to draw.")

    if points:
        for start_idx, end_idx in POSE_EDGES:
            if start_idx < len(points) and end_idx < len(points):
                start_pt, end_pt = points[start_idx], points[end_idx]
                cv2.line(annotated_image, start_pt, end_pt, (255, 255, 255), 4, cv2.LINE_AA)
                cv2.line(annotated_image, start_pt, end_pt, (255, 0, 0), 2, cv2.LINE_AA)

        for pt in points:
            cv2.circle(annotated_image, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(annotated_image, pt, 3, (0, 255, 0), -1, cv2.LINE_AA)

    plt.figure(figsize=(8, 8))
    plt.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()


# --- File lookup & visualization helpers (ground truth is optional) ---

def find_pair(exercise_num, recording_num, camera, require_gt=False):
    """
    Finds the video file and optionally the matching 2D ground-truth .npy file.
    Returns (video_path, gt_path), where gt_path is None if not found and require_gt=False.
    """
    video_cam = f"Camera{camera[1:]}" if camera.startswith("c") else camera

    video_dir = os.path.join(DATA_ROOT, f"videos/Ex{exercise_num}")
    joints_dir = os.path.join(DATA_ROOT, f"2d_joints/Ex{exercise_num}")

    v = glob.glob(os.path.join(video_dir, f"PM_{recording_num}-{video_cam}*.mp4"))
    g = glob.glob(os.path.join(joints_dir, f"PM_{recording_num}-{camera}-30fps.npy"))

    if not v:
        print(f"Could not find video for {camera}")
        if os.path.exists(video_dir):
            print(f"   Available videos: {os.listdir(video_dir)}")
        return None, None

    if require_gt and not g:
        print(f"Could not find ground-truth joints for {camera}")
        if os.path.exists(joints_dir):
            print(f"   Available joints: {os.listdir(joints_dir)}")
        return None, None

    return v[0], (g[0] if g else None)


def load_frame(video_path, frame_idx):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def _draw_mp_on_ax(ax, frame, mp_lms, title=""):
    h, w = frame.shape[:2]
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax.set_title(title)
    ax.axis("off")
    if mp_lms:
        pts = [(lm["x"] * w, lm["y"] * h) for lm in mp_lms]
        for a, b in POSE_EDGES:
            if a < len(pts) and b < len(pts):
                xs, ys = [pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]]
                ax.plot(xs, ys, color="white", lw=4, solid_capstyle="round", zorder=2)
                ax.plot(xs, ys, color="#2a78d6", lw=2, solid_capstyle="round", zorder=3)
        ax.scatter(*zip(*pts), s=40, color="#2a78d6", edgecolors="white", zorder=4)


def plot_comparison(frame, mp_lms, gt_pts=None, title=""):
    """
    Plots MediaPipe pose only if gt_pts is None, or side-by-side with Ground Truth if provided.
    """
    if gt_pts is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        _draw_mp_on_ax(ax, frame, mp_lms, title=f"MediaPipe  {title}")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        _draw_mp_on_ax(axes[0], frame, mp_lms, title=f"MediaPipe  {title}")

        axes[1].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"Ground Truth  {title}")
        axes[1].axis("off")
        axes[1].scatter(gt_pts[:, 0], gt_pts[:, 1], s=60, color="#eb6834", edgecolors="white", zorder=4)

    plt.tight_layout()
    plt.show()


def extract_all_poses(
    video_path,
    landmarker,
    target_fps=None,
    step=None,
    target_width=640,
    max_frames=None,
    start_frame=0,
    stop_frame=None,
    independent_images=False,
):
    """
    Runs MediaPipe on a video with optional FPS downsampling and frame resizing.
    (Requires landmarker initialized with is_video=True)

    - target_fps: Desired effective FPS (e.g., 15 or 10). Ignored if `step` is set.
    - step: Process every Nth frame (e.g., step=2 turns 30fps into 15fps).
    - target_width: Downscales wide frames before inference while keeping aspect ratio
                    (normalized [0, 1] landmarks stay identical). Set None to disable.
    - max_frames: Stop after reading this many original video frames.
    - start_frame, stop_frame: Half-open original-frame interval. A new VIDEO
      landmarker for each interval resets its tracker at the interval start.
    - independent_images: Use an IMAGE-mode landmarker on each decoded frame.

    Returns a dict with 2D landmarks, 3D world landmarks (keyed by original frame index),
    and video metadata needed for camera-coordinate transforms.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video at {video_path}")
    if start_frame < 0 or (stop_frame is not None and stop_frame <= start_frame):
        cap.release()
        raise ValueError("Invalid half-open frame interval")
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    if orig_fps <= 0:
        orig_fps = 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if step is None:
        if target_fps is not None and 0 < target_fps < orig_fps:
            step = max(1, int(round(orig_fps / target_fps)))
        else:
            step = 1
    else:
        step = max(1, int(step))

    effective_fps = orig_fps / step
    scale = min(1.0, target_width / orig_w) if (target_width and orig_w > 0) else 1.0
    new_size = (int(orig_w * scale), int(orig_h * scale))

    landmarks_2d = {}
    landmarks_world = {}
    frame_idx = start_frame
    processed_count = 0
    last_timestamp_ms = -1

    print(
        f"Extracting poses from {video_path} "
        f"({orig_fps:.1f} -> {effective_fps:.1f} FPS, step={step}, "
        f"inference size={new_size[0]}x{new_size[1]})..."
    )

    while cap.isOpened():
        if max_frames is not None and frame_idx >= max_frames:
            break
        if stop_frame is not None and frame_idx >= stop_frame:
            break

        # Advance stream without decoding pixels on skipped frames
        if not cap.grab():
            break

        if frame_idx % step == 0:
            ret, frame = cap.retrieve()
            if not ret:
                break

            if scale < 1.0:
                frame = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

            if independent_images:
                detection_result = landmarker.detect(mp_image)
            else:
                # Real monotonic timestamp in ms for MediaPipe VIDEO tracking.
                timestamp_ms = max(last_timestamp_ms + 1, int(frame_idx * 1000.0 / orig_fps))
                last_timestamp_ms = timestamp_ms
                detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if detection_result.pose_landmarks:
                landmarks_2d[frame_idx] = [
                    {"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
                    for lm in detection_result.pose_landmarks[0]
                ]
            else:
                landmarks_2d[frame_idx] = None

            if detection_result.pose_world_landmarks:
                landmarks_world[frame_idx] = [
                    {"x": lm.x, "y": lm.y, "z": lm.z}
                    for lm in detection_result.pose_world_landmarks[0]
                ]
            else:
                landmarks_world[frame_idx] = None

            processed_count += 1
            if processed_count % 50 == 0:
                print(f"  Processed {processed_count} sampled frames (video frame {frame_idx})...")

        frame_idx += 1

    cap.release()
    detected_count = sum(1 for v in landmarks_2d.values() if v is not None)
    print(
        f"Done. Read {frame_idx - start_frame} frames, ran MediaPipe on {processed_count} frames "
        f"(pose detected in {detected_count})."
    )

    return {
        "landmarks_2d": landmarks_2d,
        "landmarks_world": landmarks_world,
        "frame_indices": sorted(landmarks_2d.keys()),
        "orig_fps": orig_fps,
        "effective_fps": effective_fps,
        "step": step,
        "video_size": (orig_w, orig_h),
    }


def view_frame(video_path, frame_idx, mp_cache, gt_data=None, camera=""):
    """
    Plots a specific frame using cached MediaPipe landmarks (ground truth is optional).
    If frame_idx was skipped during downsampling, snaps to the nearest processed frame.
    """
    # Support the dict returned by extract_all_poses, a raw {idx: lms} dict, or a legacy list
    if isinstance(mp_cache, dict) and "landmarks_2d" in mp_cache:
        lms_map = mp_cache["landmarks_2d"]
    else:
        lms_map = mp_cache

    actual_idx = frame_idx
    if isinstance(lms_map, dict):
        if not lms_map:
            print("MediaPipe cache is empty.")
            return
        if frame_idx not in lms_map:
            actual_idx = min(lms_map.keys(), key=lambda k: abs(k - frame_idx))
            print(f"Frame {frame_idx} was skipped by downsampling; showing nearest processed frame {actual_idx}.")
        mp_lms = lms_map[actual_idx]
    else:
        mp_lms = lms_map[actual_idx] if actual_idx < len(lms_map) else None

    frame = load_frame(video_path, actual_idx)
    if frame is None:
        print(f"Could not load frame {actual_idx}")
        return

    gt_pts = None
    if gt_data is not None and actual_idx < gt_data.shape[0]:
        gt_pts = gt_data[actual_idx]

    plot_comparison(frame, mp_lms, gt_pts, title=f"Cam {camera} | Frame {actual_idx}")
