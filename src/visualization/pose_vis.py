import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.pose.mediapipe_pose import POSE_EDGES, initialize_pose_model_new, extract_all_poses, view_frame

def extract_poses_at_10fps(
    video_path: str,
    model_complexity: int = 1,
    target_width: int = 640,
    max_frames: int | None = None,
) -> tuple[object, dict]:
    """
    Initialize the MediaPipe video pose landmarker and extract poses at ~10 FPS.

    Returns:
        (landmarker, pose_data)
    """
    landmarker = initialize_pose_model_new(
        model_complexity=model_complexity,
        is_video=True,
    )
    pose_data = extract_all_poses(
        video_path=video_path,
        landmarker=landmarker,
        target_fps=10,
        step=None,
        target_width=target_width,
        max_frames=max_frames,
    )
    return landmarker, pose_data


def draw_skeleton_on_frame(
    frame_bgr: np.ndarray,
    mp_lms: list[dict] | None,
    thickness_scale: float = 1.0,
) -> np.ndarray:
    """Return a copy of `frame_bgr` with a high-visibility pose skeleton drawn on it."""
    vis = frame_bgr.copy()
    if not mp_lms:
        return vis

    h, w = vis.shape[:2]
    base_unit = max(1.0, min(w, h) / 400.0) * thickness_scale

    outer_line_w = max(2, int(round(3.2 * base_unit)))
    inner_line_w = max(1, int(round(1.8 * base_unit)))
    outer_pt_r = max(3, int(round(4.2 * base_unit)))
    inner_pt_r = max(2, int(round(2.5 * base_unit)))

    pts = [(int(round(lm["x"] * w)), int(round(lm["y"] * h))) for lm in mp_lms]

    for a, b in POSE_EDGES:
        if a < len(pts) and b < len(pts):
            start_pt, end_pt = pts[a], pts[b]
            # Dark outline + bright cyan/yellow core stands out against light walls & clothes
            cv2.line(vis, start_pt, end_pt, (0, 0, 0), outer_line_w, cv2.LINE_AA)
            cv2.line(vis, start_pt, end_pt, (0, 220, 255), inner_line_w, cv2.LINE_AA)

    for px, py in pts:
        cv2.circle(vis, (px, py), outer_pt_r, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, (px, py), inner_pt_r, (0, 255, 80), -1, cv2.LINE_AA)

    return vis


def save_skeleton_video_10fps(
    video_path: str,
    pose_data: dict,
    output_path: str,
    fourcc_str: str = "mp4v",
) -> None:
    """
    Write an output video containing only the sampled ~10 FPS frames with the skeleton overlaid.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video at {video_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = float(pose_data.get("effective_fps", 10.0))
    landmarks_2d = pose_data["landmarks_2d"]
    sampled_indices = set(pose_data["frame_indices"])

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*fourcc_str),
        out_fps,
        (w, h),
    )

    frame_idx = 0
    try:
        while cap.isOpened():
            if not cap.grab():
                break
            if frame_idx in sampled_indices:
                ret, frame = cap.retrieve()
                if not ret:
                    break
                annotated = draw_skeleton_on_frame(frame, landmarks_2d.get(frame_idx))
                writer.write(annotated)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    print(f"Saved 10 FPS pose video to: {output_path}")


def preview_pose_frames_grid(
    video_path: str,
    pose_data: dict,
    n_samples: int = 6,
    max_cols: int = 2,
    thickness_scale: float = 1.6,
) -> None:
    """Display a grid of sampled frames with high-visibility skeletons in a notebook."""
    indices = pose_data["frame_indices"]
    if not indices:
        print("No processed frames to display.")
        return

    chosen = np.linspace(0, len(indices) - 1, min(n_samples, len(indices)), dtype=int)
    chosen_indices = [indices[i] for i in chosen]

    rows = int(np.ceil(len(chosen_indices) / max_cols))
    fig, axes = plt.subplots(rows, max_cols, figsize=(7.5 * max_cols, 5.2 * rows), squeeze=False)

    cap = cv2.VideoCapture(str(video_path))
    try:
        for i, f_idx in enumerate(chosen_indices):
            r, c = divmod(i, max_cols)
            ax = axes[r][c]
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if not ok:
                ax.set_title(f"Frame {f_idx} (unreadable)")
                ax.axis("off")
                continue

            vis = draw_skeleton_on_frame(
                frame,
                pose_data["landmarks_2d"].get(f_idx),
                thickness_scale=thickness_scale,
            )
            ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            ax.set_title(f"Frame {f_idx}")
            ax.axis("off")

        for j in range(len(chosen_indices), rows * max_cols):
            r, c = divmod(j, max_cols)
            axes[r][c].axis("off")
    finally:
        cap.release()

    plt.tight_layout()
    plt.show()
