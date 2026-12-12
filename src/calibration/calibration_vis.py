import cv2
import matplotlib.pyplot as plt
import numpy as np


def _to_corners_n12(corners: np.ndarray) -> np.ndarray:
    """Ensure corners have shape (N, 1, 2) float32 for OpenCV drawing/math."""
    return np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)


def draw_corners_and_reprojection(
    bgr_frame: np.ndarray,
    pattern_size: tuple[int, int],
    objp: np.ndarray,
    detected_corners: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    show_reprojected: bool = True,
) -> tuple[np.ndarray, float]:
    """
    Draw detected chessboard corners and (optionally) reprojected 3D points onto a copy of a frame.

    Returns:
        vis_bgr, frame_mean_error_px
    """
    vis = bgr_frame.copy()
    det = _to_corners_n12(detected_corners)

    # OpenCV's drawChessboardCorners expects shape (N, 1, 2)
    cv2.drawChessboardCorners(vis, pattern_size, det, True)

    mean_err = 0.0
    if show_reprojected:
        proj, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, dist_coeffs)
        proj = _to_corners_n12(proj)

        # Compute per-corner Euclidean error
        errs = np.linalg.norm(det.reshape(-1, 2) - proj.reshape(-1, 2), axis=1)
        mean_err = float(np.mean(errs))

        # Draw reprojected points in red
        for pt in proj.reshape(-1, 2):
            px, py = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(vis, (px, py), radius=4, color=(0, 0, 255), thickness=-1)

    return vis, mean_err


def plot_calibration_views_grid(
    video_path: str,
    sampled_frame_indices: list[int],
    pattern_size: tuple[int, int],
    objpoints: list[np.ndarray],
    imgpoints: list[np.ndarray],
    results: dict,
    max_cols: int = 3,
    figsize_per_cell: tuple[float, float] = (5.5, 3.8),
) -> list[float]:
    """
    Display a grid of video frames showing detected corners (and reprojected points)
    for your collected calibration samples.

    Args:
        sampled_frame_indices: Frame index in `video_path` corresponding to each entry in `imgpoints`.
    """
    n_views = len(imgpoints)
    if n_views == 0:
        raise ValueError("No imgpoints to visualize.")
    if len(sampled_frame_indices) != n_views:
        raise ValueError(
            f"sampled_frame_indices length ({len(sampled_frame_indices)}) "
            f"!= imgpoints length ({n_views})."
        )

    K = results["camera_matrix"]
    dist = results["dist_coeffs"]
    rvecs = results["rvecs"]
    tvecs = results["tvecs"]

    # Read only the requested frames
    target_set = set(sampled_frame_indices)
    frames_by_idx: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    idx = 0
    try:
        while len(frames_by_idx) < len(target_set):
            ret, frame = cap.read()
            if not ret:
                break
            if idx in target_set:
                frames_by_idx[idx] = frame
            idx += 1
    finally:
        cap.release()

    rows = int(np.ceil(n_views / max_cols))
    fig, axes = plt.subplots(
        rows,
        max_cols,
        figsize=(figsize_per_cell[0] * max_cols, figsize_per_cell[1] * rows),
        squeeze=False,
    )

    per_view_errors: list[float] = []
    for i in range(n_views):
        r, c = divmod(i, max_cols)
        ax = axes[r][c]
        f_idx = sampled_frame_indices[i]

        if f_idx not in frames_by_idx:
            ax.set_title(f"Frame {f_idx} (not found)")
            ax.axis("off")
            per_view_errors.append(np.nan)
            continue

        vis_bgr, view_err = draw_corners_and_reprojection(
            bgr_frame=frames_by_idx[f_idx],
            pattern_size=pattern_size,
            objp=objpoints[i],
            detected_corners=imgpoints[i],
            camera_matrix=K,
            dist_coeffs=dist,
            rvec=rvecs[i],
            tvec=tvecs[i],
            show_reprojected=True,
        )
        per_view_errors.append(view_err)

        # Match your notebook's BGR -> RGB convention
        ax.imshow(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Sample #{i} (Frame {f_idx}) | Err: {view_err:.2f} px", fontsize=10)
        ax.set_xlabel("u [pixels]")
        ax.set_ylabel("v [pixels]")

    # Hide unused subplot cells
    for j in range(n_views, rows * max_cols):
        r, c = divmod(j, max_cols)
        axes[r][c].axis("off")

    plt.tight_layout()
    plt.show()
    return per_view_errors


def plot_raw_vs_undistorted_frame(
    video_path: str,
    frame_idx: int,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    alpha: float = 0.0,
) -> None:
    """Compare a single raw video frame side-by-side with its undistorted version."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    target_frame = None
    idx = 0
    try:
        while idx <= frame_idx:
            ret, frame = cap.read()
            if not ret:
                break
            if idx == frame_idx:
                target_frame = frame
                break
            idx += 1
    finally:
        cap.release()

    if target_frame is None:
        raise ValueError(f"Could not read frame {frame_idx} from {video_path}")

    h, w = target_frame.shape[:2]
    new_K, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), alpha, (w, h))
    undist = cv2.undistort(target_frame, camera_matrix, dist_coeffs, None, new_K)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.imshow(cv2.cvtColor(target_frame, cv2.COLOR_BGR2RGB))
    ax1.set_title(f"Raw Frame {frame_idx}")
    ax1.set_xlabel("u [pixels]")
    ax1.set_ylabel("v [pixels]")

    ax2.imshow(cv2.cvtColor(undist, cv2.COLOR_BGR2RGB))
    ax2.set_title(f"Undistorted Frame {frame_idx} (alpha={alpha})")
    ax2.set_xlabel("u [pixels]")
    ax2.set_ylabel("v [pixels]")

    plt.tight_layout()
    plt.show()