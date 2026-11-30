import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import matplotlib.pyplot as plt
import urllib.request
import glob, os

def build_approx_K(video_size):
    w, h = video_size
    fx = fy = float(w)  # standard pinhole approximation (~53° horizontal FOV)
    cx, cy = w / 2.0, h / 2.0
    K = np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    return K, dist_coeffs


def mp_cache_to_camera_coords(mp_cache, K, dist_coeffs, vis_thresh=0.5,
                              exclude_face=False):
    """
    Transforms all cached MediaPipe frames into 3D camera coordinates (meters).
    When exclude_face is true, PnP uses only body joints 11-32.
    Returns a dict keyed by original frame index.
    """
    w, h = mp_cache["video_size"]
    reproj_thresh = max(8.0, 0.015 * w)  # scales tolerance with video resolution

    cam_coords = {}
    reproj_errors = {}

    for idx in mp_cache["frame_indices"]:
        lms_2d = mp_cache["landmarks_2d"][idx]
        lms_world = mp_cache["landmarks_world"][idx]

        if lms_2d is None or lms_world is None:
            cam_coords[idx] = None
            reproj_errors[idx] = np.nan
            continue

        # Keep only clearly visible landmarks for a stable PnP fit
        valid = [i for i, lm in enumerate(lms_2d)
                 if lm["visibility"] > vis_thresh and (not exclude_face or i >= 11)]
        if len(valid) < 6:
            cam_coords[idx] = None
            reproj_errors[idx] = np.nan
            continue

        # convert mediapipe's normalized 2D coordinates into actual pixel coordinates
        img_pts = np.array(
            [[lms_2d[i]["x"] * w, lms_2d[i]["y"] * h] for i in valid],
            dtype=np.float64,
        )
        obj_pts = np.array(
            [[lms_world[i]["x"], lms_world[i]["y"], lms_world[i]["z"]] for i in valid],
            dtype=np.float64,
        )

        # Solve rotation (rvec) and translation (tvec) from MediaPipe world -> Camera frame
        # Ransac finds best 3D placements of the skeleton:
        #   - take 4-5 pairs of 2D and 3D points
        #   - compute R, t from only those pairs
        #   - test these R, t on the rest of the data
        
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts,
            img_pts,
            K,
            dist_coeffs,
            reprojectionError=reproj_thresh,
            flags=cv2.SOLVEPNP_EPNP,
        )

        # Reject failed fits or inverted solutions behind the camera (Z <= 0)
        if not success or tvec[2, 0] <= 0:
            cam_coords[idx] = None
            reproj_errors[idx] = np.nan
            continue

        # Refine with iterative PnP using the inliers for a smoother fit
        if inliers is not None and len(inliers) >= 4:
            inlier_idx = inliers.ravel()
            _, rvec, tvec = cv2.solvePnP(
                obj_pts[inlier_idx],
                img_pts[inlier_idx],
                K,
                dist_coeffs,
                rvec=rvec,
                tvec=tvec,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )

        R, _ = cv2.Rodrigues(rvec)
        all_world = np.array(
            [[lm["x"], lm["y"], lm["z"]] for lm in lms_world],
            dtype=np.float64,
        )
        points_cam = (R @ all_world.T).T + tvec.T  # shape: (33, 3) in meters

        # Compute mean 2D reprojection error on visible joints (sanity metric)
        proj_pts, _ = cv2.projectPoints(
            points_cam[valid], np.zeros((3, 1)), np.zeros((3, 1)), K, dist_coeffs
        )
        err = float(np.mean(np.linalg.norm(proj_pts.reshape(-1, 2) - img_pts, axis=1)))

        cam_coords[idx] = points_cam
        reproj_errors[idx] = err

    solved = sum(1 for v in cam_coords.values() if v is not None)
    mean_err = np.nanmean(list(reproj_errors.values()))
    print(f"Solved camera coordinates for {solved}/{len(cam_coords)} frames.")
    print(f"Average 2D reprojection error across solved frames: {mean_err:.2f} px")

    return cam_coords, reproj_errors
