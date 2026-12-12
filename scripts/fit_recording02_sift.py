"""Add fixed-camera 2D SIFT stereo R/T estimates to recording02 RT fits."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from extract_recording02_poses import ROOT, video_paths
from estimate_stereo_pose_2d import fit_essential_pose, knn_ratio_matches
from evaluate_stereo_pose_projection import fit_translation_scale


def pair_matches(video1, video2, frames, width=960, max_features=1400):
    captures = [cv2.VideoCapture(str(video)) for video in (video1, video2)]
    sift = cv2.SIFT_create(nfeatures=max_features)
    first, second = [], []
    try:
        for frame in frames:
            keypoints, descriptors, scales = [], [], []
            for capture in captures:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f"SIFT cannot decode frame {frame}")
                scale = min(1., width / image.shape[1])
                small = cv2.resize(image, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                key, desc = sift.detectAndCompute(gray, None)
                keypoints.append(key)
                descriptors.append(desc)
                scales.append(scale)
            matches = sorted(knn_ratio_matches(*descriptors, .75),
                             key=lambda match: match.distance)[:150]
            first.extend(np.array(keypoints[0][m.queryIdx].pt) / scales[0]
                         for m in matches)
            second.extend(np.array(keypoints[1][m.trainIdx].pt) / scales[1]
                          for m in matches)
            print(f"SIFT frame {frame}: {len(matches)} matches", flush=True)
    finally:
        for capture in captures:
            capture.release()
    return {"camera1": np.asarray(first), "camera2": np.asarray(second)}


def add_sift(cache, transforms, calibration, stride=48):
    with np.load(cache) as data:
        poses = {key: data[key] for key in data.files}
    with np.load(transforms) as data:
        saved = {key: data[key] for key in data.files}
    summary_path = transforms.with_suffix(".json")
    summary = json.loads(summary_path.read_text())
    videos = video_paths("rt")
    selected_frames = np.arange(0, len(poses["frames"]), stride)
    for camera in ("camera2", "camera3"):
        pairs = pair_matches(videos["camera1"], videos[camera], selected_frames)
        if len(pairs["camera1"]) < 8:
            raise RuntimeError(f"Too few SIFT correspondences for {camera}")
        matrices = {"camera1": np.load(calibration / "camera1_K.npy"),
                    "camera2": np.load(calibration / f"{camera}_K.npy")}
        distortion = {"camera1": np.load(calibration / "camera1_dist.npy"),
                      "camera2": np.load(calibration / f"{camera}_dist.npy")}
        fit = fit_essential_pose(pairs, np.ones(len(pairs["camera1"]), bool),
                                 matrices, distortion, threshold_px=3., max_iters=3000)
        mask = poses[f"fit_mask_1{camera[-1]}"]
        scale = fit_translation_scale(poses["camera1_camera_xyz"],
                                      poses[f"{camera}_camera_xyz"], mask,
                                      fit["rotation"], fit["translation_unit"])
        translation = scale * fit["translation_unit"]
        count = len(poses["frames"])
        saved[f"{camera}_global_2d_sift_R"] = np.repeat(fit["rotation"][None], count, axis=0)
        saved[f"{camera}_global_2d_sift_t"] = np.repeat(translation[None], count, axis=0)
        residual = np.linalg.norm(poses["camera1_camera_xyz"] @ fit["rotation"].T
                                  + translation - poses[f"{camera}_camera_xyz"], axis=2)
        details = {"sift_matches": len(pairs["camera1"]),
                   "ransac_inliers": fit["ransac_inliers"],
                   "positive_depth_matches": fit["positive_depth"],
                   "metric_scale_m_from_3d": scale,
                   "paired_median_residual_m": float(np.median(residual[mask]))}
        details["quality_flag"] = ("poor_alignment" if details["paired_median_residual_m"] > .5
                                   else "inspect_against_3d")
        summary["camera_pairs"][f"camera1_to_{camera}"]["global_2d_sift"] = details
        print(f"{camera}: {json.dumps(details)}", flush=True)
    np.savez_compressed(transforms, **saved)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs/recording02/poses/rt.npz")
    parser.add_argument("--transforms", type=Path,
                        default=ROOT / "outputs/recording02/transforms/rt.npz")
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "outputs/recording02/calibration")
    parser.add_argument("--stride", type=int, default=48)
    args = parser.parse_args()
    add_sift(args.cache, args.transforms, args.calibration, args.stride)


if __name__ == "__main__":
    main()
