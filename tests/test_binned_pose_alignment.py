"""Check bin boundaries and both directions of the held-out projection."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.analyze_binned_pose_alignment import (compare_poses, fit_and_score_all_frames,
                                           fit_sift_by_bin,
                                           quartile_labels)
from src.registration.rigid_registration import rotation_angle_deg, rotation_cosine
from src.pose.extract_binned_mediapipe import frame_bins


class BinnedPoseAlignmentTests(unittest.TestCase):
    def test_rotation_cosine_is_cosine_of_relative_3d_angle(self):
        rotation, _ = cv2.Rodrigues(np.array([0., 0., np.pi / 3]))
        self.assertAlmostEqual(rotation_cosine(rotation, np.eye(3)), .5)
        self.assertAlmostEqual(rotation_cosine(rotation, rotation), 1.)

    def test_bins_cover_each_frame_once(self):
        self.assertEqual(frame_bins(765, 24., 2.),
                         [(start, min(start + 48, 765)) for start in range(0, 765, 48)])
        self.assertEqual(frame_bins(765, 24., 5.)[-1], (720, 765))
        self.assertEqual(quartile_labels(np.arange(8.)),
                         ["still", "still", "middle", "middle", "middle", "middle",
                          "moving", "moving"])

    def test_exact_rigid_pose_has_zero_heldout_error(self):
        rng = np.random.default_rng(42)
        source = rng.uniform([-0.8, -0.8, 3.], [0.8, 0.8, 5.], (4, 33, 3))
        rotation, _ = cv2.Rodrigues(np.array([.04, -.12, .02]))
        translation = np.array([.4, -.1, .2])
        target = source @ rotation.T + translation
        matrix = np.array([[900., 0., 640.], [0., 900., 360.], [0., 0., 1.]])
        matrices = {camera: matrix for camera in ("camera1", "camera2")}
        distortion = {camera: np.zeros(5) for camera in matrices}
        cache = {"camera1_camera_xyz": source, "camera2_camera_xyz": target}
        for camera, xyz in (("camera1", source), ("camera2", target)):
            uv, _ = cv2.projectPoints(xyz.reshape(-1, 3), np.zeros(3), np.zeros(3),
                                      matrix, np.zeros(5))
            cache[f"{camera}_uv"] = uv.reshape(4, 33, 2)
        pose = {"rotation": rotation, "translation": translation}
        scores = compare_poses(cache, cache, np.array([3]), np.ones((4, 33), bool),
                               pose, pose, matrices, distortion)
        self.assertLess(scores["local_own_combined_rms_px"], 1e-8)
        self.assertLess(scores["global_own_combined_rms_px"], 1e-8)
        self.assertLess(scores["local_holdout_3d_rms_m"], 1e-8)
        fitted_global, all_rows, fitted_bins, _ = fit_and_score_all_frames(
            cache, cache, np.ones((4, 33), bool), [(0, 2), (2, 4)],
            matrices, distortion, threshold_m=.01, iterations=100,
            mode="continuous", seconds=2)
        np.testing.assert_allclose(fitted_global["rotation"], rotation, atol=1e-8)
        np.testing.assert_allclose(fitted_bins,
                                   np.broadcast_to(rotation, fitted_bins.shape), atol=1e-8)
        self.assertEqual([row["frames_fitted_and_scored"] for row in all_rows], [2, 2])
        self.assertLess(max(row["bin_all_frame_own_rms_px"] for row in all_rows), 1e-8)

    def test_sift_bin_pose_uses_training_frames_only(self):
        rng = np.random.default_rng(7)
        rotation, _ = cv2.Rodrigues(np.array([.03, -.12, .02]))
        translation = np.array([.5, .02, .08])
        matrix = np.array([[900., 0., 640.], [0., 900., 360.], [0., 0., 1.]])
        matrices = {camera: matrix for camera in ("camera1", "camera2")}
        distortion = {camera: np.zeros(5) for camera in matrices}
        first, second, frame_ids = [], [], []
        for frame in range(0, 96, 8):
            xyz = rng.uniform([-1., -1., 3.], [1., 1., 6.], (40, 3))
            other = xyz @ rotation.T + translation
            first.append(cv2.projectPoints(xyz, np.zeros(3), np.zeros(3),
                                            matrix, np.zeros(5))[0].reshape(-1, 2))
            second.append(cv2.projectPoints(other, np.zeros(3), np.zeros(3),
                                             matrix, np.zeros(5))[0].reshape(-1, 2))
            frame_ids.extend([frame] * len(xyz))
        pairs = {"camera1": np.concatenate(first), "camera2": np.concatenate(second),
                 "frame": np.array(frame_ids)}
        train = np.zeros(96, bool)
        train[:38] = True
        train[48:86] = True
        global_fit, rows = fit_sift_by_bin(
            pairs, [(0, 48), (48, 96)], train, matrices, distortion,
            threshold_px=1., ransac_iters=300)
        self.assertEqual(len(rows), 2)
        self.assertEqual([row["heldout_matches"] for row in rows], [40, 40])
        for row in rows:
            self.assertLess(rotation_angle_deg(row["R_12"], rotation), 1.)
            self.assertLess(row["bin_heldout_sampson_median_px"], 1.)
        self.assertLess(rotation_angle_deg(global_fit["rotation"], rotation), 1.)


if __name__ == "__main__":
    unittest.main()
