"""Synthetic checks for calibrated 2D stereo pose and k-neighbor filtering."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.registration.estimate_stereo_pose_2d import fit_essential_pose, knn_ratio_matches
from src.registration.rigid_registration import rotation_angle_deg


class StereoPose2DTests(unittest.TestCase):
    def test_essential_pose_recovers_camera_rotation_with_outliers(self):
        rng = np.random.default_rng(7)
        world = rng.uniform([-1.5, -1., 4.], [1.5, 1., 9.], size=(300, 3))
        rotation, _ = cv2.Rodrigues(np.array([.02, -.17, .01]))
        translation = np.array([.8, .04, .1])
        matrix = np.array([[900., 0., 640.], [0., 900., 360.], [0., 0., 1.]])
        first = (world[:, :2] / world[:, 2, None]) * 900 + [640, 360]
        other = world @ rotation.T + translation
        second = (other[:, :2] / other[:, 2, None]) * 900 + [640, 360]
        first += rng.normal(0, .12, first.shape)
        second += rng.normal(0, .12, second.shape)
        second[:40] = rng.uniform([0, 0], [1280, 720], size=(40, 2))
        pairs = {"camera1": first, "camera2": second}
        fitted = fit_essential_pose(pairs, np.ones(len(first), bool),
                                    {camera: matrix for camera in ("camera1", "camera2")},
                                    {camera: np.zeros(5) for camera in ("camera1", "camera2")},
                                    threshold_px=1., max_iters=2000)
        self.assertLess(rotation_angle_deg(fitted["rotation"], rotation), 2.)
        self.assertGreater(fitted["ransac_inliers"], 230)

    def test_symmetric_two_neighbor_ratio_rejects_ambiguous_match(self):
        first = np.array([[0., 0.], [5., 5.]], np.float32)
        second = np.array([[.01, .01], [5.1, 5.1], [5.11, 5.11]], np.float32)
        matches = knn_ratio_matches(first, second, ratio=.75)
        self.assertEqual([(match.queryIdx, match.trainIdx) for match in matches], [(0, 0)])


if __name__ == "__main__":
    unittest.main()
