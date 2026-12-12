"""Check translation scale and both cross-projection directions."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.evaluate_stereo_pose_projection import (cross_project, cross_project_framewise,
                                             fit_framewise_ransac,
                                             fit_translation_scale)


class StereoPoseProjectionTests(unittest.TestCase):
    def test_scale_and_bidirectional_projection(self):
        rng = np.random.default_rng(4)
        source = rng.uniform([-1., -1., 3.], [1., 1., 6.], (3, 33, 3))
        rotation, _ = cv2.Rodrigues(np.array([.01, -.18, .02]))
        direction = np.array([.97, .01, .23])
        direction /= np.linalg.norm(direction)
        translation = 1.8 * direction
        target = source @ rotation.T + translation
        mask = np.ones((3, 33), bool)
        self.assertAlmostEqual(fit_translation_scale(source, target, mask,
                                                      rotation, direction), 1.8)
        matrix = np.array([[800., 0., 640.], [0., 800., 360.], [0., 0., 1.]])
        matrices = {camera: matrix for camera in ("camera1", "camera2")}
        distortion = {camera: np.zeros(5) for camera in matrices}
        projected, positive = cross_project(source, target, rotation,
                                            translation, matrices, distortion)
        expected1 = source[:, :, :2] / source[:, :, 2, None] * 800 + [640, 360]
        expected2 = target[:, :, :2] / target[:, :, 2, None] * 800 + [640, 360]
        np.testing.assert_allclose(projected["camera1"], expected1, atol=1e-8)
        np.testing.assert_allclose(projected["camera2"], expected2, atol=1e-8)
        self.assertTrue(positive["camera1"].all() and positive["camera2"].all())
        fitted_r, fitted_t, inliers = fit_framewise_ransac(
            source, target, mask, threshold_m=.01, iterations=30)
        self.assertTrue((inliers == 33).all())
        np.testing.assert_allclose(fitted_r, np.broadcast_to(rotation, fitted_r.shape),
                                   atol=1e-8)
        np.testing.assert_allclose(fitted_t, np.broadcast_to(translation, fitted_t.shape),
                                   atol=1e-8)
        frame_projected, frame_positive = cross_project_framewise(
            source, target, fitted_r, fitted_t, matrices, distortion)
        for camera in ("camera1", "camera2"):
            np.testing.assert_allclose(frame_projected[camera], projected[camera], atol=1e-8)
            np.testing.assert_array_equal(frame_positive[camera], positive[camera])


if __name__ == "__main__":
    unittest.main()
