"""Geometry and missing-observation checks for skeleton fusion."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fusion.fuse_skeletons import fuse  # noqa: E402
from src.visualization.visualize_fused_trajectory import select_keyframes, skeleton_matrix  # noqa: E402


class FusionTests(unittest.TestCase):
    def test_inverse_transform_and_independent_visibility(self):
        camera1 = np.zeros((1, 33, 3))
        camera1[:, :, 2] = 2
        rotation = np.array([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
        translation = np.array([[1., 2., .5]])
        # Camera 2's observation of joint 11 is 20 cm farther in camera 1 X.
        aligned = camera1.copy()
        aligned[0, 11, 0] = .2
        camera2 = aligned @ rotation[0].T + translation[:, None, :]
        vis1 = np.ones((1, 33))
        vis2 = np.ones((1, 33))
        vis1[0, 11], vis2[0, 11] = .25, .75
        vis1[0, 12], vis2[0, 12] = .8, .2
        vis1[0, 13] = vis2[0, 13] = .1
        cache = {"camera1_camera_xyz": camera1, "camera2_camera_xyz": camera2,
                 "camera1_visibility": vis1, "camera2_visibility": vis2}
        result = fuse(cache, rotation, translation, min_visibility=.2)
        self.assertAlmostEqual(result["fused_xyz"][0, 11, 0], .15)
        self.assertEqual(result["observation_count"][0, 11], 2)
        self.assertAlmostEqual(result["paired_residual_m"][0, 11], .2)
        self.assertEqual(result["observation_count"][0, 12], 2)
        self.assertTrue(np.isnan(result["fused_xyz"][0, 13]).all())
        self.assertTrue(np.isnan(result["fused_xyz"][0, :11]).all())

    def test_one_camera_survives_missing_transform(self):
        camera1 = np.zeros((1, 33, 3))
        camera1[:, :, 2] = 2
        cache = {"camera1_camera_xyz": camera1,
                 "camera2_camera_xyz": camera1.copy(),
                 "camera1_visibility": np.ones((1, 33)),
                 "camera2_visibility": np.ones((1, 33))}
        result = fuse(cache, np.full((1, 3, 3), np.nan),
                      np.full((1, 3), np.nan))
        self.assertEqual(result["observation_count"][0, 11], 1)
        np.testing.assert_array_equal(result["fused_xyz"][0, 11], camera1[0, 11])

    def test_matrix_interpolates_missing_joint_coordinate(self):
        xyz = np.ones((4, 33, 3))
        xyz[1:3, 11, 0] = np.nan
        xyz[3, 11, 0] = 4.
        matrix, mask = skeleton_matrix(xyz)
        np.testing.assert_allclose(matrix[:, 0], [1., 2., 3., 4.])
        self.assertFalse(mask[1, 0])
        xyz[:, 12, 1] = np.nan
        with self.assertRaises(ValueError):
            skeleton_matrix(xyz)

    def test_keyframes_cover_endpoints_and_spatial_extremes(self):
        path = np.column_stack((np.sin(np.linspace(0, 2 * np.pi, 101)),
                                np.cos(np.linspace(0, 2 * np.pi, 101))))
        indices = select_keyframes(path, count=8)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 100)
        self.assertEqual(len(indices), len(set(indices)))
        self.assertTrue(any(20 <= index <= 30 for index in indices))
        self.assertTrue(any(70 <= index <= 80 for index in indices))


if __name__ == "__main__":
    unittest.main()
