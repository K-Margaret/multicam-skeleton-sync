"""The shared fusion helper handles occlusion and invalid coordinates."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fusion.skeleton_fusion import visibility_weighted_average


class VisibilityFusionTests(unittest.TestCase):
    def test_weighted_average_and_missing_joints(self):
        points = np.array([[[[0., 0., 2.], [1., 0., 2.], [np.nan, 0., 2.]]],
                           [[[2., 0., 2.], [3., 0., 2.], [5., 0., 2.]]]])
        weights = np.array([[[1., 1., 0.]], [[3., 0., 0.]]])
        fused, count = visibility_weighted_average(points, weights)
        np.testing.assert_allclose(fused[0, 0], [1.5, 0., 2.])
        np.testing.assert_allclose(fused[0, 1], [1., 0., 2.])
        self.assertTrue(np.isnan(fused[0, 2]).all())
        np.testing.assert_array_equal(count[0], [2, 1, 0])


if __name__ == "__main__":
    unittest.main()
