"""Checks for the raw-rotation filter used by the report comparison."""

import unittest

import numpy as np

from src.analysis.report_routes import filtered_mean


def around_z(degrees):
    angle = np.deg2rad(degrees)
    return np.array([[np.cos(angle), -np.sin(angle), 0.],
                     [np.sin(angle), np.cos(angle), 0.],
                     [0., 0., 1.]])


class FilteredRotationTests(unittest.TestCase):
    def test_outlying_frames_are_rejected_and_mean_is_proper_rotation(self):
        frames = np.stack([around_z(angle) for angle in
                           [*np.linspace(-2., 2., 20), 95., -100.]])
        mean, details = filtered_mean(frames, return_details=True)
        self.assertEqual(details['valid_frames'], 22)
        self.assertEqual(details['retained_frames'], 20)
        self.assertTrue(details['stabilized'])
        self.assertLessEqual(details['passes'], 10)
        np.testing.assert_allclose(mean @ mean.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(mean), 1., places=12)


if __name__ == '__main__':
    unittest.main()
