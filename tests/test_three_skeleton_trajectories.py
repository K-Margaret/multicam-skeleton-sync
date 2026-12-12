"""Check that three skeletons share one embedding and distinct gradients."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.visualization.render_three_skeleton_trajectories import (  # noqa: E402
    SOURCES, gradient_color, joint_embeddings,
)


class SharedTrajectoryTests(unittest.TestCase):
    def test_identical_skeletons_have_identical_joint_pca_coordinates(self):
        frames = np.arange(6, dtype=float)
        base = np.stack([frames[:, None] * np.arange(1, 67),
                         frames[:, None] * np.arange(1, 67) + 2,
                         frames[:, None] * np.arange(1, 67) - 3], axis=0)
        base[1] = base[0]
        output, explained = joint_embeddings(base, ("pca_2d", "pca_3d"), 42)
        for coordinates in output.values():
            np.testing.assert_allclose(coordinates[:, 0], coordinates[:, 1], atol=1e-10)
            self.assertTrue(np.isfinite(coordinates).all())
        self.assertEqual(len(explained), 3)

    def test_gradients_change_with_time_and_distinguish_sources(self):
        self.assertEqual(len({gradient_color(source, .5) for source in SOURCES}), 3)
        for source in SOURCES:
            self.assertNotEqual(gradient_color(source, 0), gradient_color(source, 1))


if __name__ == "__main__":
    unittest.main()
