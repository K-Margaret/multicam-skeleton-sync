"""Check that pooled 3D matching never crosses a body-part boundary."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.registration.fit_body_part_ransac import PARTS, match_within_parts


class BodyPartRansacTests(unittest.TestCase):
    def test_nearby_points_in_other_parts_cannot_match(self):
        source = np.full((2, 33, 3), np.nan)
        target = np.full_like(source, np.nan)
        mask = np.zeros((2, 33), dtype=bool)
        coordinates = {11: [0., 0., 1.], 13: [0.01, 0., 1.],
                       14: [1., 0., 1.], 25: [2., 0., 1.]}
        for joint, point in coordinates.items():
            source[:, joint] = point
            target[:, joint] = point
            mask[:, joint] = True
        # The torso and arm targets are closer to the other part's source.
        target[:, 11, 0] = 0.01
        target[:, 13, 0] = 0.
        result = match_within_parts(source, target, mask, np.eye(3),
                                    np.zeros(3), max_distance_m=0.05)
        self.assertEqual(len(result["source"]), 8)
        membership = {joint: name for name, indices in PARTS.items()
                      for joint in indices}
        for source_joint, target_joint in zip(result["source_joint"],
                                              result["target_joint"]):
            self.assertEqual(membership[source_joint], membership[target_joint])
        np.testing.assert_array_equal(result["source_joint"],
                                      result["target_joint"])


if __name__ == "__main__":
    unittest.main()
