"""Check which joints enter the per-camera rotation/translation fit."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mediapipe_pose import mp_cache_to_camera_coords


class CameraPnPTests(unittest.TestCase):
    def test_no_face_excludes_face_from_ransac_and_refinement(self):
        world = [{"x": (i % 6) * 0.1, "y": (i // 6) * 0.1, "z": 0.01 * i}
                 for i in range(33)]
        pixels = [{"x": 0.3 + 0.01 * (i % 6),
                   "y": 0.3 + 0.01 * (i // 6), "visibility": 1.0}
                  for i in range(33)]
        cache = {"video_size": (640, 480), "frame_indices": [0],
                 "landmarks_2d": {0: pixels}, "landmarks_world": {0: world}}
        K = np.array([[600., 0., 320.], [0., 600., 240.], [0., 0., 1.]])
        seen = []

        def ransac(object_points, image_points, *args, **kwargs):
            seen.append(object_points.copy())
            return True, np.zeros((3, 1)), np.array([[0.], [0.], [5.]]), np.arange(
                len(object_points)).reshape(-1, 1)

        def refine(object_points, image_points, *args, **kwargs):
            seen.append(object_points.copy())
            return True, np.zeros((3, 1)), np.array([[0.], [0.], [5.]])

        with patch("mediapipe_pose.cv2.solvePnPRansac", side_effect=ransac), \
             patch("mediapipe_pose.cv2.solvePnP", side_effect=refine):
            coords, _ = mp_cache_to_camera_coords(cache, K, np.zeros(5),
                                                   exclude_face=True)

        self.assertEqual(len(seen), 2)
        expected = np.array([[p["x"], p["y"], p["z"]] for p in world[11:]])
        for used in seen:
            np.testing.assert_array_equal(used, expected)
        self.assertEqual(coords[0].shape, (33, 3))


if __name__ == "__main__":
    unittest.main()
