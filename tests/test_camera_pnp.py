"""Check which joints enter the per-camera rotation/translation fit."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pose.mediapipe_pose import mp_cache_to_camera_coords


class CameraPnPTests(unittest.TestCase):
    def test_translation_only_recovers_camera_position_without_rotating_pose(self):
        xyz = np.array([[(i % 6 - 2.5) * .12, (i // 6 - 2) * .11,
                         (i % 5) * .035] for i in range(33)])
        translation = np.array([.18, -.12, 3.2])
        K = np.array([[650., 0., 320.], [0., 650., 240.], [0., 0., 1.]])
        projected, _ = cv2.projectPoints(xyz + translation, np.zeros(3),
                                         np.zeros(3), K, np.zeros(5))
        pixels = projected.reshape(-1, 2)
        cache = {"video_size": (640, 480), "frame_indices": [0],
                 "landmarks_2d": {0: [
                     {"x": u / 640, "y": v / 480, "visibility": 1.}
                     for u, v in pixels]},
                 "landmarks_world": {0: [
                     {"x": x, "y": y, "z": z} for x, y, z in xyz]}}
        placed, error = mp_cache_to_camera_coords(
            cache, K, np.zeros(5), exclude_face=True,
            placement="translation_only")
        np.testing.assert_allclose(placed[0], xyz + translation, atol=1e-5)
        self.assertLess(error[0], 1e-4)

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

        with patch("src.pose.mediapipe_pose.cv2.solvePnPRansac", side_effect=ransac), \
             patch("src.pose.mediapipe_pose.cv2.solvePnP", side_effect=refine):
            coords, _ = mp_cache_to_camera_coords(cache, K, np.zeros(5),
                                                   exclude_face=True)

        self.assertEqual(len(seen), 2)
        expected = np.array([[p["x"], p["y"], p["z"]] for p in world[11:]])
        for used in seen:
            np.testing.assert_array_equal(used, expected)
        self.assertEqual(coords[0].shape, (33, 3))


if __name__ == "__main__":
    unittest.main()
