"""Geometry checks for raw-pose rotation followed by target placement."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.raw_pose_rotation_transfer import (evaluate, fit_origin_rotation,
                                                     fit_origin_rotation_ransac,
                                                     placement_translation)


class RawPoseRotationTransferTests(unittest.TestCase):
  def test_ransac_rotation_rejects_bad_joint_estimates(self):
    rng = np.random.default_rng(42)
    source = rng.normal(scale=.25, size=(30, 3))
    angle = np.deg2rad(28)
    expected = np.array([[np.cos(angle), -np.sin(angle), 0.],
                         [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    target = source @ expected.T + rng.normal(scale=.002, size=(30, 3))
    target[::5] += rng.normal(scale=.6, size=(6, 3))
    fitted = fit_origin_rotation_ransac(source, target,
                                        threshold_m=.05, iterations=200, seed=7)
    self.assertGreaterEqual(fitted['inliers'].sum(), 23)
    self.assertLess(np.linalg.norm(fitted['rotation'] - expected), .03)
    np.testing.assert_allclose(fitted['rotation'] @ fitted['rotation'].T,
                               np.eye(3), atol=1e-12)
    self.assertAlmostEqual(np.linalg.det(fitted['rotation']), 1., places=12)

  def test_origin_rotation_and_target_placement_project_exactly(self):
    with TemporaryDirectory() as directory:
      self.check_exact_projection(Path(directory))

  def check_exact_projection(self, tmp_path):
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(33, 3)) * .2
    raw[23:25] = 0
    angle = np.deg2rad(28)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    worlds = {"camera1": raw,
              "camera2": raw @ rotation.T,
              "camera3": raw @ rotation.T}
    placements = {"camera1": np.array([-.3, .1, 3.]),
                  "camera2": np.array([.4, -.2, 4.]),
                  "camera3": np.array([.2, .3, 5.])}
    matrix = np.array([[800., 0, 320.], [0, 800., 240.], [0, 0, 1.]])
    pose = {"frames": np.arange(2), "fps": np.array(24.)}
    for camera, world in worlds.items():
        placed = world + placements[camera]
        image, _ = cv2.projectPoints(placed, np.zeros(3), np.zeros(3),
                                     matrix, np.zeros(5))
        pose[f"{camera}_world_xyz"] = np.repeat(world[None], 2, axis=0)
        pose[f"{camera}_camera_xyz"] = np.repeat(placed[None], 2, axis=0)
        pose[f"{camera}_uv"] = np.repeat(image.reshape(1, 33, 2), 2, axis=0)
        pose[f"{camera}_visibility"] = np.ones((2, 33))
        np.save(tmp_path / f"{camera}_K.npy", matrix)
        np.save(tmp_path / f"{camera}_dist.npy", np.zeros(5))
    result = evaluate(pose, tmp_path)
    self.assertTrue(np.allclose(result["camera1_to_camera2_R"], rotation))
    self.assertLess(np.nanmax(result["camera1_to_camera2_joint_error_px"]), 1e-10)
    self.assertLess(np.nanmax(result["camera2_to_camera1_joint_error_px"]), 1e-10)
    self.assertTrue(np.allclose(result["camera2_placement_t"], placements["camera2"]))


  def test_origin_rotation_does_not_fit_a_translation(self):
    source = np.array([[1., 0, 0], [0, 2., 0], [0, 0, 3.]])
    target = source + np.array([3., 0, 0])
    rotation = fit_origin_rotation(source, target)
    self.assertFalse(np.allclose(source @ rotation.T, target))
    with self.assertRaisesRegex(ValueError, "not translation-only"):
      placement_translation(source, target + np.arange(3)[:, None],
                            np.ones(3, bool))


if __name__ == "__main__":
    unittest.main()
