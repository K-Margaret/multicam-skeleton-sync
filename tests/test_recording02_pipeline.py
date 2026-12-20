"""Synthetic geometry checks for three-camera fusion."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fusion.fuse_multicam import fuse_three


class Recording02FusionTests(unittest.TestCase):
  def test_three_camera_inverse_transform_and_visibility_average(self):
    body = np.zeros((4, 33, 3), float)
    body[:, :, 0] = np.arange(33)
    body[:, :, 2] = 4.
    angle = np.deg2rad(22)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                         [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    shift2 = np.array([1., -.5, .2])
    shift3 = np.array([-.7, .3, .4])
    cache = {"frames": np.arange(4), "fps": np.array(24.),
             "camera1_camera_xyz": body,
             "camera2_camera_xyz": body @ rotation.T + shift2,
             "camera3_camera_xyz": body + shift3,
             "camera1_visibility": np.ones((4, 33)),
             "camera2_visibility": np.full((4, 33), .8),
             "camera3_visibility": np.full((4, 33), .6)}
    cache["camera2_visibility"][0, 15] = .2
    transforms = {"camera2_global_3d_R": np.repeat(rotation[None], 4, axis=0),
                  "camera2_global_3d_t": np.repeat(shift2[None], 4, axis=0),
                  "camera3_global_3d_R": np.repeat(np.eye(3)[None], 4, axis=0),
                  "camera3_global_3d_t": np.repeat(shift3[None], 4, axis=0)}
    output = fuse_three(cache, transforms, "global_3d")
    assert np.allclose(output["fused_xyz"][:, 11:], body[:, 11:])
    assert output["observation_count"][0, 15] == 2
    assert np.all(output["observation_count"][:, :11] == 0)
    assert np.isnan(output["fused_xyz"][:, :11]).all()
