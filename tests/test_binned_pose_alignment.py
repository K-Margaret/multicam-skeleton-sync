"""Check bin boundaries and both directions of the held-out projection."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_binned_pose_alignment import compare_poses, quartile_labels
from extract_binned_mediapipe import frame_bins


class BinnedPoseAlignmentTests(unittest.TestCase):
    def test_bins_cover_each_frame_once(self):
        self.assertEqual(frame_bins(765, 24., 2.),
                         [(start, min(start + 48, 765)) for start in range(0, 765, 48)])
        self.assertEqual(frame_bins(765, 24., 5.)[-1], (720, 765))
        self.assertEqual(quartile_labels(np.arange(8.)),
                         ["still", "still", "middle", "middle", "middle", "middle",
                          "moving", "moving"])

    def test_exact_rigid_pose_has_zero_heldout_error(self):
        rng = np.random.default_rng(42)
        source = rng.uniform([-0.8, -0.8, 3.], [0.8, 0.8, 5.], (4, 33, 3))
        rotation, _ = cv2.Rodrigues(np.array([.04, -.12, .02]))
        translation = np.array([.4, -.1, .2])
        target = source @ rotation.T + translation
        matrix = np.array([[900., 0., 640.], [0., 900., 360.], [0., 0., 1.]])
        matrices = {camera: matrix for camera in ("camera1", "camera2")}
        distortion = {camera: np.zeros(5) for camera in matrices}
        cache = {"camera1_camera_xyz": source, "camera2_camera_xyz": target}
        for camera, xyz in (("camera1", source), ("camera2", target)):
            uv, _ = cv2.projectPoints(xyz.reshape(-1, 3), np.zeros(3), np.zeros(3),
                                      matrix, np.zeros(5))
            cache[f"{camera}_uv"] = uv.reshape(4, 33, 2)
        pose = {"rotation": rotation, "translation": translation}
        scores = compare_poses(cache, cache, np.array([3]), np.ones((4, 33), bool),
                               pose, pose, matrices, distortion)
        self.assertLess(scores["local_own_combined_rms_px"], 1e-8)
        self.assertLess(scores["global_own_combined_rms_px"], 1e-8)
        self.assertLess(scores["local_holdout_3d_rms_m"], 1e-8)


if __name__ == "__main__":
    unittest.main()
