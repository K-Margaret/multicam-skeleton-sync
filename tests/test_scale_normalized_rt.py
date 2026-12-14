"""Check body-scale normalization without changing camera-space body location."""

import unittest

import numpy as np

from src.registration.scale_normalized_rt import CAMERAS, median_body_bone_m, normalize_pose


class ScaleNormalizedRTTests(unittest.TestCase):
    def test_reference_cameras_match_their_corresponding_subject_sizes(self):
        rng = np.random.default_rng(7)
        body = rng.normal(0, .2, (12, 33, 3))
        body[:, :, 2] += 4.
        reference, subject = {}, {}
        for camera, ref_factor, j_factor in zip(
                CAMERAS, (1., 1.8, .7), (1.2, .9, 1.4)):
            reference[f"{camera}_camera_xyz"] = body * ref_factor
            subject[f"{camera}_camera_xyz"] = body * j_factor
            reference[f"{camera}_visibility"] = np.ones((12, 33))
            subject[f"{camera}_visibility"] = np.ones((12, 33))
        targets = {camera: median_body_bone_m(subject, camera) for camera in CAMERAS}
        matched, details = normalize_pose(reference, targets)
        for camera in CAMERAS:
            self.assertAlmostEqual(median_body_bone_m(matched, camera), targets[camera])
            self.assertAlmostEqual(details[camera]["target_median_bone_m"],
                                   targets[camera])
        self.assertNotAlmostEqual(targets["camera1"], targets["camera2"])

    def test_equalizes_size_and_preserves_per_frame_body_centers(self):
        rng = np.random.default_rng(42)
        body = rng.normal(0, .2, (12, 33, 3))
        body[:, :, 2] += 4.
        pose = {}
        for camera, factor in zip(CAMERAS, (1., 1.8, .7)):
            center = body[:, 11:].mean(axis=1)
            pose[f"{camera}_camera_xyz"] = center[:, None] + factor * (
                body - center[:, None])
            pose[f"{camera}_visibility"] = np.ones((12, 33))
        target = median_body_bone_m(pose, "camera1")
        normalized, details = normalize_pose(pose, target)
        for camera, expected in zip(CAMERAS, (1., 1 / 1.8, 1 / .7)):
            self.assertAlmostEqual(details[camera]["scale_factor"], expected)
            self.assertAlmostEqual(median_body_bone_m(normalized, camera), target)
            np.testing.assert_allclose(
                normalized[f"{camera}_camera_xyz"][:, 11:].mean(axis=1),
                pose[f"{camera}_camera_xyz"][:, 11:].mean(axis=1), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
