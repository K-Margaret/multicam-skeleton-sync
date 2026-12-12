"""Synthetic checks for rigid camera registration with mislabeled joints."""

import sys
import unittest
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.registration.rigid_registration import (
    estimate_joint_offsets, fit_rigid, fit_rigid_icp, fit_rigid_ransac,
    gaussian_smooth_joints,
    normalize_skeleton_scale_per_frame,
    mean_inlier_frame_poses, rotation_angle_deg, rotation_identity_distance,
)


class RigidRegistrationTests(unittest.TestCase):
    def test_inlier_frame_mean_rejects_bad_poses_and_returns_proper_rotation(self):
        rng = np.random.default_rng(42)
        true_rotation, _ = cv2.Rodrigues(np.array([.08, -.12, .03]))
        true_translation = np.array([.5, -.2, .15])
        rotations = np.stack([
            cv2.Rodrigues(rng.normal(scale=.008, size=3))[0] @ true_rotation
            for _ in range(60)])
        translations = true_translation + rng.normal(scale=.008, size=(60, 3))
        bad_rotation, _ = cv2.Rodrigues(np.array([0., .9, 0.]))
        rotations[::10] = bad_rotation @ true_rotation
        translations[::10] += np.array([1.5, 0., 0.])

        result = mean_inlier_frame_poses(rotations, translations)
        self.assertLess(rotation_angle_deg(result["rotation"], true_rotation), 1.)
        np.testing.assert_allclose(result["translation"], true_translation, atol=.02)
        self.assertTrue(np.all(~result["accepted_frames"][::10]))
        self.assertAlmostEqual(result["determinant"], 1., places=10)
        self.assertLess(result["orthogonality_error"], 1e-10)
        self.assertLess(rotation_identity_distance(result["rotation"], true_rotation), .025)
        self.assertAlmostEqual(rotation_identity_distance(true_rotation, true_rotation), 0.)

    def test_ransac_recovers_pose_despite_outliers(self):
        rng = np.random.default_rng(17)
        source = rng.normal(size=(70, 3))
        angle = 0.42
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0],
                             [0, 0, 1]])
        translation = np.array([0.4, -0.2, 0.7])
        target = source @ rotation.T + translation
        target += rng.normal(scale=0.003, size=target.shape)
        target[::6] += rng.normal(scale=0.8, size=target[::6].shape)

        fitted = fit_rigid_ransac(source, target, threshold_m=0.025,
                                  iterations=1000, seed=3)
        self.assertGreaterEqual(fitted["inliers"].sum(), 55)
        np.testing.assert_allclose(fitted["rotation"], rotation, atol=0.01)
        np.testing.assert_allclose(fitted["translation"], translation, atol=0.01)

    def test_rejects_collinear_joints(self):
        source = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        with self.assertRaises(ValueError):
            fit_rigid(source, source + 1)

    def test_icp_matches_unlabeled_points_within_each_frame(self):
        rng = np.random.default_rng(29)
        source = rng.normal(size=(8, 24, 3))
        angle = 0.35
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0],
                             [0, 0, 1]])
        translation = np.array([0.6, -0.15, 0.4])
        target = source @ rotation.T + translation
        target += rng.normal(scale=0.002, size=target.shape)
        target = np.stack([frame[rng.permutation(len(frame))] for frame in target])
        source_mask = np.ones(source.shape[:2], dtype=bool)
        target_mask = np.ones(target.shape[:2], dtype=bool)
        initial_angle = 0.32
        initial_rotation = np.array([[np.cos(initial_angle), -np.sin(initial_angle), 0],
                                     [np.sin(initial_angle), np.cos(initial_angle), 0],
                                     [0, 0, 1]])
        result = fit_rigid_icp(
            source, target, source_mask, target_mask,
            initial_rotation=initial_rotation,
            initial_translation=translation + [0.04, -0.03, 0.02],
            max_distance_m=0.2,
        )
        np.testing.assert_allclose(result["rotation"], rotation, atol=0.005)
        np.testing.assert_allclose(result["translation"], translation, atol=0.005)
        self.assertGreater(result["history"][-1]["used_pairs"], 100)

    def test_grouped_icp_matches_only_within_body_parts(self):
        rng = np.random.default_rng(53)
        source = rng.normal(size=(8, 10, 3))
        angle = 0.2
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0],
                             [0, 0, 1]])
        translation = np.array([0.4, -0.1, 0.2])
        target = source @ rotation.T + translation
        for frame in target:
            frame[:5] = frame[rng.permutation(5)]
            frame[5:] = frame[5 + rng.permutation(5)]
        mask = np.ones(source.shape[:2], dtype=bool)
        result = fit_rigid_icp(
            source, target, mask, mask,
            initial_rotation=rotation,
            initial_translation=translation + [0.01, -0.01, 0.01],
            joint_groups={"part_a": list(range(5)), "part_b": list(range(5, 10))},
            max_distance_m=0.2,
        )
        np.testing.assert_allclose(result["rotation"], rotation, atol=1e-10)
        np.testing.assert_allclose(result["translation"], translation, atol=1e-10)
        with self.assertRaises(ValueError):
            fit_rigid_icp(source, target, mask, mask,
                          initial_rotation=rotation,
                          initial_translation=translation,
                          joint_groups={"a": [0, 1], "b": [1, 2]})

    def test_per_frame_scale_matches_body_size_and_preserves_center(self):
        rng = np.random.default_rng(31)
        source = rng.normal(size=(3, 15, 3))
        actual_scales = np.array([0.8, 1.1, 1.3])
        target = source * actual_scales[:, None, None] + np.array([2.0, -1.0, 0.5])
        mask = np.ones((3, 15), dtype=bool)
        result = normalize_skeleton_scale_per_frame(source, target, mask)
        np.testing.assert_allclose(result["scales"], actual_scales, atol=1e-12)
        np.testing.assert_allclose(result["normalized"].mean(axis=1),
                                   source.mean(axis=1), atol=1e-12)
        normalized_size = np.sqrt(np.mean(np.sum(
            (result["normalized"] - result["normalized"].mean(axis=1)[:, None]) ** 2,
            axis=2), axis=1))
        np.testing.assert_allclose(normalized_size, result["target_sizes"], atol=1e-12)

    def test_gaussian_smoothing_reduces_independent_joint_jitter(self):
        rng = np.random.default_rng(43)
        frames = np.arange(120, dtype=float)
        true = np.stack([frames * 0.01, np.sin(frames / 35),
                         np.ones_like(frames)], axis=1)[:, None, :]
        noisy = true + rng.normal(scale=0.04, size=true.shape)
        smoothed = gaussian_smooth_joints(noisy, 1.5)
        self.assertLess(np.mean((smoothed - true) ** 2),
                        np.mean((noisy - true) ** 2))
        np.testing.assert_allclose(gaussian_smooth_joints(noisy, 0), noisy)

    def test_bounded_joint_offset_ignores_outlying_frames(self):
        rng = np.random.default_rng(47)
        source = rng.normal(size=(40, 9, 3))
        actual_offset = np.zeros((9, 3))
        actual_offset[4] = [0.025, -0.01, 0.0]
        target = source + actual_offset
        target += rng.normal(scale=0.002, size=target.shape)
        target[::8, 4] += 0.5
        mask = np.ones((40, 9), dtype=bool)
        result = estimate_joint_offsets(source, target, mask, np.eye(3),
                                        np.zeros(3), max_shift_m=0.03)
        np.testing.assert_allclose(result[4], actual_offset[4], atol=0.002)
        self.assertLessEqual(np.linalg.norm(result[4]), 0.03 + 1e-12)


if __name__ == "__main__":
    unittest.main()
