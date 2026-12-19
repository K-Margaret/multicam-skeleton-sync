"""Check own-view translation composition with moving subjects and rotated cameras."""

import unittest

import numpy as np

from src.analysis.plot_multicam_quality import project_direct_pair
from src.registration.compose_camera_translations import compose, own_view_translations


class ComposedCameraTranslationsTest(unittest.TestCase):
    def test_recovers_all_camera_pairs_with_rotation_and_one_bad_frame(self):
        frames = 30
        rng = np.random.default_rng(42)
        world = rng.normal(0, .05, (frames, 33, 3))
        world[:, 23] = (-.08, 0, 0)
        world[:, 24] = (.08, 0, 0)
        theta, phi = np.deg2rad(22), np.deg2rad(-13)
        r12 = np.array([[np.cos(theta), -np.sin(theta), 0],
                        [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        r13 = np.array([[np.cos(phi), 0, np.sin(phi)],
                        [0, 1, 0], [-np.sin(phi), 0, np.cos(phi)]])
        t12 = np.array([-.8, .2, .4])
        t13 = np.array([.5, -.1, .7])
        time = np.linspace(0, 1, frames)
        own1 = np.column_stack((.3 * np.sin(2 * np.pi * time),
                                .2 * time, np.full(frames, 3.)))
        own2 = own1 @ r12.T + t12
        own3 = own1 @ r13.T + t13
        own2[7] += (2, 0, 0)
        pose = {"frames": np.arange(frames), "fps": np.array(24.)}
        for camera, own in zip(("camera1", "camera2", "camera3"),
                               (own1, own2, own3)):
            pose[f"{camera}_world_xyz"] = world.copy()
            pose[f"{camera}_camera_xyz"] = world + own[:, None, :]
            pose[f"{camera}_visibility"] = np.ones((frames, 33))
        rotation_source = {"camera2_global_3d_R": r12[None],
                           "camera3_global_3d_R": r13[None]}

        arrays, details, _ = compose(pose, rotation_source)

        np.testing.assert_allclose(arrays["camera2_global_3d_t"][0], t12, atol=1e-12)
        np.testing.assert_allclose(arrays["camera3_global_3d_t"][0], t13, atol=1e-12)
        expected_23 = t13 - (r13 @ r12.T) @ t12
        np.testing.assert_allclose(arrays["camera2_to_camera3_global_t"],
                                   expected_23, atol=1e-12)
        self.assertLess(details["direct_vs_via_camera1_t23_difference_m"], 1e-12)
        self.assertLess(details["pairs"]["camera1_to_camera2"]["inlier_frames"],
                        frames)

    def test_rejects_pose_that_used_jointwise_rotation(self):
        pose = {"camera1_world_xyz": np.zeros((1, 33, 3)),
                "camera1_camera_xyz": np.broadcast_to((0., 0., 3.), (1, 33, 3)).copy(),
                "camera1_visibility": np.ones((1, 33))}
        pose["camera1_camera_xyz"][0, 11, 0] = .01
        with self.assertRaisesRegex(ValueError, "not translation-only"):
            own_view_translations(pose, "camera1")

    def test_direct_pair_projection_uses_inverse_for_reverse_direction(self):
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        translation = np.array([.3, -.2, .4])
        pairs = {"camera2_to_camera3_R": rotation,
                 "camera2_to_camera3_global_t": translation}
        matrix = np.array([[1000., 0., 500.], [0., 1000., 400.], [0., 0., 1.]])
        distortion = np.zeros(5)
        source = np.array([[[.2, .1, 3.]]])
        target = source @ rotation.T + translation
        forward, forward_valid = project_direct_pair(
            source, "camera2", "camera3", pairs, matrix, distortion)
        backward, backward_valid = project_direct_pair(
            target, "camera3", "camera2", pairs, matrix, distortion)
        self.assertTrue(forward_valid.all() and backward_valid.all())
        np.testing.assert_allclose(forward[0, 0],
                                   matrix[:2, :2] @ (target[0, 0, :2] / target[0, 0, 2])
                                   + matrix[:2, 2], atol=1e-10)
        np.testing.assert_allclose(backward[0, 0],
                                   matrix[:2, :2] @ (source[0, 0, :2] / source[0, 0, 2])
                                   + matrix[:2, 2], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
