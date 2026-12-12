"""Check that optical-axis motion is distinguished from sideways motion."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.plot_unified_alignment_errors import detect_depth_motion


class DepthMotionTests(unittest.TestCase):
    def test_detects_depth_motion_but_not_lateral_motion(self):
        frames = 100
        points = np.zeros((frames, 17, 3))
        points[:, 11:13, 1] = 1.0  # Shoulder-to-hip torso length: one unit.
        time = np.arange(frames)
        points[:, :, 2] = np.clip((time - 20) / 10, 0, 2)[:, None]
        points[:, :, 0] = np.clip((time - 60) / 10, 0, 2)[:, None]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.npz"
            np.savez(path, camera1_xyz=points, camera2_xyz=points,
                     valid=np.ones((frames, 17), dtype=bool))
            result = detect_depth_motion(path, fps=10)
        for camera in ("camera1", "camera2"):
            mask = result[camera]["mask"]
            self.assertTrue(mask[25:35].all())
            self.assertFalse(mask[65:75].any())


if __name__ == "__main__":
    unittest.main()
