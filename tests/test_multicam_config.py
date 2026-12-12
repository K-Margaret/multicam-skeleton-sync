"""Video layouts resolve explicit camera inputs without recording-specific names."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.multicam_config import calibration_video_paths, video_paths


class VideoLayoutTests(unittest.TestCase):
    def test_manifest_paths_are_relative_to_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for name in ("a.mov", "b.mov", "c.mov", "ka.mov", "kb.mov", "kc.mov"):
                (base / name).touch()
            manifest = base / "videos.json"
            manifest.write_text(json.dumps({
                "calibration": {"camera1": "ka.mov", "camera2": "kb.mov",
                                "camera3": "kc.mov"},
                "sequences": {"walk": {"camera1": "a.mov", "camera2": "b.mov",
                                       "camera3": "c.mov"}}}))
            self.assertEqual(video_paths("walk", layout="manifest", manifest=manifest),
                             {"camera1": base / "a.mov", "camera2": base / "b.mov",
                              "camera3": base / "c.mov"})
            self.assertEqual(calibration_video_paths(layout="manifest", manifest=manifest)[
                "camera3"], base / "kc.mov")

    def test_camera_directory_layout_accepts_arbitrary_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "subject_7").mkdir()
            (base / "calibration").mkdir()
            for camera in ("camera1", "camera2", "camera3"):
                (base / "subject_7" / f"{camera}.mp4").touch()
                (base / "calibration" / f"{camera}.mov").touch()
            self.assertEqual(video_paths("subject_7", layout="camera_directories",
                                         recordings=base)["camera2"],
                             base / "subject_7/camera2.mp4")
            self.assertEqual(calibration_video_paths(layout="camera_directories",
                                                      recordings=base)["camera1"],
                             base / "calibration/camera1.mov")

    def test_manifest_rejects_missing_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "videos.json"
            manifest.write_text(json.dumps({"sequences": {"walk": {
                "camera1": "one.mov", "camera2": "two.mov"}}}))
            with self.assertRaises(ValueError):
                video_paths("walk", layout="manifest", manifest=manifest)


if __name__ == "__main__":
    unittest.main()
