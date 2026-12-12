"""Fit J's camera-to-camera R/T from translation-only RT-recording poses."""

import json
from pathlib import Path

from compare_recording02_translation_only import alternative_pose
from extract_recording02_poses import ROOT
from fit_recording02_sift import add_sift
from fit_recording02_transforms import fit_file


def main() -> None:
    root = ROOT / "outputs/recording02"
    alternative = root / "placement_comparison/translation_only"
    pose = alternative / "poses/rt.npz"
    transforms = alternative / "transforms/rt.npz"
    if not pose.exists():
        alternative_pose(root / "poses/rt.npz", pose, root / "calibration")
    summary_path = transforms.with_suffix(".json")
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if not transforms.exists() or "filtered_global_3d" not in summary.get(
            "camera_pairs", {}).get("camera1_to_camera2", {}):
        fit_file(pose, root / "calibration", transforms)
        summary = json.loads(summary_path.read_text())
    if "sift_matches" not in summary["camera_pairs"]["camera1_to_camera2"].get(
            "global_2d_sift", {}):
        add_sift(pose, transforms, root / "calibration")
    print(f"J translation-only R/T: {transforms}")


if __name__ == "__main__":
    main()
