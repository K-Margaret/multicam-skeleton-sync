"""Fit camera R/T from a translation-only placement of the reference triplet."""

import json

from src.analysis.compare_pose_placement import alternative_pose
from src.pipeline.multicam_config import OUTPUT_ROOT
from src.registration.fit_sift_stereo import add_sift
from src.registration.fit_camera_transforms import fit_file


def main() -> None:
    root = OUTPUT_ROOT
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
    print(f"Translation-only reference R/T: {transforms}")


if __name__ == "__main__":
    main()
