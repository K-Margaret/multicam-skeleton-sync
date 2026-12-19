"""Compare own-video 3D Procrustes and own/separate-video 2D stereo fits."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.analysis.plot_multicam_quality import (calculate_errors, load_npz,
                                                 transforms_for_mode)
from src.fusion.fuse_multicam import fuse_three
from src.pipeline.multicam_config import OUTPUT_ROOT


SEQUENCES = ("J", "K", "M", "Y", "J-Dance")
PAIRS = (("camera1", "camera2"), ("camera1", "camera3"),
         ("camera2", "camera3"))
METHODS = (("own_3d_procrustes", "global_3d", "local"),
           ("own_2d_stereo", "global_2d", "local"),
           ("separate_2d_stereo", "global_2d", "reference"))


def compare(root: Path, sequences: tuple[str, ...]) -> dict:
    report = {
        "description": "All transforms are evaluated on each subject's original pose cache.",
        "metric_definition": {
            "balanced_pixel_error_px": "Mean of six directional median 3D-to-2D reprojection errors on joints valid for all three methods within a subject",
            "mean_3d_gap_m": "Mean of three pairwise median distances between aligned 3D joints in camera-1 coordinates",
        },
        "method_definition": {
            "own_3d_procrustes": "Global 3D rigid RANSAC fit on synchronized camera-space MediaPipe joints from the evaluated subject",
            "own_2d_stereo": "Global calibrated essential-matrix fit on the evaluated subject's paired MediaPipe 2D joints; translation magnitude fitted from 3D pose pairs",
            "separate_2d_stereo": "Same 2D stereo method fitted on the separate RT-computation recording and transferred to the evaluated subject",
        },
        "limitation": "Own-video methods are fitted and scored on the same recordings; this compares pose alignment, not independent accuracy of physical camera extrinsics.",
        "subjects": {},
    }
    csv_rows = []
    for sequence in sequences:
        pose_path = root / "poses" / f"{sequence}.npz"
        pose = load_npz(pose_path)
        records = {}
        for name, mode, source in METHODS:
            transform_path = (root / "samples" / sequence / "local_transforms.npz"
                              if source == "local" else
                              root / "placement_comparison/translation_only/transforms/rt.npz")
            transform = load_npz(transform_path)
            fused = fuse_three(pose, transform, mode)
            mapped = transforms_for_mode(mode, sequence, root,
                                         len(pose["frames"]), transform_path)
            errors = calculate_errors(pose, fused, mapped, root / "calibration")
            gaps = {}
            for first, second in PAIRS:
                valid = ((fused[f"{first}_weight"] > 0)
                         & (fused[f"{second}_weight"] > 0))
                distance = np.linalg.norm(fused[f"{first}_aligned_xyz"]
                                          - fused[f"{second}_aligned_xyz"], axis=2)
                gaps[f"{first[-1]}{second[-1]}"] = float(np.median(distance[valid]))
            records[name] = {"transform_source": str(transform_path),
                             "pixel_arrays": errors, "pair_gap_m": gaps}
        directions = [f"{first}_to_{second}" for a, b in PAIRS
                      for first, second in ((a, b), (b, a))]
        common = {direction: np.logical_and.reduce([
            np.isfinite(records[name]["pixel_arrays"][direction]["all_joint_px"])
            for name, _, _ in METHODS]) for direction in directions}
        scored = {}
        for name, _, _ in METHODS:
            record = records[name]
            directional = {direction: float(np.median(
                record["pixel_arrays"][direction]["all_joint_px"][common[direction]]))
                for direction in directions}
            pair_pixel = {f"{first[-1]}{second[-1]}":
                          (directional[f"{first}_to_{second}"]
                           + directional[f"{second}_to_{first}"]) / 2
                          for first, second in PAIRS}
            balanced_pixel = float(np.mean(list(directional.values())))
            mean_gap = float(np.mean(list(record["pair_gap_m"].values())))
            scored[name] = {"transform_source": record["transform_source"],
                            "balanced_pixel_error_px": balanced_pixel,
                            "mean_3d_gap_m": mean_gap,
                            "pair_pixel_error_px": pair_pixel,
                            "pair_3d_gap_m": record["pair_gap_m"],
                            "directional_pixel_error_px": directional}
            csv_rows.append({"subject": sequence, "method": name,
                             "balanced_pixel_error_px": balanced_pixel,
                             "mean_3d_gap_m": mean_gap,
                             **{f"pair_{pair}_pixel_error_px": value
                                for pair, value in pair_pixel.items()},
                             **{f"pair_{pair}_3d_gap_m": value
                                for pair, value in record["pair_gap_m"].items()}})
        report["subjects"][sequence] = {
            "pose_source": str(pose_path), "frames": len(pose["frames"]),
            "common_valid_joint_counts_by_direction": {
                key: int(mask.sum()) for key, mask in common.items()},
            "methods": scored}
    report["across_subjects"] = {
        name: {"mean_balanced_pixel_error_px": float(np.mean([
                   report["subjects"][sequence]["methods"][name]["balanced_pixel_error_px"]
                   for sequence in sequences])),
               "mean_3d_gap_m": float(np.mean([
                   report["subjects"][sequence]["methods"][name]["mean_3d_gap_m"]
                   for sequence in sequences]))}
        for name, _, _ in METHODS}
    out = root / "method_comparison"
    out.mkdir(parents=True, exist_ok=True)
    (out / "procrustes_vs_2d_stereo.json").write_text(json.dumps(report, indent=2) + "\n")
    with (out / "procrustes_vs_2d_stereo.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--subjects", nargs="+", default=SEQUENCES)
    args = parser.parse_args()
    result = compare(args.root, tuple(args.subjects))
    print(json.dumps(result["across_subjects"], indent=2))
