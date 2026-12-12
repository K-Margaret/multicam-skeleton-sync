"""Run calibration, three-view pose fitting, fusion, maps, and demo MP4s."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from extract_recording02_poses import ROOT, video_paths
from fit_recording02_transforms import MODES
from plot_recording02_quality import quality_filename, visual_mode_name


def run(*arguments):
    environment = os.environ.copy()
    environment.setdefault("MPLCONFIGDIR", "/private/tmp")
    command = [sys.executable, *map(str, arguments)]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def visuals_complete(output, plots_root, sequence, mode):
    data = output / "samples" / sequence / mode
    maps = plots_root / "maps" / sequence
    videos = plots_root / "videos" / sequence
    prefix = visual_mode_name(mode)
    return (
        (data / "maps/summary.json").exists()
        and (data / "trajectory/summary.json").exists()
        and all((maps / f"{prefix}_{method}_{dims}d{suffix}.png").exists()
                for method in ("pca", "tsne", "umap")
                for dims in (2, 3) for suffix in ("", "_with_frames"))
        and all((videos / f"{prefix}_{method}_{dims}d_four_skeletons.mp4").exists()
                for method in ("pca", "tsne", "umap") for dims in (2, 3))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", nargs="+", default=["J", "K", "M", "Y", "J-Dance"],
                        choices=["J", "K", "M", "Y", "J-Dance"])
    parser.add_argument("--mode", choices=MODES, default="global_3d",
                        help="Fusion mode to plot and render; all eight fused modes are saved")
    parser.add_argument("--all-modes", action="store_true",
                        help="Render maps and videos for every fusion mode")
    parser.add_argument("--stride", type=int, default=2,
                        help="Demo video uses every nth source frame")
    args = parser.parse_args()
    if args.all_modes:
        for mode in MODES:
            run(ROOT / "scripts/process_recording02.py", "--mode", mode,
                "--stride", args.stride, "--sequences", *args.sequences)
        return
    output = ROOT / "outputs/recording02"
    plots_root = output / "plots"
    calibration = output / "calibration"
    if not (calibration / "summary.json").exists():
        run(ROOT / "scripts/calibrate_three_cameras.py")
    if not (output / "poses/rt.npz").exists():
        run(ROOT / "scripts/extract_recording02_poses.py", "rt")
    if not (output / "transforms/rt.npz").exists():
        run(ROOT / "scripts/fit_recording02_transforms.py")
    if "J" in args.sequences:
        run(ROOT / "scripts/prepare_recording02_j_rt.py")
    rt_summary = json.loads((output / "transforms/rt.json").read_text())
    has_sift = all("sift_matches" in rt_summary["camera_pairs"][f"camera1_to_{camera}"]
                   .get("global_2d_sift", {}) for camera in ("camera2", "camera3"))
    if not has_sift:
        run(ROOT / "scripts/fit_recording02_sift.py")
    if not (plots_root / "feature_matches/overview.png").exists():
        run(ROOT / "scripts/plot_recording02_feature_matches.py")
    for sequence in args.sequences:
        visual_name = visual_mode_name(args.mode)
        if not (output / "poses" / f"{sequence}.npz").exists():
            run(ROOT / "scripts/extract_recording02_poses.py", sequence)
        sample_dir = output / "samples" / sequence
        fusion_summary = sample_dir / "fusion_summary.json"
        existing_fusion = (json.loads(fusion_summary.read_text())
                           if fusion_summary.exists() else {})
        if ("global_2d_sift" not in existing_fusion.get("modes", {}) or
                (sequence == "J" and "translation_only" not in
                 existing_fusion.get("fixed_camera_transform_source", ""))):
            run(ROOT / "scripts/fuse_recording02.py", sequence)
        mode_dir = sample_dir / args.mode
        maps_data = mode_dir / "maps"
        maps = plots_root / "maps" / sequence
        expected_maps = [maps / f"{visual_name}_{method}_{dims}d{suffix}.png"
                         for method in ("pca", "tsne", "umap")
                         for dims in (2, 3) for suffix in ("", "_with_frames")]
        if not (maps_data / "summary.json").exists() or not all(p.exists() for p in expected_maps):
            run(ROOT / "scripts/visualize_fused_trajectory.py",
                "--input", mode_dir / "fused.npz", "--out", maps,
                "--data-out", maps_data,
                "--video", video_paths(sequence)["camera1"], "--gradation",
                "--prefix", f"{visual_name}_")
        trajectory_data = mode_dir / "trajectory"
        trajectory = plots_root / "videos" / sequence
        expected_videos = [trajectory / f"{visual_name}_{method}_{dims}d_four_skeletons.mp4"
                           for method in ("pca", "tsne", "umap") for dims in (2, 3)]
        if (not (trajectory_data / "summary.json").exists()
                or not all(p.exists() for p in expected_videos)):
            run(ROOT / "scripts/render_recording02_trajectories.py", sequence,
                "--mode", args.mode, "--out", trajectory,
                "--data-out", trajectory_data, "--stride", args.stride,
                "--prefix", f"{visual_name}_")
        print(f"Completed {sequence}: {mode_dir}", flush=True)
    manifest_path = output / "manifest.json"
    previous_manifest = (json.loads(manifest_path.read_text())
                         if manifest_path.exists() else {})
    manifest = {"calibration": str(calibration / "summary.json"),
                "rt_transforms": str(output / "transforms/rt.npz"),
                "mode_comparison": str(output / "mode_comparison.csv"),
                "plots_root": str(plots_root),
                "rt_feature_matches": str(plots_root / "feature_matches"),
                "modes": list(MODES),
                "samples": {sequence: {
                    "pose_placement": json.loads((output / "poses" / f"{sequence}.json").read_text()).get(
                        "pose_placement", "rotation_translation"),
                    "fusion_summary": str(output / "samples" / sequence / "fusion_summary.json"),
                    "rt_transform_source": json.loads((output / "samples" / sequence
                                                       / "fusion_summary.json").read_text())[
                        "fixed_camera_transform_source"],
                    "visuals_by_mode": {mode: {
                        "maps": str(plots_root / "maps" / sequence),
                        "trajectory_videos": str(plots_root / "videos" / sequence),
                        "quality_plot": str(plots_root / "quality" / sequence
                                            / quality_filename(mode, "cross_camera_pixel_error")),
                        "cross_camera_overlay": str(plots_root / "videos" / sequence
                                                    / f"{visual_mode_name(mode)}_cross_camera_3d_to_2d_overlay.mp4"),
                        "visual_prefix": f"{visual_mode_name(mode)}_",
                        "map_data": str(output / "samples" / sequence / mode / "maps"),
                        "embedding_data": str(output / "samples" / sequence / mode / "trajectory"),
                        "complete": visuals_complete(output, plots_root, sequence, mode)
                    } for mode in MODES}}
                    for sequence in args.sequences}}
    manifest["samples"] = {**previous_manifest.get("samples", {}),
                           **manifest["samples"]}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    with (output / "mode_comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sequence", "mode", "median_disagreement_12_m",
                         "median_disagreement_13_m", "median_disagreement_23_m",
                         "complete_body_frames", "fit_scope"))
        for sequence in manifest["samples"]:
            details = json.loads((output / "samples" / sequence / "fusion_summary.json").read_text())
            for mode in MODES:
                data = details["modes"][mode]
                writer.writerow((sequence, mode,
                                 *data["median_pairwise_disagreement_m_12_13_23"],
                                 data["complete_body_frames"],
                                 "rt_recording" if mode in
                                 ("global_3d", "filtered_global_3d", "global_2d", "global_2d_sift")
                                 else "same_sample"))
    print(f"Manifest: {output / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
