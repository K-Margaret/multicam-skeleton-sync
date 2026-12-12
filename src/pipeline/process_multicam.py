"""Run calibration, three-view pose fitting, fusion, maps, and demo MP4s."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from src.pipeline.multicam_config import (LAYOUT, MODEL_PATH, OUTPUT_ROOT, RECORDINGS, ROOT,
                             VIDEO_MANIFEST, video_paths)
from src.registration.fit_camera_transforms import MODES
from src.fusion.fuse_multicam import default_fixed_transforms
from src.analysis.plot_multicam_quality import quality_filename, visual_mode_name


def run(module, *arguments):
    environment = os.environ.copy()
    environment.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    command = [sys.executable, "-m", module, *map(str, arguments)]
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


def saved_placement(path: Path) -> str | None:
    return json.loads(path.read_text()).get("pose_placement") if path.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", nargs="+", default=["J", "K", "M", "Y", "J-Dance"],
                        help="Sample keys; defaults to the recording02 subjects")
    parser.add_argument("--layout", choices=("recording02", "camera_directories", "manifest"),
                        default=LAYOUT)
    parser.add_argument("--recordings", type=Path, default=RECORDINGS)
    parser.add_argument("--video-manifest", type=Path,
                        default=Path(VIDEO_MANIFEST) if VIDEO_MANIFEST else None)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--placement", choices=("auto", "translation_only",
                                                "rotation_translation"), default="auto",
                        help="Reuse saved placement in auto mode; new poses use translation_only")
    parser.add_argument("--mode", choices=MODES, default="global_3d",
                        help="Fusion mode to plot and render; all eight fused modes are saved")
    parser.add_argument("--all-modes", action="store_true",
                        help="Render maps and videos for every fusion mode")
    parser.add_argument("--stride", type=int, default=2,
                        help="Demo video uses every nth source frame")
    args = parser.parse_args()
    args.recordings = args.recordings.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.model = args.model.expanduser().resolve()
    if args.video_manifest is not None:
        args.video_manifest = args.video_manifest.expanduser().resolve()
    os.environ["MULTICAM_LAYOUT"] = args.layout
    os.environ["MULTICAM_RECORDINGS_ROOT"] = str(args.recordings)
    os.environ["MULTICAM_OUTPUT_ROOT"] = str(args.output_root)
    os.environ["MULTICAM_POSE_MODEL"] = str(args.model)
    if args.video_manifest is not None:
        os.environ["MULTICAM_VIDEO_MANIFEST"] = str(args.video_manifest)
    if args.layout == "manifest" and args.video_manifest is None:
        parser.error("--layout manifest requires --video-manifest")
    if args.all_modes:
        for mode in MODES:
            run("src.pipeline.process_multicam", "--mode", mode,
                "--stride", args.stride, "--sequences", *args.sequences)
        return
    output = args.output_root
    plots_root = output / "plots"
    calibration = output / "calibration"
    if not (calibration / "summary.json").exists():
        run("src.calibration.calibrate_multicam")
    rt_pose = output / "poses/rt.npz"
    rt_mode = (saved_placement(rt_pose.with_suffix(".json"))
               if args.placement == "auto" else args.placement)
    rt_mode = rt_mode or "translation_only"
    rt_changed = not rt_pose.exists() or saved_placement(
        rt_pose.with_suffix(".json")) != rt_mode
    if rt_changed:
        run("src.pose.extract_multicam_poses", "rt", "--placement", rt_mode)
    if rt_changed or not (output / "transforms/rt.npz").exists():
        run("src.registration.fit_camera_transforms")
    rt_summary = json.loads((output / "transforms/rt.json").read_text())
    has_sift = all("sift_matches" in rt_summary["camera_pairs"][f"camera1_to_{camera}"]
                   .get("global_2d_sift", {}) for camera in ("camera2", "camera3"))
    if not has_sift:
        run("src.registration.fit_sift_stereo")
    if not (plots_root / "feature_matches/overview.png").exists():
        run("src.visualization.plot_feature_matches")
    for sequence in args.sequences:
        visual_name = visual_mode_name(args.mode)
        pose_path = output / "poses" / f"{sequence}.npz"
        sample_mode = (saved_placement(pose_path.with_suffix(".json"))
                       if args.placement == "auto" else args.placement)
        sample_mode = sample_mode or "translation_only"
        pose_changed = (not pose_path.exists() or
                        saved_placement(pose_path.with_suffix(".json")) != sample_mode)
        if pose_changed:
            run("src.pose.extract_multicam_poses", sequence,
                "--placement", sample_mode)
        if sample_mode == "translation_only" and rt_mode != "translation_only":
            alternative = output / "placement_comparison/translation_only/transforms/rt.npz"
            if not alternative.exists():
                run("src.registration.prepare_translation_rt")
        sample_dir = output / "samples" / sequence
        fusion_summary = sample_dir / "fusion_summary.json"
        existing_fusion = (json.loads(fusion_summary.read_text())
                           if fusion_summary.exists() else {})
        fixed_source = default_fixed_transforms(output / "poses", output, sequence)
        fusion_changed = (rt_changed or pose_changed or
                          "global_2d_sift" not in existing_fusion.get("modes", {}) or
                          existing_fusion.get("fixed_camera_transform_source") != str(fixed_source) or
                          (fusion_summary.exists() and
                           (pose_path.stat().st_mtime > fusion_summary.stat().st_mtime or
                            fixed_source.stat().st_mtime > fusion_summary.stat().st_mtime)))
        if fusion_changed:
            run("src.fusion.fuse_multicam", sequence)
        mode_dir = sample_dir / args.mode
        maps_data = mode_dir / "maps"
        maps = plots_root / "maps" / sequence
        expected_maps = [maps / f"{visual_name}_{method}_{dims}d{suffix}.png"
                         for method in ("pca", "tsne", "umap")
                         for dims in (2, 3) for suffix in ("", "_with_frames")]
        if (fusion_changed or not (maps_data / "summary.json").exists()
                or not all(p.exists() for p in expected_maps)):
            run("src.visualization.visualize_fused_trajectory",
                "--input", mode_dir / "fused.npz", "--out", maps,
                "--data-out", maps_data,
                "--video", video_paths(sequence, layout=args.layout,
                                        recordings=args.recordings,
                                        manifest=args.video_manifest)["camera1"], "--gradation",
                "--prefix", f"{visual_name}_")
        trajectory_data = mode_dir / "trajectory"
        trajectory = plots_root / "videos" / sequence
        expected_videos = [trajectory / f"{visual_name}_{method}_{dims}d_four_skeletons.mp4"
                           for method in ("pca", "tsne", "umap") for dims in (2, 3)]
        if (fusion_changed or not (trajectory_data / "summary.json").exists()
                or not all(p.exists() for p in expected_videos)):
            run("src.visualization.render_multicam_trajectories", sequence,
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
