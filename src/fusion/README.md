# Skeleton fusion

Run commands from the repository root. See the [project overview](../../README.md).

## Fuse two 3D skeletons

Use the synchronized MediaPipe cache and saved camera 1→2 transforms. The
fusion program converts camera 2 XYZ into camera 1 coordinates with the inverse
rigid transform, then averages each corresponding joint with its own camera's
MediaPipe visibility score. Visibility below `--min-visibility` (default 0.5)
removes that observation. A joint seen by only one camera keeps that position;
a joint seen by neither is `NaN`. The default uses the 22 body joints (11–32).

```bash
./.venv/bin/python -m src.fusion.fuse_skeletons --mode global_3d
./.venv/bin/python -m src.fusion.fuse_skeletons --mode frame_3d
./.venv/bin/python -m src.fusion.fuse_skeletons --mode bin_3d
./.venv/bin/python -m src.fusion.fuse_skeletons --mode filtered_global_3d
./.venv/bin/python -m src.fusion.fuse_skeletons --mode sift
./.venv/bin/python -m src.fusion.fuse_skeletons --mode bin_2d_sift --bin-seconds 5
```

`global_3d`, `frame_3d`, `bin_3d`, and `filtered_global_3d` use the saved
MediaPipe 3D fits from `four_pose_comparison`. `sift` uses its saved 2D SIFT
rotation and 3D-derived metric translation. `bin_2d_sift` uses each bin's 2D
SIFT rotation and translation direction; because 2D stereo cannot determine
metric scale, this program estimates each bin's translation length from the
paired MediaPipe 3D joints. Thus both 2D options are hybrid 2D/3D alignments.
Use `--pose-mode reset_2s` or `--pose-mode image` for the other extraction
caches. `--pose-mode reset_5s` supports saved 5 s global/bin 3D and bin 2D
fits. Override input paths with `--pose` and `--transforms` when needed.

Each fusion writes an `.npz` plus a JSON summary under
`outputs/fused_skeletons/`. The `.npz` includes `fused_xyz` in metres,
camera 1 XYZ, aligned camera 2 XYZ, both visibility weights, observation
counts, paired-joint disagreement, per-frame transforms, frames, and time.
The paired disagreement summarizes alignment consistency, not pose accuracy.
