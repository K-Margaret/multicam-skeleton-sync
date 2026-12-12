# Visualizations

Run commands from the repository root. See the [project overview](../../README.md).

## Stereo skeleton overlays

`src/visualization/overlay_first_frame_stereo.py` handles the first frame of a paired
recording. `src/visualization/overlay_all_frames_stereo.py` handles every paired frame
and writes MP4s for both cameras. The full-video script caches pose detections
so later modes reuse the same 2D joints. `--no-face` omits COCO face joints
0–4 from drawing and error calculation.

```bash
python -m src.visualization.overlay_first_frame_stereo --weights /path/to/keypoint_model.pth
python -m src.visualization.overlay_first_frame_stereo --no-face --weights /path/to/keypoint_model.pth
python -m src.visualization.overlay_all_frames_stereo --weights /path/to/keypoint_model.pth
python -m src.analysis.plot_stereo_error_over_time
```

Place the two private recordings locally as `camera1.mov` and `camera2.mov`
under the directory passed to `--recordings`. Put `camera1_K.npy`,
`camera1_dist.npy`, `camera2_K.npy`, and `camera2_dist.npy` under the directory
passed to `--calibration`. Both directories are ignored by Git when placed at
`assets/recordings` and `outputs/video_camera_calibration`. Use `--out` for
generated results. The first-frame board regions can be changed with
`--camera1-board-roi X0 Y0 X1 Y1` and `--camera2-board-roi X0 Y0 X1 Y1`.
The camera-2 principal-point shift assumes a centered crop; set its original
width with `--camera2-calibration-width` (or pass the recording width for no
crop). Verify this assumption before using the transform for measurement.

The additional translation mode fits a camera-frame 3D translation with
joint-sampled RANSAC while holding rotation fixed. Its default
`--ransac_n_points` adapts to each frame as
`max(3, min(6, ceil(valid_joints / 3)))`; set an integer to override it.

```bash
python -m src.visualization.overlay_all_frames_stereo --ransac-translation
python -m src.visualization.overlay_all_frames_stereo --ransac-translation --ransac_n_points 5
```

The temporal mode averages each 3D joint over frames `t-1`, `t`, and `t+1`
before the same RANSAC translation fit. It repeats the edge frame at the start
and end of the video and omits missing 3D joints from each mean.

```bash
python -m src.visualization.overlay_all_frames_stereo --temporal-average-3d
```

Both modes save camera overlays, per-frame joint arrays, JSON summaries, and
pixel-error plots in `outputs/all_frames_stereo/`. The RANSAC video marks
rejected joints with a red X. Pixel errors use the original recording
resolution. Because the 3D joints are triangulated from the same two 2D
detections, reprojection error is an in-sample stereo-consistency measure,
not independent 3D pose accuracy. Averaging can blur joints during motion.

## Fused trajectory maps and videos

Generate the fused skeleton first as described in the [fusion guide](../fusion/README.md).

```bash
./.venv/bin/python -m src.visualization.visualize_fused_trajectory \
  --input outputs/fused_skeletons/continuous_global_3d.npz
```

The visualization program stacks each frame's fused body XYZ into a
`(frames, 66)` matrix. It linearly interpolates missing coordinates over time,
using the nearest observation at the beginning or end; coordinates missing in
every frame cause an error. It fits PCA, t-SNE, and UMAP separately, saves
2D and 3D trajectory PNGs for each, and saves the matrix, observed-coordinate
mask, and embedding coordinates in `embeddings.npz` under
`outputs/trajectory_embeddings/<fusion-name>/`. Blue marks the first frame;
the path changes through cyan, green, yellow, and orange to red at the end.
PCA axis labels give explained variance. t-SNE and UMAP axes have no physical
units, and their independently fitted 2D and 3D coordinates are not directly
comparable. Choose a subset with `--methods pca tsne` if desired.

When `assets/recordings/recording01/camera1.mov` is available, the visualization also
saves `*_with_frames.png` versions. Numbered trajectory points match a panel
of exact raw-video frames, each labeled with its original frame number and
time. The program chooses endpoints, embedding-axis extremes, prominent
turns, and time-spaced frames, with up to eight thumbnails per plot. Extracted
images are saved under `keyframes/`; `summary.json` records the selected
indices for every plot. Use `--video assets/recordings/recording01/camera2.mov` for the
other camera, `--thumbnail-count 6` to reduce clutter, or `--no-thumbnails`
when no video is available.

To play the projected trajectory beside both synchronized source videos, run:

```bash
./.venv/bin/python -m src.visualization.render_trajectory_video
```

This writes six H.264 MP4s under
`outputs/trajectory_embeddings/continuous_global_3d/mp4/`, one each for
PCA, t-SNE, and UMAP in 2D and 3D. Every output frame shows the trajectory
up to that moment with a moving point, followed by camera 1 and camera 2.
The 3D views use a fixed perspective. All three panels refer to the same
original frame index; output is 1920 × 540 at the source frame rate. The
videos have no audio. The script requires `ffmpeg` on the system path. Use
`--methods pca_2d` for one embedding, `--camera1` and `--camera2` for another
recording, or `--max-frames 120` for a short preview.

To compare the fused, camera-1, and aligned camera-2 skeleton trajectories
at once, run:

```bash
./.venv/bin/python -m src.visualization.render_three_skeleton_trajectories
```

This fits each PCA, t-SNE, or UMAP embedding jointly on all three sets of
body-joint XYZ vectors, placing their three moving points in one shared
space. Camera 2's skeleton is first transformed into camera 1 coordinates.
Joints below the fusion's visibility threshold are omitted and temporal
gaps are interpolated separately for each source. Fused, camera 1, and
camera 2 use purple, blue, and orange shade gradations over time; `F`, `1`,
and `2` callouts keep nearly overlapping points visible. The same two raw
video panels appear on the right. Six MP4s, `joint_embeddings.npz`, and a
JSON summary are saved under
`outputs/trajectory_embeddings/continuous_global_3d/three_skeleton_mp4/`.
Use `--methods pca_3d` for a single video or `--max-frames 120` for a preview.
