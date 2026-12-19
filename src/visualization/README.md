# Visualizations

Run commands from the repository root. See the [project overview](../../README.md).

## Curated J videos

`outputs/recording02/plots/videos/J/` contains one `*_four_skeletons.mp4`
trajectory for each fitting method and embedding, plus these combined videos:

- `3d_global_j_fitted_rt_scaled_rt_own_t_j_own_t_rt_pixel_overlay_vertical.mp4`:
  five cross-camera pixel overlays, ordered J-fitted R/T, fitting-video R/T,
  size-matched fitting-video R/T, J-composed own-view T, and fitting-video-
  composed own-view T.
- `3d_global_rt_reference_vs_j_fitted_vs_camera_matched_xyz_vertical.mp4`:
  three 3D skeleton views for fitting-video R/T, J-fitted R/T, and size-matched
  fitting-video R/T.
- `3d_global_own_t_baseline_vs_reference_vs_subject_xyz_vertical.mp4`:
  three 3D views for joint-fitted R/T, fitting-video-composed T, and
  J-composed T. Its rows share one 3D axis scale.
- `3d_frame_own_camera_least_squares_vs_ransac_vertical.mp4`:
  own-camera projection by least squares and RANSAC.
- `3d_original_world_rt_vs_j_sequences.mp4`:
  original hip-centered 3D pose sequences from both recordings.
- `3d_camera_xyz_k_rt_vs_j_sequences.mp4`:
  K fitting-video and J pose sequences after each recording's own translation
  into each camera's 3D coordinates. Both use solid lines and distinct colors.

Standalone renderings and older comparison stacks were removed after the
combined videos were checked. The exact retained and removed filenames are in
`outputs/recording02/samples/J/video_curation_summary.json`. Running an
individual renderer again will recreate its standalone source MP4.

`src.visualization.stack_rt_three_way` combines synchronized MP4s in
top-to-bottom order. It checks matching frame counts, frame rates, and input
dimensions, adds a label to each row, and writes a first-frame preview and
JSON metadata. Pass `--width` to resize all rows consistently, `--more` to
append rows, and `--labels` to name the methods. See the
[camera registration guide](../registration/README.md) for the composed-T
formula and run command.

## Original MediaPipe world skeletons

To compare the untouched 3D pose estimates from the R/T fitting recording
and J, run:

```bash
./.venv/bin/python -m src.visualization.plot_raw_world_skeletons
```

The figure is `outputs/recording02/plots/skeletons/J/3d_original_world_rt_vs_j_overlay.png`.
It overlays the two recordings in each camera panel using the original
hip-centered `world_xyz` coordinates. Faint points include all visible joints
across all frames. The bold J skeleton is a representative original frame;
the bold reference skeleton is the closest original pose to that J frame.
All three panels share the same axes, and no scale or camera transform is
applied. The selected frame numbers and median major-bone lengths are in
`outputs/recording02/samples/J/camera_matched_rt/raw_world_skeleton_comparison.json`.

For moving raw skeletons from both complete recordings, run:

```bash
./.venv/bin/python -m src.visualization.render_raw_world_skeletons
```

The video is `outputs/recording02/plots/videos/J/3d_original_world_rt_vs_j_sequences.mp4`.
It shows each camera's fitting-video skeleton in a light dashed line and J in a
dark solid line, using the original `world_xyz` and shared 3D axes. Both
recordings advance by their own relative progress because their lengths differ;
the footer shows each source frame and time. The video contains all 888 fitting
frames and maps them to J's 605 frames, repeating some J frames. Use `--stride`
to sample fewer fitting frames if needed. No pose scaling or camera transform is
applied. The companion preview and JSON metadata are saved alongside the
other J skeleton outputs.

To compare the translated 3D skeletons in camera coordinates, run:

```bash
./.venv/bin/python -m src.visualization.render_raw_world_skeletons --space camera
```

The video is `outputs/recording02/plots/videos/J/3d_camera_xyz_k_rt_vs_j_sequences.mp4`.
Within each camera panel, it overlays K in orange and J in blue using the
stored translation-only `camera_xyz = world_xyz + T` coordinates. Both
skeletons use solid lines. The three panels share fixed axis limits computed
from both complete recordings, so neither sequence is clipped and their scale
is consistent throughout. Each panel still represents its own camera
coordinate frame. The recordings advance by relative progress; their frame
times are independent. The preview and JSON metadata are saved under the J
skeleton plot and sample directories.

For an interactive camera-1-anchored 3D view, start the local viewer:

```bash
./.venv/bin/python -m src.visualization.camera_space_viewer
```

Open `http://127.0.0.1:8765/` (or the chosen `--port`). One canvas shows
all three camera skeletons transformed into camera 1 coordinates. Drag to
orbit, scroll to zoom, and use the timeline or Play button to inspect the
complete K and J sequences. Each source camera has a distinct shade within
the K or J color family. The camera markers show inferred origins and their
forward directions. The viewer reads the same translation-only pose caches
as the MP4 and needs no JavaScript packages or internet connection.

The R selector offers identity, the K video's global 2D essential-matrix
stereo fit, and global 3D Procrustes fits from K or J. The t selector defaults
to the saved K 3D t paired with its R, so one estimated camera layout is
shared by both recordings. It also offers zero t, a per-recording t refit for
the chosen R, or editable manual `t12` and `t13` vectors in metres. A saved
t option is enabled only when its paired R is selected; switching R while a
saved t is active selects the per-recording refit. The selected transforms
obey `X_i = R_1i X_1 + t_1i`. Skeletons are moved to camera 1 with
`X_1 = R_1i^T (X_i - t_1i)`, and camera origins appear at
`C_i = -R_1i^T t_1i`. Identity R and zero t put all camera origins at the
same point. The per-recording refit produces two inferred camera layouts in
the same camera 1 axes; it is a diagnostic rather than one shared physical
calibration. The small Δ label is the current frame's mean camera 2/3 to
camera 1 median body-joint distance, separately for K and J. Mode changes,
manual edits, orbit, and zoom update the canvas without reloading pose data.
Limits cover shown skeletons and inferred camera origins throughout the
recordings.
For example, K's saved 3D pair T brings K's camera 2/3 poses to roughly
0.13 m median joint distance, but leaves J at roughly 0.57/0.41 m; fitting
T for J with the same K R reduces those to about 0.18/0.18 m. Thus one
pose-derived T does not align both recordings equally well.
The 2D mode uses calibrated camera intrinsics to estimate an essential-matrix
rotation; the checkerboard calibration files do not themselves contain a
cross-camera rotation.

A saved `t` is tied to the `R` used when it was fitted because
`t = X_i - R_1i X_1`. For the K 3D fit, camera 1→2 rotates about 116° and
has a fitted `t` magnitude of 5.17 m. Applying that `t` with identity R gives
about 5.10 m median K joint error; the paired R/t gives about 0.13 m. Use
**Try translation only (R = I)** to refit a meaningful T-only comparison
instead of reusing a translation fitted under another R. Its current K
camera 1→2/3 medians are about 0.33/0.22 m, versus 0.13/0.13 m with the
paired K 3D R/t. Selecting another R or t redraws the same loaded poses.

Identity R with zero t is an **unregistered numeric overlay**. Each camera's
`camera_xyz` is independently constructed as MediaPipe `world_xyz` plus its
own fitted placement T. The K median hip centers in camera 1 and camera 2
are about `(-0.04, 0.02, 3.08)` and `(-0.14, 0.06, 3.09)` m, respectively,
so raw XYZ coordinates can appear close even though their camera origins are
distinct. Without camera extrinsics, there is no measured separation to draw;
identity R and zero t assume all three camera origins coincide. Applying
camera 1→2 R without its paired t moves camera 2's K
median hip about 5.21 m from camera 1's; applying the complete R/t brings
those medians within about 0.04 m. The fitted pose transform describes these
pose-derived coordinates, and its t is not an independently measured physical
camera baseline.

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
## K-to-J pixel registration comparison

After running `src.analysis.pixel_registered_reference`, run
`./.venv/bin/python -B -m src.visualization.render_pixel_registered_reference`.
It renders the translated and padded K/J raw views, an orange K versus cyan J
2D skeleton overlay, and a six-row J cross-camera projection comparison. The
sixth row uses R/T refitted from K after shifting K's per-camera 2D joints to
J's median hip position. Camera 1, 2, and 3 have consistent cyan, amber, and
magenta colors in the cross-camera projection rows. Outputs are saved under
`outputs/recording02/plots/videos/J/`; previews are under
`outputs/recording02/plots/quality/J/`.

The padding preserves all source pixels. The two recordings are paired by
relative progress for the raw and 2D overlay videos, so matching frames need
not show the same movement. Pixel registration is a diagnostic: K's intrinsic
matrix remains fixed while its 2D joints move, changing the inferred rays.
