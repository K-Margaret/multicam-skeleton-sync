# Three-camera pipeline

Run commands from the repository root. See the [project overview](../../README.md).

## Run the pipeline

Run the complete workflow from the repository root:

```bash
./.venv/bin/python -m src.pipeline.process_multicam
```

The command defaults to the recording02 directory layout and writes under
`outputs/recording02/`. For another recording, choose `--layout manifest` and
give a JSON file with three video paths for calibration, the reference `rt`
triplet, and each sample. Paths can be absolute or relative to the manifest:

```json
{
  "calibration": {
    "camera1": "calibration/camera1.mov",
    "camera2": "calibration/camera2.mov",
    "camera3": "calibration/camera3.mov"
  },
  "sequences": {
    "rt": {"camera1": "reference/camera1.mov", "camera2": "reference/camera2.mov", "camera3": "reference/camera3.mov"},
    "walk": {"camera1": "walk/camera1.mov", "camera2": "walk/camera2.mov", "camera3": "walk/camera3.mov"}
  }
}
```

```bash
./.venv/bin/python -m src.pipeline.process_multicam \
  --layout manifest --video-manifest /path/to/videos.json \
  --output-root /path/to/results --sequences walk \
  --placement translation_only --model /path/to/pose_landmarker_full.task
```

`--layout camera_directories` instead expects
`<recordings>/calibration/camera1.mov` through `camera3.mov` and
`<recordings>/<sequence>/camera1.mov` through `camera3.mov`; pass
`--recordings` for that root. `--placement` selects translation-only or
rotation-and-translation MediaPipe-to-camera fitting. In `auto` mode, saved
pose caches keep their recorded placement and new poses use translation-only.
The video and output settings also work through `MULTICAM_LAYOUT`,
`MULTICAM_VIDEO_MANIFEST`, `MULTICAM_RECORDINGS_ROOT`,
`MULTICAM_OUTPUT_ROOT`, and `MULTICAM_POSE_MODEL`, which individual `src/`
commands read. Camera intrinsics must match each source video's native pixels.

Camera 1 is A001, camera 2 is A002, and camera 3 is the `Chanyunocamera001`
view in the checkerboard and R/T recordings, corresponding to A003 in the
sample recordings. The program calibrates each camera K and
distortion, extracts the 33 MediaPipe body landmarks using the bundled
`pose_landmarker_full.task` TFLite models on CPU, and places each camera's
3D joints in metres. The existing recording02 caches use translation-only
placement for J and older per-frame R+t PnP placement for K, M, Y, and
J-Dance. New caches default to translation-only placement. The dedicated R/T
recording supplies the global camera-to-camera transforms, fitted with the
same placement convention as the sample being processed. The CPU route
is used because some macOS sessions
cannot initialize MediaPipe's OpenGL preprocessing service. Unreadable source
frames retain their frame number and have missing landmarks.

The R/T recording supplies fixed global camera 1→2 and camera 1→3 transforms.
`global_3d` is the default output for visualization. The other modes are
`filtered_global_3d`, `bin_3d`, `frame_3d`, `global_2d`, `bin_2d`, and
`frame_2d`, plus `global_2d_sift`. The first three 2D modes fit an essential
matrix from synchronized 2D body joints; the SIFT mode uses image features.
All 2D modes obtain translation length from paired 3D joints; 2D alone has no
metric scale. Bin and frame transforms are fit anew from each sample's poses
and describe pose-dependent alignment variability. For a fixed rig, the
global R/T fitted on the dedicated R/T recording is the physically meaningful
default for applying to other samples.
Check `transforms/rt.json` before interpreting a 2D fit: this recording has
limited SIFT overlap between cameras 1 and 2, and its SIFT pose has much
larger 3D disagreement than the 3D fit. The SIFT fused output is retained as
a diagnostic comparison.

Each sample saves visibility-weighted fused XYZ for **all eight modes** under
`outputs/recording02/samples/<sequence>/<mode>/fused.npz`. Each rendered
mode saves PCA, t-SNE, and UMAP 2D/3D PNG maps with selected raw camera 1
frames under `outputs/recording02/plots/maps/<sequence>/`. It saves
six MP4s under `outputs/recording02/plots/videos/<sequence>/`:
each shows the moving fused, camera 1, camera 2, and camera 3 points in a
jointly fitted embedding, followed by the three synchronized raw videos.
New visual filenames begin with dimension, fitting scope, then conditions,
such as `3d_global_pca_2d_four_skeletons.mp4`. The existing K, M, Y, and
J-Dance visual files have not been regenerated.
Each point uses its own single-hue light-to-dark time gradation. The MP4s use
every second original frame by default (about 12 fps); `--stride 1` keeps
every frame. Change the visualization fusion mode with `--mode bin_3d`, for
example, or process selected sequences with `--sequences J M`.
Use `./.venv/bin/python -m src.pipeline.process_multicam --all-modes` to render
all eight mode-specific visual sets; completed sets are skipped on reruns.
The static maps fit the fused series alone; the MP4s fit all four series
together, so their plotted coordinates are intentionally different. The
visuals are grouped by output format, so run
`./.venv/bin/python -m src.pipeline.process_multicam --mode frame_3d` to render a specific mode.
The associated `embeddings.npz`, `shared_embeddings.npz`, and JSON summaries
remain under the sample's `maps/` and `trajectory/` data folders.

Calibration outputs are in `outputs/recording02/calibration/`, pose caches in
`outputs/recording02/poses/`, and the original R/T estimates in
`outputs/recording02/transforms/`. J's translation-only R/T is in
`outputs/recording02/placement_comparison/translation_only/transforms/rt.npz`.
The original J pose and global 3D fusion are archived under
`outputs/recording02/placement_comparison/rotation_translation/` for the
placement comparison. Each stage has JSON metadata, including
calibration reprojection RMS, extraction counts, transform residuals, and
fusion observation counts. The static maps and MP4s are descriptive views of
estimated skeletons; t-SNE and UMAP axes have no physical units.

To inspect 2D SIFT feature correspondences in the R/T recording, run
`./.venv/bin/python -m src.visualization.plot_feature_matches`. It saves
green RANSAC inliers and red rejected matches for camera pairs 1–2, 1–3,
and 2–3, with a combined `overview.png`, under
`outputs/recording02/plots/feature_matches/`. Counts are recorded in
`outputs/recording02/rt_feature_match_counts.csv`; coordinates and inlier
masks are in `outputs/recording02/transforms/rt_sift_correspondences.npz`.

Run `./.venv/bin/python -m src.analysis.plot_multicam_quality` for per-sample
quality plots. Each mode gets one four-panel framewise pixel-error figure at
`outputs/recording02/plots/quality/<sequence>/<dimension>_<scope>_<conditions>_cross_camera_pixel_error.png`.
For example, `3d_global_filtered_cross_camera_pixel_error.png` and
`2d_global_sift_cross_camera_pixel_error.png`.
The first three stacked panels show both directions for each camera pair; the
fourth overlays three differently colored equal means: cameras 2+3 projected
into 1, cameras 1+3 into 2, and cameras 1+2 into 3.
Errors are the median Euclidean distance
over visible body joints between a transformed 3D pose's projection and the
target camera's MediaPipe 2D detections; the log vertical axis shows plain
pixel values in each camera's native image coordinates. The corresponding
per-frame values and valid-joint counts
are saved beside `fused.npz` as `cross_camera_pixel_error.csv`. These are
cross-view consistency measures against estimated 2D poses, not ground-truth
tracking errors.

The visibility contribution for each camera is plotted once per sequence at
`outputs/recording02/plots/quality/<sequence>/3d_global_all_modes_fusion_weights.png`, with the fraction
of accepted body joints below it. The data are in
`outputs/recording02/samples/<sequence>/fusion_weights.csv`. These weights
are identical across alignment modes because they come from the same
per-camera visibility and valid 3D observations.

Run `./.venv/bin/python -m src.pipeline.reorganize_plots` to migrate
older visual files into the format folders. Numerical pose, transform,
fusion, and embedding files stay in their sample data folders.

For a 3D-to-2D cross-camera video of sample J, run
`./.venv/bin/python -m src.visualization.render_cross_camera_overlay J`.
It saves
`outputs/recording02/plots/videos/J/3d_global_cross_camera_3d_to_2d_overlay.mp4`.
Each of the three camera panels shows the target camera's detected 2D pose in
white and the other cameras' 3D poses projected into it in source-specific
cyan, amber, and magenta. A first-frame preview is under
`outputs/recording02/plots/quality/J/3d_global_cross_camera_overlay_preview.png`.
The video uses every third source frame to keep the full J clip short.

For each camera's own 3D-to-2D fit overlay, run
`./.venv/bin/python -m src.visualization.render_own_camera_projection J`.
It renders two separate MP4s under `outputs/recording02/plots/videos/J/`:
`3d_frame_ransac_own_camera_projection.mp4` and
`3d_frame_least_squares_own_camera_projection.mp4`. Each has camera 1, 2,
and 3 panels with white observed MediaPipe 2D joints and each camera's own
3D pose projected in color. Both fits hold the MediaPipe-to-camera rotation
fixed to identity: RANSAC estimates translation from minimal 3D/2D subsets
and refines on inliers; the least-squares video uses J's active robust
translation-only fit. First-frame PNGs are under `plots/quality/J/`, and
per-frame errors and the RANSAC pose cache are under
`samples/J/own_camera_projection/`.

To inspect the transferred skeletons directly in camera 1's metric 3D space,
run `./.venv/bin/python -m src.visualization.render_transferred_skeletons_3d J`.
It draws camera 1, camera 2→1, camera 3→1, and their visibility-weighted fused
pose together in oblique and side views with fixed axes. The display axes are
camera X, camera depth Z, and height −Y so the person appears upright; no
camera projection into image pixels is used. It saves a moving MP4 at
`outputs/recording02/plots/videos/J/3d_global_transferred_skeletons_xyz.mp4`
and first-frame and four-instant PNGs under `outputs/recording02/plots/quality/J/`.
Use `--mode bin_3d` to inspect another alignment mode.

To compare the RT-recording global camera R/T with one fitted directly from
J's synchronized 3D poses, run
`./.venv/bin/python -m src.analysis.compare_subject_fitted_rt J --fit-label j_fitted`. It fits one
camera 1→2 and camera 1→3 rigid transform from J's visible 3D body joints
using 0.15 m RANSAC and saves the fitted transforms, fused skeleton,
cross-camera pixel errors, and a temporal holdout check under
`outputs/recording02/samples/J/j_fitted_global_3d/`. The matching quality
and comparison figures are under `outputs/recording02/plots/quality/J/`.
The separate pixel overlay is
`outputs/recording02/plots/videos/J/3d_global_j_fitted_cross_camera_3d_to_2d_overlay.mp4`;
the 3D skeleton view is
`outputs/recording02/plots/videos/J/3d_global_j_fitted_transferred_skeletons_xyz.mp4`.
These J-fitted results are evaluated on J and are diagnostic rather than an
independent estimate of physical camera movement. The checkerboard K and
distortion remain the same for 3D placement and pixel projection.

To view the existing J global R/T comparisons, use the two MP4s below.
Each has the separate RT-recording fit on the left and the J-fitted fit on
the right, with matching frame indices. The cross-camera pixel overlay
is `outputs/recording02/plots/videos/J/3d_global_rt_recording_vs_j_fitted_cross_camera_pixel_overlay_side_by_side.mp4`;
the camera 1 XYZ skeleton render is
`outputs/recording02/plots/videos/J/3d_global_rt_recording_vs_j_fitted_transferred_skeletons_xyz_side_by_side.mp4`.
The XYZ comparison uses one oblique view per fit and shows camera 1, camera
2→1, and camera 3→1 without the fused skeleton. The pixel overlay shows the
observed 2D joints and the other cameras' 3D projections; it does not draw a
fused skeleton.
First-frame previews are under `outputs/recording02/plots/quality/J/`.
To stack any two synchronized MP4s, run
`./.venv/bin/python -m src.visualization.render_rt_side_by_side LEFT.mp4 RIGHT.mp4 OUT.mp4`.
The command accepts `--preview`, `--scale`, and two label options.

For K, M, Y, and J-Dance, run
`./.venv/bin/python -m src.visualization.render_subject_rt_comparisons`.
Pass any other sample keys as positional arguments. The command accepts
`--pose-mode`, `--pose-root`, and `--reference-transforms` to select the
placement and reference fit explicitly. It uses
the saved translation-only MediaPipe-to-camera placements for each existing
subject. One global camera R/T comes from the separate RT recording; the
other is fitted from all valid 3D body-joint pairs in that subject's video
using RANSAC and a least-squares inlier refit. It saves cross-camera pixel
overlay and single-view camera XYZ comparisons under
`outputs/recording02/plots/videos/<subject>/`, with the RT-recording fit on
the left and the subject-fitted result on the right. The XYZ videos show only
the three camera-based skeletons. Per-subject fitting and video metadata are
under `outputs/recording02/samples/<subject>/subject_fitted_global_3d/`.

For a framewise scale check of J's camera-based 3D skeletons, run
`./.venv/bin/python -m src.analysis.plot_skeleton_scale J`.
It measures 12 major 3D body-bone lengths per camera and plots pairwise median
length ratios using only bones visible in both cameras. The PNG is
`outputs/recording02/plots/quality/J/3d_global_camera_skeleton_scale_over_frames.png`;
per-frame values and a summary are beside J's `global_3d/fused.npz` as
`camera_skeleton_scale_over_frames.csv` and `.json`. Rigid camera-to-camera
R/T transforms preserve bone lengths, so this scale diagnostic is the same
for all J alignment modes.

To compare the archived per-frame PnP rotation-and-translation placement with
translation-only placement, run
`./.venv/bin/python -m src.analysis.compare_pose_placement`.
It reuses the saved MediaPipe landmarks, fixes the world-to-camera rotation to
identity, optimizes only the per-frame translation, and refits the global
inter-camera R/T on the R/T recording. The other sample outputs remain untouched.
The alternative arrays and per-sample error CSVs are under
`outputs/recording02/placement_comparison/translation_only/`; summary metrics
are in `outputs/recording02/placement_comparison/summary.json` and
`summary.csv`. The summary figure is
`outputs/recording02/plots/quality/pose_placement_translation_only_comparison.png`.
The "second difference" metric compares high-frequency motion and also
contains real movement; it is not a pure measurement-noise estimate.
