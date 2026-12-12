# multicam-skeleton-sync

Python tools for checkerboard camera calibration, multicamera skeleton
alignment, fusion, and pose visualization. The stereo demonstration detects
2D COCO joints, triangulates 3D joints, and compares each camera's observed
skeleton with its 3D reprojection.

Install the Python dependencies with `pip install -r requirements.txt`. The
stereo scripts require Keypoint R-CNN weights separately; pass their local
path with `--weights`. No recordings, photographs, model weights, or generated
results are included in this repository.

## Code map

All Python source files and command entry points live physically in `src/`:
`calibration/` computes camera intrinsics, `pose/` extracts landmarks,
`registration/` estimates camera transforms, `fusion/` combines skeletons,
`analysis/` computes quality measurements, `visualization/` renders figures
and videos, and `pipeline/` coordinates the full workflow. Run commands from
the repository root with `python -m src.<folder>.<module>`.
`src/pipeline/multicam_config.py` selects camera-video layouts and output paths;
`src/pipeline/process_multicam.py` runs the three-camera pipeline. There are no
`scripts/` wrappers.

- `src/calibration/camera_calibration.py` owns checkerboard detection, intrinsic loading,
  and the `image` and `two-videos` calibration commands.
- `src/pose/mediapipe_pose.py` owns MediaPipe extraction and the per-camera PnP
  placement of its 33 world joints.
- `src/registration/rigid_registration.py` owns 3D RANSAC, ICP, scale normalization, and
  joint smoothing.
- `src/registration/estimate_stereo_pose_2d.py` estimates camera rotation and unit
  translation direction from 2D joints or SIFT matches.
- `src/analysis/inspect_segmented_sift_stereo.py` compares 10-frame SIFT stereo
  rotation fits with and without MediaPipe person segmentation.
- `src/pose/extract_binned_mediapipe.py` writes synchronized pose caches;
  `src/analysis/analyze_binned_pose_alignment.py` evaluates 2 s and 5 s bins;
  `src/analysis/stereo_pose_comparison.py` compares global, bin, and framewise poses
  and can regenerate the rotation-stability report.
- `src/fusion/fuse_skeletons.py` combines aligned 3D joints by visibility;
  `src/fusion/skeleton_fusion.py` contains the shared weighted-average operation;
  `src/visualization/visualize_fused_trajectory.py` embeds their per-frame XYZ vectors;
  `src/visualization/render_trajectory_video.py` puts moving embeddings beside both videos;
  `src/visualization/render_three_skeleton_trajectories.py` compares all three skeletons.

In the analysis scripts, `F` means synchronized frames, `J=33` MediaPipe
joints, and `N` matched points. `uv` is `(F, J, 2)` in native pixels;
`camera_xyz` is `(F, J, 3)`; `fit_mask` is `(F, J)`. Every `R_12,t_12` maps
camera 1 coordinates into camera 2 coordinates.

## Camera calibration

`src/calibration/camera_calibration.py image` demonstrates a constrained one-image
checkerboard fit. One image cannot determine unrestricted intrinsics, so the
script fixes focal-length equality, principal point, skew, and distortion.
The 2 cm square size is a placeholder until physically measured.

```bash
python -m src.calibration.camera_calibration image \
  --image /path/to/checkerboard.heic \
  --out outputs/checkerboard_demo
```

`src/calibration/camera_calibration.py two-videos` collects distinct board views from each
calibration video, calls OpenCV calibration, and saves one intrinsic matrix
and distortion vector per camera as NumPy arrays. It fixes the third radial
distortion coefficient by default.

```bash
python -m src.calibration.camera_calibration two-videos \
  --camera1-video /path/to/camera1_checkerboard.mov \
  --camera2-video /path/to/camera2_checkerboard.mov \
  --out outputs/video_camera_calibration
```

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

## Fit camera pose from independent 3D skeletons

`src/pose/project_independent_skeletons.py` runs MediaPipe separately on both
videos. Each video's 3D pose is placed in its own camera coordinates with PnP.
Corresponding MediaPipe joint indices across paired frames then give 3D point
pairs for a rigid rotation-and-translation RANSAC fit. The resulting camera-1
to camera-2 transform projects camera 1's 3D joints onto camera 2's image; its
inverse projects camera 2's joints onto camera 1's image. This mode does **not**
fit the transform to the stereo-triangulated `camera1_xyz` and `camera2_xyz`,
which were already related by the checkerboard transform.

```bash
python -m src.pose.project_independent_skeletons \
  --recordings assets/recordings \
  --calibration outputs/video_camera_calibration \
  --out outputs/independent_3d_fit
```

To exclude face landmarks from **both** the per-camera PnP rotation and
translation and the cross-camera registration, pass `--no-face` at this first
stage. It uses only MediaPipe joints 11–32 for the PnP RANSAC/refinement and
the later 3D RANSAC fit, and omits face points from saved joints and videos:

```bash
python -m src.pose.project_independent_skeletons \
  --no-face \
  --out outputs/independent_3d_fit_no_face
```

The same camera intrinsic files and centered camera-2 crop convention as the
stereo overlay script are used. MediaPipe downloads its pose model on the
first run if it is not cached. The output contains two cross-projection MP4s,
`cross_camera_joints.npz`, and `summary.json`. Use `--max-frames 300` for a
short run. The videos must show one corresponding person with aligned starts
and matching nominal FPS. MediaPipe 3D positions and per-camera PnP are approximate, and
the two independently inferred poses may have different scale; inspect the
3D fit residual and cross-projection errors before treating the transform as
camera calibration. Its reprojection errors are in-sample diagnostics.

### Refine the 3D alignment with ICP

After generating `cross_camera_joints.npz`, run:

```bash
python -m src.pose.project_independent_skeletons_icp \
  --input outputs/independent_3d_fit/cross_camera_joints.npz \
  --recordings assets/recordings \
  --calibration outputs/video_camera_calibration \
  --out outputs/independent_3d_icp
```

ICP starts from the RANSAC camera transform. At each iteration it transforms
camera 1's 3D joints, finds mutual nearest neighbors among camera 2's 3D
joints **within the same video frame**, rejects matches beyond 0.2 m, keeps
the closest 90%, and refits one rigid rotation and translation with SVD. This
step discovers correspondences by 3D proximity rather than joint number.
The default fit uses body joints; `--include-face-in-fit` also allows face
points. `--max-distance-m`, `--trim-fraction`, and `--icp-iters` control the
refinement. ICP is local, so the labeled-joint RANSAC initialization is
important. Nearby or symmetric joints can still be matched incorrectly.

The output contains both ICP cross-projection MP4s, updated joint arrays,
`summary.json` comparing RANSAC and ICP errors, and `error_over_time.png`.
The saved 3D arrays are reused, so this step does not rerun MediaPipe.

To match the two skeletons' **body size separately in each frame**, run:

```bash
python -m src.pose.project_independent_skeletons_icp \
  --per-frame-scale \
  --compare-to-icp outputs/independent_3d_icp/cross_camera_joints_icp.npz \
  --out outputs/independent_3d_icp_per_frame_scale
```

This defines body size as the centered RMS distance of corresponding visible
body joints (indices 11–32). It scales camera 1's 3D skeleton about its body
center so that its size equals camera 2's in that frame, then refits RANSAC and
ICP. The inverse scaling is applied when projecting camera 2 back onto camera
1. The summary reports the mean and spread of the framewise scale factors; the
NPZ stores every factor and normalized 3D skeleton. With `--compare-to-icp`,
the error plot includes RANSAC, unscaled ICP, and scaled ICP. Matching this
size statistic exactly does not guarantee lower reprojection error because
the independent 3D skeleton shapes can differ.

### Body-only output and joint-jitter experiment

The ICP fit already excludes face joints by default. For a fully body-only
pipeline, start with the `--no-face` PnP output above, then pass it to ICP.
Using `--no-face` only at the ICP step cannot undo a face-dependent PnP fit:

```bash
python -m src.pose.project_independent_skeletons_icp \
  --input outputs/independent_3d_fit_no_face/cross_camera_joints.npz \
  --no-face \
  --out outputs/body_only_icp_pnp_no_face

python -m src.pose.project_independent_skeletons_icp \
  --input outputs/independent_3d_fit_no_face/cross_camera_joints.npz \
  --no-face --per-frame-scale \
  --out outputs/body_only_scaled_icp_pnp_no_face
```

To test whether small 3D joint-location errors explain some of the remaining
misalignment, run:

```bash
python -m src.registration.optimize_body_skeleton_alignment \
  --input outputs/independent_3d_fit_no_face/cross_camera_joints.npz \
  --baseline-icp outputs/body_only_icp_pnp_no_face/cross_camera_joints_icp.npz \
  --baseline-scaled-icp outputs/body_only_scaled_icp_pnp_no_face/cross_camera_joints_icp.npz \
  --out outputs/body_only_gaussian_pnp_no_face
```

This searches Gaussian temporal smoothing widths, optional per-frame body
size matching, and bounded per-joint 3D offsets. The offsets are medians of
training-frame 3D residuals, capped at each candidate's maximum; they are
constant per joint rather than freely adjusted in every frame. Every fifth
frame is held out while choosing settings by body-only cross-projection error
against the **original, unsmoothed 2D detections**. A second held-out split
checks the selected settings. The selected method is refit on all frames and
renders both body-only MP4s. `body_error_over_time.png` compares methods, and
`scale_difference_over_time.png` plots the framewise camera-2-versus-camera-1
body size difference against time. These are pose-model diagnostics, not a
measurement of anatomically exact joint centers.

To compare the eight saved independent-3D variants on the same body-joint
errors, run `python -m src.analysis.plot_unified_alignment_errors`. It creates
`outputs/unified_alignment_error_over_time.png` and
`outputs/unified_alignment_error_summary.json`. If the earlier
`final_proj/outputs/all_frames_stereo` runs are available, the figure also
includes a separate stereo-triangulation row. COCO and MediaPipe use different
body joints, so compare within a row. The script checks that variants within
each family have matching frames and valid-joint masks.

The top stereo row also plots MediaPipe 3D back-projected into its **own**
camera image: a dashed line for the original face-assisted PnP fit and a
dotted line for body-only PnP. These use the saved independent 3D joints,
the same camera intrinsics and lens distortion, and the same visibility mask
as the cross-camera runs. Their 2D reference comes from MediaPipe, whereas
stereo triangulation uses COCO Keypoint R-CNN detections; compare their trends
with that detector difference in mind. The lower rows remain cross-camera
projection errors.

The unified figure uses one shared vertical pixel-error scale. The same
script also classifies camera-specific depth motion from the earlier
triangulated 3D body joints. The detector smooths each joint over 0.25 s and
marks a frame when at least three visible body joints move along camera Z at
0.25 torso lengths/s or faster and their Z speed exceeds their XY speed. It
joins gaps up to 0.20 s and keeps intervals at least 0.33 s long. These
thresholds use torso-relative speed because the checkerboard square size is
still a placeholder. The summary JSON lists frame intervals and separate
RMS errors for depth-motion and other frames; the same values are tabulated
in `outputs/unified_depth_motion_error_table.csv`, and exact frame masks are
saved in `outputs/unified_depth_motion_masks.npz`. The motion labels come from
stereo triangulation, so they are estimates rather than independent ground
truth.

For anatomical error curves, run `python -m src.analysis.plot_joint_group_errors`.
It saves one PNG per alignment mode, with Yu and Karla panels, in
`outputs/joint_group_error_plots/`. Each line is the per-frame arithmetic
mean of available joint pixel errors in a disjoint group: face, left arm and
hand, right arm and hand, torso, or legs. Shoulders and hips belong to torso;
elbows, wrists, and hands belong to arms; knees, ankles, and feet belong to
legs. Figures within each detector family use the same vertical scale.
`joint_group_error_summary.json` records group membership and pooled means.
Face lines are absent when the saved mode excluded face errors.
The two triangulation group figures also include dashed MediaPipe
same-camera back-projection lines in matching group colors; their solid
lines show stereo triangulation. Both detectors use their own joint sets.

### Match 3D joints within body parts

Run body-part ICP on the PnP cache generated with `--no-face`:

```bash
python -m src.registration.fit_body_part_icp \
  --input outputs/independent_3d_fit_no_face/cross_camera_joints.npz \
  --out outputs/body_part_icp_pnp_no_face

python -m src.registration.fit_body_part_icp \
  --input outputs/independent_3d_fit_no_face/cross_camera_joints.npz \
  --per-frame-scale \
  --out outputs/body_part_icp_scaled_pnp_no_face
```

This compares standard global ICP with (1) one global camera rotation and
translation using nearest-neighbor matches restricted to the same body part
and (2) a separate rotation and translation for each body part. Matching
stays within each synchronized frame. The four disjoint parts are left
arm/hand, right arm/hand, torso, and legs. Every fifth frame is held out
while fitting the other frames; both held-out and full-frame refit errors
are saved in `summary.json`. Each of the two part-based methods has Yu and
Karla overlay MP4s and an NPZ in its own subfolder. The root folder also
contains an error-over-time comparison and a held-out body-part bar plot.
Separate per-part transforms form a diagnostic warp, not a single physical
camera pose.

### One RANSAC camera transform from all body-part matches

The first independent-3D fit already estimates one rotation and translation
with RANSAC over labeled body joints from all paired frames. To first discover
additional 3D correspondences within each body part, then robustly fit one
shared transform over all frames, run:

```bash
python -m src.registration.fit_body_part_ransac \
  --input outputs/independent_3d_fit_no_face/cross_camera_joints.npz \
  --out outputs/body_part_global_ransac_pnp_no_face

python -m src.registration.fit_body_part_ransac \
  --input outputs/independent_3d_fit_no_face/cross_camera_joints.npz \
  --per-frame-scale \
  --out outputs/body_part_global_ransac_scaled_pnp_no_face
```

For each synchronized frame, mutual nearest 3D neighbors are found inside
the same arm, torso, or leg group. A labeled-joint RANSAC initializes the
search; two rounds of matching and RANSAC produce one final `R_12` and
`t_12`. The saved NPZ records matched joint pairs and RANSAC inliers. The
summary compares labeled-joint RANSAC and part-matched RANSAC on every fifth
held-out frame, then reports an all-frame refit. The root output folder has
both cross-projection MP4s and an error-over-time plot. Face joints are
excluded from PnP and this registration. Per-frame scale normalization is
diagnostic and changes the geometric meaning of the fitted transform.

### Stereo pose directly from 2D correspondences

`src/registration/estimate_stereo_pose_2d.py` estimates two independent camera1-to-camera2
poses from the recordings and the existing camera intrinsics:

```bash
python -m src.registration.estimate_stereo_pose_2d
```

The **joints** route pairs MediaPipe body landmark numbers 11–32 in both
views on all synchronized frames (face points are excluded). The **features**
route samples the videos every 24 frames, detects SIFT keypoints, matches
descriptors with two nearest neighbors in both directions, applies a 0.75
distance-ratio test, and keeps mutual matches. Each route undistorts its 2D
points using the calibrated `K` and distortion coefficients, fits one
essential matrix with RANSAC across the pooled matches, and recovers one
`R_12` and unit-length `t_12` with cheirality. The camera-2 centered-crop
principal-point correction is applied to its full-width recording.

Outputs are in `outputs/stereo_pose_2d`: separate `.npy` matrices, an `.npz`
with both fits and residuals, `summary.json` comparing their rotations and
translation directions to the independent-3D Procrustes estimate, an
epipolar-error plot, and a feature-match preview. Every fifth frame is held
out when measuring 2D epipolar error before the final all-frame refit.
Unlike a checkerboard with known 3D geometry, unconstrained 2D matches only
determine translation **direction**. Neither result supplies a metric camera
baseline without an external physical scale. High epipolar error on some
body poses can reflect noisy joint detections, imperfect intrinsics, or
timing differences.

To cross-project both independent 3D skeletons with the new 2D-derived
rotations and measure their 2D joint errors over all 765 paired frames:

```bash
python -m src.analysis.evaluate_stereo_pose_projection --render
```

The original 3D R/T is the baseline. For each 2D method, `fixed_t` substitutes
its rotation while retaining the original 3D translation; this isolates the
rotation change but is not a self-consistent stereo pose. `fitted_t` combines
the 2D rotation and translation **direction** with one robust translation
magnitude estimated from the paired 3D skeleton joints. That magnitude is
still approximate, and makes the result partly dependent on the 3D skeletons.
All variants use the same body-joint evaluation mask. The script also fits an
independent rigid 3D `R,T` by RANSAC in **each** frame, and includes saved
global ICP, scaled ICP, Gaussian joint-offset, and scaled body-part RANSAC
results when their frame numbers and body-joint masks match exactly. The
earlier COCO per-frame translation mode uses a different detector and joint
set, so it is kept out of this direct pixel-error comparison.

The output folder `outputs/stereo_pose_projection` contains both camera
overlay videos for the four 2D variants and per-frame 3D RANSAC. The main
`error_over_time.png` compares 2D stereo and per-frame 3D fits;
`error_over_time_other_fits.png` compares earlier global fitting methods;
`error_over_time_fixed_t.png` shows the fixed-translation diagnostic;
`framewise_pose_variation.png` shows how much the per-frame 3D poses move
relative to the global 3D pose. `projection_comparison.npz` and
`summary.json` contain all error arrays and metrics. The projection metrics
are in-sample because the 3D baseline, per-frame fits and translation scale
fits use the evaluated frames. Per-frame camera poses are an error-fitting
diagnostic, not one static camera calibration.

### Nonoverlapping 2-second and 5-second motion bins

To test whether movement and unstable MediaPipe 3D joints distort the single
camera-to-camera rotation, rerun pose detection on every original frame in
three modes: one continuous VIDEO tracker per camera, a fresh VIDEO tracker
at each bin boundary, and independent IMAGE detections (no temporal tracker).
Then compare four clearly named camera rotations: **global R from 2D SIFT**
(the feature-based stereo idea), **bin R from 2D SIFT**, **global R from
MediaPipe 3D skeletons**, and **bin R from MediaPipe 3D skeletons**. The two
MediaPipe 3D estimates are made separately for each inference mode.

```bash
./.venv/bin/python -m src.pose.extract_binned_mediapipe --mode continuous
./.venv/bin/python -m src.pose.extract_binned_mediapipe --mode reset --bin-seconds 2
./.venv/bin/python -m src.pose.extract_binned_mediapipe --mode reset --bin-seconds 5
./.venv/bin/python -m src.pose.extract_binned_mediapipe --mode image
./.venv/bin/python -m src.analysis.analyze_binned_pose_alignment
```

Bins have no overlap; the final bin may be shorter. The experiment uses the
same decoded frames, 640-pixel MediaPipe inference width, intrinsics, and
corresponding body joints 11–32 in all three MediaPipe modes. Per-camera PnP
places the hip-centered MediaPipe world joints into camera coordinates. Within
each bin, rigid RANSAC fits 3D `R_12,t_12` to the first 80% of frames and
scores cross-projection to both cameras on the final 20%. A global 3D RANSAC
fit uses the union of the bin training frames and is evaluated on those same
held-out frames. Only body joints valid in all three inference modes enter
either 3D fit or comparison.

For 2D SIFT, frames are sampled every eight original frames at 1280-pixel
width. The existing symmetric k=2 nearest-neighbor and 0.75 ratio rule forms
feature pairs. `src/analysis/analyze_binned_pose_alignment.py` creates or reuses
`outputs/binned_pose/sift_pairs_stride8.npz`; it contains paired (N, 2)
native-pixel points, (N,) frame indices, and (N,) descriptor distances.
Calibrated essential-matrix RANSAC and `recoverPose` fit one
global SIFT R from the union of training frames and one SIFT R per bin from
that bin's training frames. Median Sampson error is measured on the held-out
SIFT matches in the final 20% of each bin. 2D SIFT determines translation
direction but not metric distance, so a SIFT R alone has no cross-projected
body RMS in pixels. The SIFT rotations are compared with the 3D skeleton
rotations by their relative angle in degrees. The 2-second and 5-second
experiments have different held-out frame sets, so each has its own global
2D SIFT and global 3D MediaPipe training fit. The earlier global 2D SIFT
result sampled every 24 frames; its angle from each new training fit is
recorded in the summary JSON.

The still/moving labels use the bottom/top quartile of median 2D body-joint
displacement per bin, normalized by torso length; they do not depend on the
estimated 3D poses. The analysis also records camera-to-camera leg-bone length
disagreement, PnP-derived hip-depth motion, tracker-reset changes in 2D and
world coordinates, and each
bin's rotation angle from the feature-based stereo estimate and the initial
checkerboard estimate. Those rotations are comparison references, not verified
ground truth. The `outputs/binned_pose/analysis` folder contains per-bin 3D
and SIFT CSVs, summary JSONs, named rotation arrays, motion/rotation/quality
plots, and SIFT held-out epipolar plots for both bin durations.
`{2,5}s_global_vs_bin_error.png` is a separate **all-frame, in-sample**
comparison: it refits one global 3D R,T using every frame and every body joint
valid in all three modes, and one 3D R,T per bin using that bin's frames and
the same joint rule. It then scores both on those same frames. Its companion files are
`{2,5}s_all_frame_projection.csv` and `{2,5}s_all_frame_3d_transforms.npz`.
These errors describe fit to the available detections, not independent
generalization or anatomical accuracy. In these figures, gray is the global
MediaPipe 3D fit, blue is the per-bin MediaPipe 3D fit, and pale orange/blue
background bands mark bins with the most/least observed 2D movement. SIFT is
not used for either error curve. `2s_bin_diagnostics.png` also plots
the rotation differences between continuous, reset, and IMAGE modes, plus
their held-out pixel-error changes relative to continuous. Pixel errors are
measured against MediaPipe 2D joints, so they are not anatomical ground
truth; the 2D motion proxy can understate movement mainly along depth.
The depth diagnostic also depends on the estimated 3D skeleton and PnP, so it
is not used to assign still/moving labels.

For a direct five-method comparison on the fresh 2-second pose caches, run:

```bash
./.venv/bin/python -m src.analysis.stereo_pose_comparison --mode continuous
./.venv/bin/python -m src.analysis.stereo_pose_comparison --mode reset
./.venv/bin/python -m src.analysis.stereo_pose_comparison --mode image
```

This fits one pooled global R,T from all MediaPipe 3D body pairs, one R,T within
each nonoverlapping 2-second bin, and one R,T per synchronized frame. It also
forms a second global R,T from the framewise estimates: average the current
frame rotations and translations, reject frames with large angular or
translation deviations using median/MAD thresholds, then average the retained
frame estimates again. Repeat until the retained set is stable. SVD projects
only the final mean matrix to a valid rotation with determinant +1; individual
frame estimates are not changed. The single resulting R,T is applied to every
frame. No pooled 3D-joint RANSAC is rerun for this mean method. It also fits one
global R and unit translation direction from the cached 2D SIFT matches.
Since essential-matrix stereo cannot determine translation magnitude, the
SIFT pose uses a single magnitude estimated from the **continuous MediaPipe
3D** body pairs. That magnitude is frozen for all modes and frames; the SIFT
pixel-error curve is therefore not independent of MediaPipe 3D.

Each pose sends camera 1's 3D joints into camera 2 and camera 2's 3D joints
into camera 1, using the same body joints valid in all three inference modes.
The main score is the mean distance in pixels to the detected 2D joints,
averaged across both directions for every frame. A secondary score uses each
3D fit's RANSAC inliers. For the inlier-frame mean and SIFT poses, the subset
means joints
whose 3D residual under the hybrid SIFT pose is at most 0.15 m; SIFT's own RANSAC inliers are
image **features**, not skeleton joints. The method-specific inlier scores
select different joints and should not be used as a fair ranking. All scores
use frames included in fitting, and MediaPipe 2D joints are the reference,
not anatomical ground truth.

Results are in `outputs/binned_pose/analysis/four_pose_comparison/`: each mode
has `*_per_frame.csv`, `*_per_bin.csv`, `*_summary.json`, `*_transforms.npz`,
`*_pixel_error_over_time.png`, `*_rotation_cosine_over_time.png`,
`*_rotation_identity_distance_over_time.png`, and `*_frame_pose_outliers.png`.
The `sift_feature_matches/` folder contains evenly spaced synchronized frame
pairs with green global-RANSAC inlier matches and red outliers. The CSV includes
each camera's error separately, all-joint and inlier-only means, inlier counts,
pairwise SO(3) rotation cosines, relative-rotation distances to identity, and
translation direction cosines. Rotation cosine is
`[trace(Ra @ Rb.T) - 1] / 2`; one means the two fitted rotations agree, not
that either is the physical camera rotation. The alternative identity distance
is `||Ra @ Rb.T - I||_F`; zero means agreement. `||R @ R.T - I||_F` instead checks
only whether one estimated rotation is orthogonal, so it is not a similarity
measure between two different camera rotations.

To inspect feature geometry on the person alone, run:

```bash
./.venv/bin/python -m src.analysis.inspect_segmented_sift_stereo
```

This selects 10 evenly spaced synchronized frame pairs from the cached SIFT
frame indices. MediaPipe segments the person independently in each camera;
SIFT detects and matches features only inside the person masks. One calibrated
essential-matrix RANSAC fit pools those 10 frames and saves `body_sift_R_12.npy`
and the unit translation direction. The script also fits the unmasked matches
from exactly the same 10 frames. `outputs/binned_pose/analysis/body_sift_10_frames/`
contains the masks, segmented views, green/red RANSAC match overlays,
`inlier_location_grid.png`, `per_frame.csv`, and `summary.json`. A match
concentration on one nearly planar clothing region can make the estimated
rotation unstable even when many matches pass the epipolar inlier test.

To exclude the printed upper-chest band before SIFT matching, run:

```bash
./.venv/bin/python -m src.analysis.inspect_segmented_sift_stereo --exclude-chest-text
```

This writes `outputs/binned_pose/analysis/body_sift_10_frames_no_chest_text/`
with chest exclusion masks, revised match overlays, and a comparison with the
original body-only rotation. The excluded polygon follows the detected
shoulders and hips in each view. `leave_one_frame_out.csv` refits after dropping
each sampled frame to show whether the 10-frame rotation depends on one frame.
The run also compares cross-projection pixel errors for person-only SIFT,
whole-scene SIFT, and a 3D-skeleton RANSAC fit on the same 10 frames. It saves
`projection_pixel_error_10_frames.png`, `projection_errors_per_frame.csv`, and
the numeric `projection_comparison` section of `summary.json`. The two reported
protocols use each method's usual translation or the same median-translation
fitting rule for all three rotations. Both score identical body joints in both
cameras; these in-sample pixel errors use MediaPipe 2D detections as reference.

In each diagnostics figure, panels A–G mean: (A) visible 2D body movement,
(B) angular difference between each bin rotation and the global 2D SIFT
rotation, (C) angular difference between the SIFT and MediaPipe 3D rotations
from the same bin, (D) how changing MediaPipe inference mode changes its 3D
rotation, (E) held-out cross-camera projection error against continuous-mode
2D joints, (F) that error minus the continuous-mode error, and (G) estimated
leg-bone length disagreement between cameras. Smaller angles mean greater
agreement, not necessarily greater accuracy; panel F values below zero mean
less pixel error than continuous mode. Continuous VIDEO tracks through the
whole recording, reset VIDEO restarts tracking at bin boundaries, and IMAGE
detects each frame independently.

To compare rotation stability without using 2D landmark reprojection error
as a truth measure, run:

```bash
./.venv/bin/python -m src.analysis.stereo_pose_comparison --rotation-stability-only
```

This reads the saved 2-second and 5-second fits and writes
`{2,5}s_rotation_stability.png`, `{2,5}s_rotation_stability.csv`, and
`rotation_stability_summary.json` in `outputs/binned_pose/analysis`.
For each bin and method, it reports
`cos(theta) = (trace(R_bin @ R_global.T) - 1) / 2`, where `theta` is the
camera-rotation difference. A value of 1 means the fitted rotations agree.
The SIFT curve compares SIFT bin R with SIFT global R. Each MediaPipe curve
compares its own inference mode's 3D bin R with that mode's 3D global R.
These global fits include each bin's training frames, so the comparison is
descriptive rather than independent validation. A fixed camera pair should
have one physical R; differences in fitted R are estimator variability.
The plot also shows 2D image-joint motion, MediaPipe/PnP-inferred hip-depth
change, and the 3D RANSAC inlier fraction. The depth proxy itself may be
noisy, and neither motion series is ground-truth movement in depth.

## Fuse the two 3D skeletons and visualize motion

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
./.venv/bin/python -m src.visualization.visualize_fused_trajectory \
  --input outputs/fused_skeletons/continuous_global_3d.npz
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

## Three-camera pipeline and recording02 preset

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
