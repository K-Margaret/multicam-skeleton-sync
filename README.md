# multicam-skeleton-sync

Python tools for checkerboard camera calibration and two-camera skeleton
alignment. The stereo demonstration detects 2D COCO joints, triangulates 3D
joints, and compares each camera's observed skeleton with its 3D reprojection.

Install the Python dependencies with `pip install -r requirements.txt`. The
stereo scripts require Keypoint R-CNN weights separately; pass their local
path with `--weights`. No recordings, photographs, model weights, or generated
results are included in this repository.

## Code map

- `src/camera_calibration.py` owns checkerboard detection, intrinsic loading,
  and the `image` and `two-videos` calibration commands.
- `src/mediapipe_pose.py` owns MediaPipe extraction and the per-camera PnP
  placement of its 33 world joints.
- `src/rigid_registration.py` owns 3D RANSAC, ICP, scale normalization, and
  joint smoothing.
- `scripts/estimate_stereo_pose_2d.py` estimates camera rotation and unit
  translation direction from 2D joints or SIFT matches.
- `scripts/extract_binned_mediapipe.py` writes synchronized pose caches;
  `scripts/analyze_binned_pose_alignment.py` evaluates 2 s and 5 s bins;
  `scripts/stereo_pose_comparison.py` compares global, bin, and framewise poses
  and can regenerate the rotation-stability report.

In the analysis scripts, `F` means synchronized frames, `J=33` MediaPipe
joints, and `N` matched points. `uv` is `(F, J, 2)` in native pixels;
`camera_xyz` is `(F, J, 3)`; `fit_mask` is `(F, J)`. Every `R_12,t_12` maps
camera 1 coordinates into camera 2 coordinates.

## Camera calibration

`src/camera_calibration.py image` demonstrates a constrained one-image
checkerboard fit. One image cannot determine unrestricted intrinsics, so the
script fixes focal-length equality, principal point, skew, and distortion.
The 2 cm square size is a placeholder until physically measured.

```bash
python src/camera_calibration.py image \
  --image /path/to/checkerboard.heic \
  --out outputs/checkerboard_demo
```

`src/camera_calibration.py two-videos` collects distinct board views from each
calibration video, calls OpenCV calibration, and saves one intrinsic matrix
and distortion vector per camera as NumPy arrays. It fixes the third radial
distortion coefficient by default.

```bash
python src/camera_calibration.py two-videos \
  --camera1-video /path/to/camera1_checkerboard.mov \
  --camera2-video /path/to/camera2_checkerboard.mov \
  --out outputs/video_camera_calibration
```

## Stereo skeleton overlays

`scripts/overlay_first_frame_stereo.py` handles the first frame of a paired
recording. `scripts/overlay_all_frames_stereo.py` handles every paired frame
and writes MP4s for both cameras. The full-video script caches pose detections
so later modes reuse the same 2D joints. `--no-face` omits COCO face joints
0–4 from drawing and error calculation.

```bash
python scripts/overlay_first_frame_stereo.py --weights /path/to/keypoint_model.pth
python scripts/overlay_first_frame_stereo.py --no-face --weights /path/to/keypoint_model.pth
python scripts/overlay_all_frames_stereo.py --weights /path/to/keypoint_model.pth
python scripts/plot_stereo_error_over_time.py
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
python scripts/overlay_all_frames_stereo.py --ransac-translation
python scripts/overlay_all_frames_stereo.py --ransac-translation --ransac_n_points 5
```

The temporal mode averages each 3D joint over frames `t-1`, `t`, and `t+1`
before the same RANSAC translation fit. It repeats the edge frame at the start
and end of the video and omits missing 3D joints from each mean.

```bash
python scripts/overlay_all_frames_stereo.py --temporal-average-3d
```

Both modes save camera overlays, per-frame joint arrays, JSON summaries, and
pixel-error plots in `outputs/all_frames_stereo/`. The RANSAC video marks
rejected joints with a red X. Pixel errors use the original recording
resolution. Because the 3D joints are triangulated from the same two 2D
detections, reprojection error is an in-sample stereo-consistency measure,
not independent 3D pose accuracy. Averaging can blur joints during motion.

## Fit camera pose from independent 3D skeletons

`scripts/project_independent_skeletons.py` runs MediaPipe separately on both
videos. Each video's 3D pose is placed in its own camera coordinates with PnP.
Corresponding MediaPipe joint indices across paired frames then give 3D point
pairs for a rigid rotation-and-translation RANSAC fit. The resulting camera-1
to camera-2 transform projects camera 1's 3D joints onto camera 2's image; its
inverse projects camera 2's joints onto camera 1's image. This mode does **not**
fit the transform to the stereo-triangulated `camera1_xyz` and `camera2_xyz`,
which were already related by the checkerboard transform.

```bash
python scripts/project_independent_skeletons.py \
  --recordings assets/recordings \
  --calibration outputs/video_camera_calibration \
  --out outputs/independent_3d_fit
```

To exclude face landmarks from **both** the per-camera PnP rotation and
translation and the cross-camera registration, pass `--no-face` at this first
stage. It uses only MediaPipe joints 11–32 for the PnP RANSAC/refinement and
the later 3D RANSAC fit, and omits face points from saved joints and videos:

```bash
python scripts/project_independent_skeletons.py \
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
python scripts/project_independent_skeletons_icp.py \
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
python scripts/project_independent_skeletons_icp.py \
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
python scripts/project_independent_skeletons_icp.py \
  --input outputs/independent_3d_fit_no_face/cross_camera_joints.npz \
  --no-face \
  --out outputs/body_only_icp_pnp_no_face

python scripts/project_independent_skeletons_icp.py \
  --input outputs/independent_3d_fit_no_face/cross_camera_joints.npz \
  --no-face --per-frame-scale \
  --out outputs/body_only_scaled_icp_pnp_no_face
```

To test whether small 3D joint-location errors explain some of the remaining
misalignment, run:

```bash
python scripts/optimize_body_skeleton_alignment.py \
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
errors, run `python scripts/plot_unified_alignment_errors.py`. It creates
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

For anatomical error curves, run `python scripts/plot_joint_group_errors.py`.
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
python scripts/fit_body_part_icp.py \
  --input outputs/independent_3d_fit_no_face/cross_camera_joints.npz \
  --out outputs/body_part_icp_pnp_no_face

python scripts/fit_body_part_icp.py \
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
python scripts/fit_body_part_ransac.py \
  --input outputs/independent_3d_fit_no_face/cross_camera_joints.npz \
  --out outputs/body_part_global_ransac_pnp_no_face

python scripts/fit_body_part_ransac.py \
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

`scripts/estimate_stereo_pose_2d.py` estimates two independent camera1-to-camera2
poses from the recordings and the existing camera intrinsics:

```bash
python scripts/estimate_stereo_pose_2d.py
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
python scripts/evaluate_stereo_pose_projection.py --render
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
./.venv/bin/python scripts/extract_binned_mediapipe.py --mode continuous
./.venv/bin/python scripts/extract_binned_mediapipe.py --mode reset --bin-seconds 2
./.venv/bin/python scripts/extract_binned_mediapipe.py --mode reset --bin-seconds 5
./.venv/bin/python scripts/extract_binned_mediapipe.py --mode image
./.venv/bin/python scripts/analyze_binned_pose_alignment.py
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
feature pairs. `scripts/analyze_binned_pose_alignment.py` creates or reuses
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

For a direct four-method comparison on the fresh 2-second pose caches, run:

```bash
./.venv/bin/python scripts/stereo_pose_comparison.py --mode continuous
./.venv/bin/python scripts/stereo_pose_comparison.py --mode reset
./.venv/bin/python scripts/stereo_pose_comparison.py --mode image
```

This fits one global R,T from all MediaPipe 3D body pairs, one R,T within each
nonoverlapping 2-second bin, and one R,T per synchronized frame. It also fits
one global R and unit translation direction from the cached 2D SIFT matches.
Since essential-matrix stereo cannot determine translation magnitude, the
SIFT pose uses a single magnitude estimated from the **continuous MediaPipe
3D** body pairs. That magnitude is frozen for all modes and frames; the SIFT
pixel-error curve is therefore not independent of MediaPipe 3D.

Each pose sends camera 1's 3D joints into camera 2 and camera 2's 3D joints
into camera 1, using the same body joints valid in all three inference modes.
The main score is the mean distance in pixels to the detected 2D joints,
averaged across both directions for every frame. A secondary score uses each
3D fit's RANSAC inliers. For SIFT, that subset means joints whose 3D residual
under the hybrid SIFT pose is at most 0.15 m; SIFT's own RANSAC inliers are
image **features**, not skeleton joints. The method-specific inlier scores
select different joints and should not be used as a fair ranking. All scores
use frames included in fitting, and MediaPipe 2D joints are the reference,
not anatomical ground truth.

Results are in `outputs/binned_pose/analysis/four_pose_comparison/`: each mode
has `*_per_frame.csv`, `*_per_bin.csv`, `*_summary.json`, `*_transforms.npz`,
`*_pixel_error_over_time.png`, and `*_rotation_cosine_over_time.png`. The CSV
includes each camera's error separately, all-joint and inlier-only means,
inlier counts, and all six pairwise SO(3) rotation cosines and translation
direction cosines. Rotation cosine is
`[trace(Ra @ Rb.T) - 1] / 2`; one means the two fitted rotations agree, not
that either is the physical camera rotation.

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
./.venv/bin/python scripts/stereo_pose_comparison.py --rotation-stability-only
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
