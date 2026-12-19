# Alignment analysis

Run commands from the repository root. See the [project overview](../../README.md).
The current J video folder keeps combined comparisons; commands below can
regenerate standalone MP4s that were removed during output curation. See the
[visualization guide](../visualization/README.md) for retained video paths.

## Independent pose diagnostics

### Transfer reference R/T after matching body scale

To test whether a difference between the reference person's inferred 3D body
size and J's body size explains the transferred R/T error, run:

```bash
./.venv/bin/python -m src.analysis.compare_scale_normalized_rt J --render
```

The command uses the translation-only reference pose cache when J's baseline
R/T uses that placement convention. It measures the median visible major-bone
length for each camera across each recording. By default, it scales reference
camera 1 to J camera 1's size, reference camera 2 to J camera 2's size, and
reference camera 3 to J camera 3's size. This preserves J's measured
cross-camera size ratios. One constant factor per reference camera is applied
about the visible-body centroid in each frame, preserving its camera-space
location. It fits new global camera 1→2 and 1→3 R/T from those size-matched
reference poses and transfers them to J's original camera-space poses.
J's own scale factors are 1.0, so its original results remain unchanged.

Results are under `outputs/recording02/samples/J/camera_matched_rt/`:
`transforms.npz`, `normalized_reference_pose.npz`, `normalized_pose.npz`,
`fused.npz`, per-frame pixel errors,
and `comparison.json` with the scale factors, baseline versus normalized
cross-camera pixel errors, 3D joint gaps, and own-camera projection errors.
Comparison PNGs are under `outputs/recording02/plots/quality/J/`; `--render`
also writes pixel-overlay and camera-1 XYZ MP4s under
`outputs/recording02/plots/videos/J/`. The matching side-by-side videos are
`3d_global_rt_recording_vs_camera_matched_rt_cross_camera_pixel_overlay_side_by_side.mp4`
and `3d_global_rt_recording_vs_camera_matched_rt_cameras_only_oblique_xyz_side_by_side.mp4`
in that video folder. On J, camera-matched fitting gives mixed pixel-error
changes and increases the median camera 1–2 and camera 1–3 3D joint gaps, so
the measured scale difference does not explain the large transfer mismatch.
For the earlier experiment that instead sets all six skeletons to J camera
1's size, pass `--scale-target common_j_camera1`; its separate results are
under `samples/J/scale_normalized_rt/`. Both methods test sensitivity to
inferred body scale, and a lower cross-camera error alone does not establish
a physical camera transform.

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

## Cross-projection evaluation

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

## Nonoverlapping 2-second and 5-second motion bins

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
## Pixel registered K-to-J diagnostic

Run `./.venv/bin/python -B -m src.analysis.pixel_registered_reference` to test
whether the subject's different image position explains poor transfer of a
camera transform fitted in the K reference recording to J. For each camera,
the program shifts all K 2D joints by the difference between the K and J
median hip positions. It holds the original intrinsic matrix fixed, refits a
translation from each K MediaPipe 3D pose to its shifted 2D joints, and then
fits global camera-pair R/T from the resulting K camera-space skeletons. The
new transform is applied to the unchanged J skeletons. `summary.json` in
`outputs/recording02/samples/J/pixel_registered_reference/` compares median
3D joint gaps and directional cross-camera pixel errors against the original
K transform. A second fit holds K's original camera rotations fixed and
updates translation alone, separating the translation hypothesis from changes
in rotation.

This is a framing sensitivity experiment. Shifting image positions while
keeping K fixed changes the inferred camera rays. It does not recalibrate the
physical cameras. K and J frames are paired by relative recording progress
only for visual comparison; their actions are not synchronized.

## Procrustes versus 2D stereo transfer

Run `./.venv/bin/python -B -m src.analysis.compare_procrustes_stereo_transfer`
to compare global 3D Procrustes fitted on each subject, 2D calibrated stereo
fitted on each subject, and 2D stereo fitted in the separate RT-computation
recording. The 2D stereo method uses paired MediaPipe image joints for its
essential-matrix rotation and 3D pose pairs for translation magnitude. For
each subject, pixel errors use the same joints valid under all three methods.
The report saves `procrustes_vs_2d_stereo.json` and `.csv` under
`outputs/recording02/method_comparison/`. Own-video results are in-sample, so
the scores measure pose alignment rather than independent camera accuracy.
