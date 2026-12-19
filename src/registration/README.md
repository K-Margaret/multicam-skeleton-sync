# Camera registration

Run commands from the repository root. See the [project overview](../../README.md).

## Compose camera translations from own-view pose placement

For synchronized translation-only MediaPipe pose caches, each camera has a
per-frame own-view translation `T_i = camera_i_xyz - world_i_xyz`. Given a
fixed rotation from camera `i` to camera `j`, estimate the pairwise camera
translation in each frame as `t_ij = T_j - R_ij T_i`, then use a robust
median across frames. The experiment computes camera 1→2, 1→3, and 2→3
directly. The same fitting-video rotation is held fixed when composing
translations from the fitting recording or from J, so the comparisons isolate
the translation source.

```bash
./.venv/bin/python -m src.registration.compose_camera_translations J --render
```

Outputs are under `outputs/recording02/samples/J/own_t_composition/` for
transform arrays, framewise translation candidates, fusion arrays and summary
metrics. Pixel-error plots are under `plots/quality/J/`; 2D cross-camera
overlays, 3D camera skeleton views and vertical comparisons are under
`plots/videos/J/`, with `own_t` in their names. Both recordings' world pose
origins are only approximately the same hip point. Consequently this method
is a diagnostic estimate, and J-derived translations evaluated on J are
in-sample.
The current J video folder keeps the combined comparisons; running `--render`
recreates the standalone clips used to build them.
The 2D overlays apply each pair's own direct translation, including camera
2→3. The 3D fusion retains camera 1 as the common base, so camera 2→3 in
that 3D space is routed through camera 1. The summary records the difference
between direct camera 2→3 and the route through camera 1.

## Independent skeleton registration

Start with the paired camera-space 3D joints from the [pose extraction guide](../pose/README.md).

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

## Stereo pose from 2D correspondences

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
