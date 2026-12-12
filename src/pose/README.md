# Pose extraction and camera placement

Run commands from the repository root. See the [project overview](../../README.md).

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
