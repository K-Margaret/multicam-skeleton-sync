# Camera calibration

Run commands from the repository root. See the [project overview](../../README.md).

## Checkerboard fitting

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
