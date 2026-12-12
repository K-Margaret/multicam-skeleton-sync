# multicam-skeleton-sync

Tools for multicamera calibration, 3D skeleton alignment and fusion, and pose
visualization. The project includes a two-camera demonstration and a
three-camera pipeline with a `recording02` preset.

## Get started

Install dependencies with `pip install -r requirements.txt`, then run commands
from the repository root. For the three-camera pipeline:

```bash
./.venv/bin/python -m src.pipeline.process_multicam
```

The default input layout is `assets/recordings/recording02/`; the default
output root is `outputs/recording02/`. Use `--layout manifest` and
`--video-manifest` for another recording. See the [pipeline guide](src/pipeline/README.md)
for the manifest format, fitting modes, outputs, and other options. The
recordings, model weights, and generated outputs are kept outside Git.

## Code and guides

All programs live physically under `src/`. Run an individual command as
`./.venv/bin/python -m src.<folder>.<module>`. Each guide covers its commands,
methods, and result files:

| Folder | Purpose |
| --- | --- |
| [calibration](src/calibration/README.md) | Camera intrinsics and distortion from checkerboards |
| [pose](src/pose/README.md) | MediaPipe extraction and placement in camera coordinates |
| [registration](src/registration/README.md) | 2D and 3D camera transforms, RANSAC, and ICP |
| [fusion](src/fusion/README.md) | Visibility-weighted 3D skeleton fusion |
| [analysis](src/analysis/README.md) | Cross-camera errors, fit comparisons, and motion-bin diagnostics |
| [visualization](src/visualization/README.md) | Overlays, trajectory maps, and demo videos |
| [pipeline](src/pipeline/README.md) | End-to-end processing and the `recording02` preset |

For the two-camera workflow, start with [calibration](src/calibration/README.md),
then [pose extraction](src/pose/README.md),
[registration](src/registration/README.md),
[fusion](src/fusion/README.md), and
[visualization](src/visualization/README.md).
