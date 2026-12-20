# Multi-camera skeleton alignment — submission

This branch contains the code used for the three-camera alignment report: intrinsic calibration, MediaPipe pose extraction and translation-only placement, camera-space fitting, raw-pose rotation fitting, the six-route comparison, visibility-weighted fusion, and motion embeddings. Older exploratory analyses and viewers have been removed.

The report and its figures are separate deliverables. Raw videos, model weights, generated pose caches, and video-derived images are not tracked in this code branch.

## Recording labels

| Report label | Saved recording key |
| --- | --- |
| Fitting video | `rt` |
| Subject 1 | `K` |
| Subject 2 | `J` |
| Subject 3 | `M` |
| Subject 4 | `Y` |

`camera1` is the left view, `camera3` the center view, and `camera2` the right view. The camera codes remain in saved data paths and array keys; figures and report text use the spatial names.

## Run the analysis

Use Python 3.11 from the repository root. Install `requirements.txt` in a virtual environment and provide the MediaPipe pose model and synchronized camera videos. The default recording layout is described in `src/pipeline/multicam_config.py`; other layouts can use `--layout manifest --video-manifest <file>`.

```bash
python -m pip install -r requirements.txt
python -m src.pipeline.process_multicam --placement translation_only --sequences K J M Y
for subject in K J M Y; do
  python -m src.analysis.raw_pose_rotation_transfer "$subject"
done
python -m src.analysis.report_routes --output-root outputs/recording02 \
  --out outputs/recording02/report_routes.csv
```

The raw-pose rotations now use origin-constrained RANSAC with a 0.15 m joint-residual threshold. The framewise route samples three joints for 100 trials per frame and requires at least six inliers. The pooled raw rotation uses 600 trials across the recording; the filtered mean uses the framewise RANSAC rotations and a separate angular outlier filter. SVD solves each RANSAC candidate and its inlier refit. The last command scores all six directed camera transfers on a common visible-joint mask for each subject. Its six route names correspond to the result tables in the report. It also writes `report_routes.filter.json` with the angular-filter cutoff, retained-frame count, and pass count for each subject and camera pair. The fitting-video camera transform is read from the translation-only fitting cache; each scored recording keeps its own placement translations. To regenerate the selected left-to-center projection examples, run `python -m src.analysis.plot_report_transfer_examples --output-root outputs/recording02 --out-dir outputs/report_figures`.

The report's 3D distances use MediaPipe's hip-centered world landmarks, which are output in meters. The code rotates these landmarks into image orientation but does not rescale them. These are model estimates, not independently measured physical distances. The checkerboard square-size placeholder does not define their scale because this pipeline uses the checkerboard fit for intrinsics and lens distortion. Equal frame indices are treated as synchronized; the repository does not independently verify timing. None of the agreement scores are ground-truth pose accuracy.

## Checks

```bash
python -m unittest discover -s tests -v
```

The report-route command was also checked against the saved outputs for all four subjects: its overall pixel and 3D values reproduce the published tables to the reported precision.
