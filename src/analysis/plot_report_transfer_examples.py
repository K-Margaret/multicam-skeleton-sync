"""Render the four selected left-to-center transfer examples in the report.

Frame IDs were selected after screening for a coherent displacement over a
nearby interval. They are illustrative; recording-wide statistics must use
all valid frames, as in report_routes.py.
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.report_routes import (CAMERAS, camera_pair, camera_xyz,
                                        fit_camera, load_npz, project_and_score,
                                        reference_camera, translation_pose_path)
from src.pipeline.multicam_config import OUTPUT_ROOT


EXAMPLES = [('K', 800, 'Subject 1'), ('J', 388, 'Subject 2'),
            ('M', 326, 'Subject 3'), ('Y', 634, 'Subject 4')]
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
         (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (27, 29), (29, 31), (24, 26), (26, 28), (28, 30), (30, 32)]


def draw(image, uv, color, visibility):
    good = np.isfinite(uv).all(1) & (visibility >= .5)
    good[:11] = False
    points = np.nan_to_num(uv * image.shape[1] / 3840,
                           nan=-99999).astype(int)
    rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    for first, second in EDGES:
        if good[first] and good[second]:
            cv2.line(image, tuple(points[first]), tuple(points[second]),
                     (0, 0, 0), 5, cv2.LINE_AA)
            cv2.line(image, tuple(points[first]), tuple(points[second]),
                     rgb, 3, cv2.LINE_AA)
    for joint in range(11, 33):
        if good[joint]:
            cv2.circle(image, tuple(points[joint]), 4, rgb, -1, cv2.LINE_AA)
    return image


def render_example(root, subject, frame, name, axes):
    source, target = 'camera1', 'camera3'
    pose = load_npz(translation_pose_path(root, subject))
    own = fit_camera(pose)
    reference = reference_camera(root, len(pose['frames']))
    calibration = {camera: (np.load(root / 'calibration' / f'{camera}_K.npy'),
                            np.load(root / 'calibration' / f'{camera}_dist.npy'))
                   for camera in CAMERAS}
    own_errors, _ = project_and_score(pose, camera_xyz(pose, own), calibration)
    ref_errors, _ = project_and_score(pose, camera_xyz(pose, reference), calibration)
    direction = f'{source}_to_{target}'
    with np.errstate(all='ignore'):
        own_frame = np.nanmedian(own_errors[direction][:, 11:], axis=1)
        ref_frame = np.nanmedian(ref_errors[direction][:, 11:], axis=1)
    visible_count = np.sum(
        (pose[f'{source}_visibility'][:, 11:] >= .5)
        & (pose[f'{target}_visibility'][:, 11:] >= .5), axis=1)
    valid = np.isfinite(own_frame) & np.isfinite(ref_frame) & (visible_count >= 12)
    if not valid[frame]:
        raise ValueError(f'{name} frame {frame} has no shared scored joints')

    metadata = json.loads((root / 'poses' / f'{subject}.json').read_text())
    capture = cv2.VideoCapture(metadata['video_paths'][target])
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
    decoded, bgr = capture.read()
    capture.release()
    if not decoded:
        raise ValueError(f'Cannot decode {name} frame {frame}')
    image = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (960, 540))

    for column, (label, transform, errors) in enumerate((
            ('fitting-video r,t', reference, ref_frame),
            ('same-video r,t', own, own_frame))):
        rotation, translation = camera_pair(source, target, transform)
        xyz = (pose[f'{source}_camera_xyz'][frame] @ rotation[frame].T
               + translation[frame])
        uv = np.full((33, 2), np.nan)
        good = np.isfinite(xyz).all(1) & (xyz[:, 2] > 0)
        uv[good] = cv2.projectPoints(xyz[good].reshape(-1, 1, 3),
                                     np.zeros(3), np.zeros(3),
                                     *calibration[target])[0].reshape(-1, 2)
        visibility = np.minimum(pose[f'{source}_visibility'][frame],
                                pose[f'{target}_visibility'][frame])
        shown = draw(image.copy(), pose[f'{target}_uv'][frame], '#ffffff',
                     pose[f'{target}_visibility'][frame])
        shown = draw(shown, uv, '#2563eb', visibility)
        observed = pose[f'{target}_uv'][frame]
        target_good = (np.isfinite(observed).all(1)
                       & (pose[f'{target}_visibility'][frame] >= .5))
        target_good[:11] = False
        center = np.mean(np.quantile(observed[target_good, 0], [.05, .95])) * 960 / 3840
        left = max(0, min(int(center - 320), 320))
        axes[column].imshow(shown[:, left:left + 640])
        axes[column].axis('off')
        axes[column].set_title(f'{name}, frame {frame}: left → center\n'
                               f'{label}: {errors[frame]:.0f} px', fontsize=11)
    difference = ref_frame[valid] - own_frame[valid]
    print(name, 'higher fitting-video fraction', round(float(np.mean(difference > 0)), 3),
          'median difference px', round(float(np.median(difference)), 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=OUTPUT_ROOT)
    parser.add_argument('--out-dir', type=Path, default=Path('report/report_figures'))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for start in (0, 2):
        figure, axes = plt.subplots(2, 2, figsize=(11, 7.5))
        for row, (subject, frame, name) in enumerate(EXAMPLES[start:start + 2]):
            render_example(args.output_root, subject, frame, name, axes[row])
        figure.suptitle('Left → center: target 2D joints (white), transferred source pose (blue)',
                       fontsize=14)
        figure.tight_layout(rect=(0, 0, 1, .95))
        destination = args.out_dir / f'transfer_shift_subjects_{start + 1}_{start + 2}.png'
        figure.savefig(destination, dpi=160)
        plt.close(figure)
        print(destination)


if __name__ == '__main__':
    main()
