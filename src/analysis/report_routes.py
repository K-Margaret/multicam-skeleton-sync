"""Score the six skeleton-transfer routes used in the report.

Every route is scored on the same visible body joints in each of the six
directed camera transfers. The output is agreement between estimated poses,
not ground-truth 3D accuracy.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.analysis.raw_pose_rotation_transfer import fit_origin_rotation_ransac
from src.pipeline.multicam_config import OUTPUT_ROOT
from src.registration.rigid_registration import (fit_rigid_ransac, mean_rotation,
                                                 rotation_angle_deg)


CAMERAS = ('camera1', 'camera2', 'camera3')
PAIRS = (('camera1', 'camera2'), ('camera1', 'camera3'), ('camera2', 'camera3'))
ANCHOR_PAIRS = PAIRS[:2]
DIRECTIONS = tuple((a, b) for a in CAMERAS for b in CAMERAS if a != b)


def load_npz(path):
    with np.load(path) as loaded:
        return {key: loaded[key] for key in loaded.files}


def translation_pose_path(root, subject):
    path = root / 'poses' / f'{subject}.npz'
    meta = root / 'poses' / f'{subject}.json'
    if json.loads(meta.read_text()).get('pose_placement') == 'translation_only':
        return path
    return root / 'placement_comparison/translation_only/poses' / f'{subject}.npz'


def fit_camera(pose):
    """One camera-space rigid fit per subject recording, anchored at camera1."""
    count = len(pose['frames'])
    result = {}
    for source, target in ANCHOR_PAIRS:
        x = pose[f'{source}_camera_xyz']
        y = pose[f'{target}_camera_xyz']
        visible = ((pose[f'{source}_visibility'] >= .5)
                   & (pose[f'{target}_visibility'] >= .5))
        mask = (visible & np.isfinite(x).all(2) & np.isfinite(y).all(2)
                & (x[:, :, 2] > 0) & (y[:, :, 2] > 0))
        mask[:, :11] = False
        fitted = fit_rigid_ransac(x[mask], y[mask],
                                  threshold_m=.15, iterations=600)
        result[target] = (np.repeat(fitted['rotation'][None], count, axis=0),
                          np.repeat(fitted['translation'][None], count, axis=0))
    return result


def reference_camera(root, count):
    fit = load_npz(root / 'placement_comparison/translation_only/transforms/rt.npz')
    return {
        camera: (np.repeat(fit[f'{camera}_global_3d_R'][:1], count, axis=0),
                 np.repeat(fit[f'{camera}_global_3d_t'][:1], count, axis=0))
        for camera in CAMERAS[1:]
    }


def camera_pair(source, target, transforms):
    if source == 'camera1':
        return transforms[target]
    if target == 'camera1':
        r, t = transforms[source]
        inverse_r = r.transpose(0, 2, 1)
        return inverse_r, -np.einsum('fij,fj->fi', inverse_r, t)
    r1, t1 = transforms[source]
    r2, t2 = transforms[target]
    r = np.einsum('fij,fjk->fik', r2, r1.transpose(0, 2, 1))
    t = t2 - np.einsum('fij,fj->fi', r, t1)
    return r, t


def project_and_score(pose, xyz_by_direction, calibration):
    pixels, gaps = {}, {}
    for source, target in DIRECTIONS:
        key = f'{source}_to_{target}'
        xyz = xyz_by_direction[key]
        observed = pose[f'{target}_uv']
        target_xyz = pose[f'{target}_camera_xyz']
        visible = ((pose[f'{source}_visibility'] >= .5)
                   & (pose[f'{target}_visibility'] >= .5))
        valid = (visible & np.isfinite(xyz).all(2)
                 & np.isfinite(target_xyz).all(2)
                 & (xyz[:, :, 2] > 0) & np.isfinite(observed).all(2))
        valid[:, :11] = False
        pixel_error = np.full(valid.shape, np.nan)
        gap = np.full(valid.shape, np.nan)
        if valid.any():
            image, _ = cv2.projectPoints(xyz[valid].reshape(-1, 1, 3),
                                         np.zeros(3), np.zeros(3),
                                         *calibration[target])
            pixel_error[valid] = np.linalg.norm(
                image.reshape(-1, 2) - observed[valid], axis=1)
            gap[valid] = np.linalg.norm(xyz[valid] - target_xyz[valid], axis=1)
        pixels[key], gaps[key] = pixel_error, gap
    return pixels, gaps


def camera_xyz(pose, transforms):
    result = {}
    for source, target in DIRECTIONS:
        r, t = camera_pair(source, target, transforms)
        result[f'{source}_to_{target}'] = (
            np.einsum('fij,fkj->fki', r, pose[f'{source}_camera_xyz'])
            + t[:, None, :])
    return result


def raw_xyz(pose, rotations, placements):
    result = {}
    for source, target in DIRECTIONS:
        r = rotations[source, target]
        world = pose[f'{source}_world_xyz']
        rotated = (np.einsum('fij,fkj->fki', r, world) if r.ndim == 3
                   else world @ r.T)
        result[f'{source}_to_{target}'] = rotated + placements[target][:, None, :]
    return result


def filtered_mean(rotations, return_details=False):
    valid = np.isfinite(rotations).all((1, 2))
    accepted = valid.copy()
    if valid.sum() < 6:
        raise ValueError('Too few frame rotations')
    history = []
    stabilized = False
    for _ in range(10):
        center = mean_rotation(rotations[accepted])
        angles = np.full(len(rotations), np.nan)
        angles[valid] = [rotation_angle_deg(r, center) for r in rotations[valid]]
        current = angles[accepted]
        median = np.median(current)
        cutoff = max(5., float(median + 3 * 1.4826
                                * np.median(np.abs(current - median))))
        new = valid & (angles <= cutoff)
        history.append({'retained_frames': int(new.sum()),
                        'cutoff_deg': cutoff})
        if new.sum() < 6:
            raise ValueError('Too few retained rotations')
        if np.array_equal(new, accepted):
            stabilized = True
            break
        accepted = new
    result = mean_rotation(rotations[accepted])
    if return_details:
        return result, {'valid_frames': int(valid.sum()),
                        'retained_frames': int(accepted.sum()),
                        'passes': len(history), 'stabilized': stabilized,
                        'history': history}
    return result


def filter_diagnostics(root, subject):
    """Record the actual rejection passes for each raw-pose camera pair."""
    raw = load_npz(root / 'raw_pose_rotation_transfer' / subject
                   / 'raw_pose_rotation_transfer.npz')
    details = {}
    for first, second in PAIRS:
        _, summary = filtered_mean(raw[f'{first}_to_{second}_R'],
                                   return_details=True)
        details[f'{first}_to_{second}'] = summary
    return details


def fixed_raw_rotations(pose, raw, method):
    result = {}
    for first, second in PAIRS:
        if method == 'pooled_global_R':
            x = pose[f'{first}_world_xyz']
            y = pose[f'{second}_world_xyz']
            good = (np.isfinite(x).all(2) & np.isfinite(y).all(2)
                    & (pose[f'{first}_visibility'] >= .5)
                    & (pose[f'{second}_visibility'] >= .5))
            good[:, :11] = False
            rotation = fit_origin_rotation_ransac(
                x[good], y[good], threshold_m=.15,
                iterations=600, seed=0)['rotation']
        else:
            rotation = filtered_mean(raw[f'{first}_to_{second}_R'])
        result[first, second] = rotation
        result[second, first] = rotation.T
    return result


def composed_reference(pose, reference, placements):
    result = {}
    source_t = placements['camera1']
    for camera in CAMERAS[1:]:
        r = reference[camera][0]
        target_t = placements[camera]
        t = target_t - np.einsum('fij,fj->fi', r, source_t)
        result[camera] = r, t
    return result


def evaluate_subject(root, subject):
    pose = load_npz(translation_pose_path(root, subject))
    raw = load_npz(root / 'raw_pose_rotation_transfer' / subject
                   / 'raw_pose_rotation_transfer.npz')
    calibration = {
        camera: (np.load(root / 'calibration' / f'{camera}_K.npy'),
                 np.load(root / 'calibration' / f'{camera}_dist.npy'))
        for camera in CAMERAS
    }
    placements = {camera: raw[f'{camera}_placement_t'] for camera in CAMERAS}
    count = len(pose['frames'])
    frame_rotations = {}
    for first, second in PAIRS:
        r = raw[f'{first}_to_{second}_R']
        frame_rotations[first, second] = r
        frame_rotations[second, first] = r.transpose(0, 2, 1)
    own = fit_camera(pose)
    reference = reference_camera(root, count)
    methods = {
        'frame_raw_R': project_and_score(pose, raw_xyz(pose, frame_rotations, placements), calibration),
        'same_video_camera_rt': project_and_score(pose, camera_xyz(pose, own), calibration),
        'reference_camera_rt': project_and_score(pose, camera_xyz(pose, reference), calibration),
        'reference_r_composed_frame_t': project_and_score(
            pose, camera_xyz(pose, composed_reference(pose, reference, placements)), calibration),
    }
    for name in ('pooled_global_R', 'filtered_mean_R'):
        rotations = fixed_raw_rotations(pose, raw, name)
        methods[name] = project_and_score(pose, raw_xyz(pose, rotations, placements), calibration)

    common = {
        direction: np.logical_and.reduce([
            np.isfinite(pixel[direction]) & np.isfinite(gap[direction])
            for pixel, gap in methods.values()])
        for direction in (f'{a}_to_{b}' for a, b in DIRECTIONS)
    }
    rows = []
    for method, (pixels, gaps) in methods.items():
        px = {direction: float(np.median(pixels[direction][mask]))
              for direction, mask in common.items()}
        gap = {direction: float(np.median(gaps[direction][mask]))
               for direction, mask in common.items()}
        rows.append({
            'subject': subject, 'method': method,
            'pixel_px': float(np.mean(list(px.values()))),
            'gap_m': float(np.mean(list(gap.values()))),
            'scored_joints': int(sum(mask.sum() for mask in common.values())),
            **{f'{key}_px': value for key, value in px.items()},
            **{f'{key}_m': value for key, value in gap.items()},
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=OUTPUT_ROOT,
                        help='Directory containing poses, calibration, and saved raw rotations')
    parser.add_argument('--subjects', nargs='+', default=['K', 'J', 'M', 'Y'])
    parser.add_argument('--out', type=Path, default=OUTPUT_ROOT / 'report_routes.csv')
    args = parser.parse_args()
    rows = []
    diagnostics = {}
    for subject in args.subjects:
        print('Scoring', subject, flush=True)
        rows.extend(evaluate_subject(args.output_root, subject))
        diagnostics[subject] = filter_diagnostics(args.output_root, subject)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    args.out.with_suffix('.filter.json').write_text(
        json.dumps(diagnostics, indent=2) + '\n')
    print(args.out)


if __name__ == '__main__':
    main()
