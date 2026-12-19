"""Serve an interactive camera-1-anchored 3D view of K and J poses.

Run from the repository root:
    ./.venv/bin/python -m src.visualization.camera_space_viewer
"""

import argparse
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from src.pipeline.multicam_config import OUTPUT_ROOT
from src.visualization.skeleton_edges import BODY_EDGES


CAMERAS = ("camera1", "camera2", "camera3")
STATIC_DIR = Path(__file__).with_name("camera_space_viewer_static")
REFERENCE_TRANSFORMS = OUTPUT_ROOT / "placement_comparison/translation_only/transforms/rt.npz"
SUBJECT_TRANSFORMS = OUTPUT_ROOT / "samples/J/j_fitted_global_3d/transforms.npz"


def load_recording(path: Path, visibility_threshold: float) -> dict:
    with np.load(path) as file:
        frames = np.asarray(file["frames"], dtype=int)
        fps = float(file["fps"])
        cameras = {}
        for camera in CAMERAS:
            xyz = np.asarray(file[f"{camera}_camera_xyz"], dtype=float)
            world = np.asarray(file[f"{camera}_world_xyz"], dtype=float)
            visibility = np.asarray(file[f"{camera}_visibility"], dtype=float)
            valid = (np.isfinite(xyz).all(axis=2) & (xyz[:, :, 2] > 0)
                     & np.isfinite(world).all(axis=2)
                     & (visibility >= visibility_threshold))
            if not valid.any():
                raise ValueError(f"No visible joints in {path}: {camera}")
            # The viewer is for the translation-only cache used by the video.
            offset = xyz - world
            for index in np.flatnonzero(valid.any(axis=1)):
                chosen = offset[index, valid[index]]
                if np.max(np.linalg.norm(chosen - np.median(chosen, axis=0), axis=1)) > 1e-4:
                    raise ValueError(f"{path}: {camera} frame {index} is not T-only")
            cameras[camera] = (xyz, valid)
    if len(frames) < 2 or fps <= 0:
        raise ValueError(f"Invalid frames or frame rate in {path}")
    return {"frames": frames, "fps": fps, "cameras": cameras}


def display_points(xyz: np.ndarray, valid: np.ndarray) -> list:
    # Match the MP4 axis convention: X, camera depth Z, and vertical -Y.
    displayed = np.column_stack((xyz[:, 0], xyz[:, 2], -xyz[:, 1]))
    return [np.round(point, 4).tolist() if is_valid else None
            for point, is_valid in zip(displayed, valid)]


def load_fit(path: Path, method: str) -> dict:
    """Saved global pair transforms map X1 to X2/3: Xi = R_1i X1 + t_1i."""
    rotations = [np.eye(3)]
    translations = [np.zeros(3)]
    with np.load(path) as file:
        for camera in CAMERAS[1:]:
            rotation = np.asarray(file[f"{camera}_{method}_R"], dtype=float)
            translation = np.asarray(file[f"{camera}_{method}_t"], dtype=float)
            if rotation.ndim == 3:
                if not np.allclose(rotation, rotation[0], atol=1e-8):
                    raise ValueError(f"Expected a fixed global rotation: {path} {camera}")
                rotation = rotation[0]
            if translation.ndim == 2:
                if not np.allclose(translation, translation[0], atol=1e-8):
                    raise ValueError(f"Expected a fixed global translation: {path} {camera}")
                translation = translation[0]
            if (rotation.shape != (3, 3) or translation.shape != (3,)
                    or not np.isfinite(rotation).all() or not np.isfinite(translation).all()
                    or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3)
                    or np.linalg.det(rotation) < .99):
                raise ValueError(f"Invalid rigid transform in {path}: {camera}")
            rotations.append(rotation)
            translations.append(translation)
    return {"R": np.stack(rotations).tolist(), "T": np.stack(translations).tolist(),
            "source": str(path), "method": method}


def fit_pair_translations(recording: dict, rotations: list) -> tuple[list, list]:
    """For a chosen fixed R, fit camera-1-to-2/3 T from synchronized 3D joints."""
    reference_xyz, reference_valid = recording["cameras"]["camera1"]
    translations = [np.zeros(3)]
    residuals = [0.]
    for camera_index, camera in enumerate(CAMERAS[1:], start=1):
        target_xyz, target_valid = recording["cameras"][camera]
        rotation = np.asarray(rotations[camera_index], dtype=float)
        mask = reference_valid[:, 11:] & target_valid[:, 11:]
        has_pairs = mask.any(axis=1)
        if has_pairs.sum() < 10:
            raise ValueError(f"Too few paired body frames to fit T for {camera}")
        candidates = (target_xyz[:, 11:] - reference_xyz[:, 11:] @ rotation.T)
        with np.errstate(invalid="ignore"):
            frame_medians = np.nanmedian(
                np.where(mask[has_pairs, :, None], candidates[has_pairs], np.nan),
                axis=1)
        translation = np.median(frame_medians, axis=0)
        if not np.isfinite(translation).all():
            raise ValueError(f"Non-finite fitted T for {camera}")
        errors = np.linalg.norm(
            reference_xyz[:, 11:] @ rotation.T + translation - target_xyz[:, 11:],
            axis=2)[mask]
        translations.append(translation)
        residuals.append(float(np.median(errors)))
    return np.stack(translations).tolist(), residuals


def build_payload(reference_path: Path, subject_path: Path,
                  visibility_threshold: float = .5,
                  reference_transforms: Path = REFERENCE_TRANSFORMS,
                  subject_transforms: Path = SUBJECT_TRANSFORMS) -> dict:
    reference = load_recording(reference_path, visibility_threshold)
    subject = load_recording(subject_path, visibility_threshold)
    clouds = []
    source_clouds = {camera: [] for camera in CAMERAS}
    for recording in (reference, subject):
        for camera in CAMERAS:
            xyz, valid = recording["cameras"][camera]
            points = xyz[valid]
            source_clouds[camera].append(points)
            clouds.append(np.column_stack((points[:, 0], points[:, 2], -points[:, 1])))
    all_points = np.concatenate(clouds)
    low, high = all_points.min(axis=0), all_points.max(axis=0)
    padding = np.maximum(.06 * (high - low), .04)
    low -= padding
    high += padding
    source_bounds = []
    for camera in CAMERAS:
        points = np.concatenate(source_clouds[camera])
        source_bounds.append({"low": points.min(axis=0).tolist(),
                              "high": points.max(axis=0).tolist()})

    identity = np.eye(3).tolist()
    zero = [0., 0., 0.]
    fit_modes = {
        "none": {"R": [identity, identity, identity], "T": [zero, zero, zero],
                 "label": "None (own camera)"},
        "stereo_k": {**load_fit(reference_transforms, "global_2d"),
                     "label": "2D stereo fit · K video"},
        "procrustes_k": {**load_fit(reference_transforms, "global_3d"),
                         "label": "3D Procrustes · K video"},
        "procrustes_j": {**load_fit(subject_transforms, "global_3d"),
                         "label": "3D Procrustes · J video"},
    }
    matched_translations = {}
    matched_residuals = {}
    for mode_name, fit in fit_modes.items():
        fitted = [fit_pair_translations(recording, fit["R"])
                  for recording in (reference, subject)]
        matched_translations[mode_name] = [result[0] for result in fitted]
        matched_residuals[mode_name] = [result[1] for result in fitted]

    reference_frames = reference["frames"]
    subject_frames = subject["frames"]
    matched = np.rint(np.arange(len(reference_frames))
                      * (len(subject_frames) - 1) / (len(reference_frames) - 1)).astype(int)
    frames = []
    for reference_index, subject_index in enumerate(matched):
        camera_poses = []
        for camera in CAMERAS:
            ref_xyz, ref_valid = reference["cameras"][camera]
            j_xyz, j_valid = subject["cameras"][camera]
            camera_poses.append([
                display_points(ref_xyz[reference_index], ref_valid[reference_index]),
                display_points(j_xyz[subject_index], j_valid[subject_index]),
            ])
        frames.append([int(reference_frames[reference_index]),
                       int(subject_frames[subject_index]), camera_poses])
    return {
        "bounds": {"low": low.tolist(), "high": high.tolist()},
        "source_bounds": source_bounds,
        "fit_modes": fit_modes,
        "matched_translations": matched_translations,
        "matched_residuals_m": matched_residuals,
        "fps": {"reference": reference["fps"], "J": subject["fps"]},
        "source_counts": {"reference": len(reference_frames), "J": len(subject_frames)},
        "edges": BODY_EDGES,
        "frames": frames,
        "notes": "One camera-1-anchored view; camera origins are inferred from selected R/t, and K/J advance by relative progress.",
    }


def make_handler(compressed_payload: bytes):
    static = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
        "/style.css": ("style.css", "text/css; charset=utf-8"),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/data":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(compressed_payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(compressed_payload)
                return
            if path == "/health":
                body = b"ok\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path not in static:
                self.send_error(404)
                return
            filename, content_type = static[path]
            content = (STATIC_DIR / filename).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path,
                        default=OUTPUT_ROOT / "placement_comparison/translation_only/poses/rt.npz")
    parser.add_argument("--subject", type=Path, default=OUTPUT_ROOT / "poses/J.npz")
    parser.add_argument("--reference-transforms", type=Path, default=REFERENCE_TRANSFORMS)
    parser.add_argument("--subject-transforms", type=Path, default=SUBJECT_TRANSFORMS)
    parser.add_argument("--visibility", type=float, default=.5)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    payload = build_payload(args.reference, args.subject, args.visibility,
                            args.reference_transforms, args.subject_transforms)
    compressed = gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), compresslevel=6)
    with ThreadingHTTPServer((args.host, args.port), make_handler(compressed)) as server:
        print(f"Camera-space skeleton viewer: http://{args.host}:{args.port}/", flush=True)
        print(f"Loaded {len(payload['frames'])} K frames, paired by progress with J; "
              f"compressed data {len(compressed) / 1048576:.1f} MiB", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
