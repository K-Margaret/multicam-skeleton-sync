"""Dataset paths and camera-video layouts shared by multicamera commands.

The recording02 layout remains a preset. For another dataset, set
MULTICAM_LAYOUT=manifest and MULTICAM_VIDEO_MANIFEST to a JSON file with
``sequences`` and optional ``calibration`` camera1/camera2/camera3 mappings.
Paths in the manifest are relative to the manifest file.
"""

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get(
    "MULTICAM_OUTPUT_ROOT", ROOT / "outputs/recording02")).expanduser()
RECORDINGS = Path(os.environ.get(
    "MULTICAM_RECORDINGS_ROOT", ROOT / "assets/recordings/recording02")).expanduser()
LAYOUT = os.environ.get("MULTICAM_LAYOUT", "recording02")
VIDEO_MANIFEST = os.environ.get("MULTICAM_VIDEO_MANIFEST")
MODEL_PATH = Path(os.environ.get(
    "MULTICAM_POSE_MODEL", ROOT / "pose_landmarker_full.task")).expanduser()
CAMERAS = ("camera1", "camera2", "camera3")


def _unique(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one video matching {pattern!r} in {directory}; found {len(matches)}")
    return matches[0]


def _manifest_videos(manifest: Path, sequence: str | None) -> dict[str, Path]:
    data = json.loads(manifest.read_text())
    if sequence is None:
        mapping = data.get("calibration")
    else:
        mapping = data.get("sequences", {}).get(sequence)
    if mapping is None:
        name = "calibration" if sequence is None else f"sequence {sequence!r}"
        raise KeyError(f"Video manifest {manifest} has no {name} mapping")
    if set(mapping) != set(CAMERAS):
        raise ValueError(f"Video mapping must have exactly {CAMERAS}")
    paths = {camera: (Path(value).expanduser() if Path(value).is_absolute()
                      else manifest.parent / value)
             for camera, value in mapping.items()}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def video_paths(sequence: str, *, layout: str | None = None,
                recordings: Path | None = None,
                manifest: Path | None = None) -> dict[str, Path]:
    """Resolve a synchronized triplet using a dataset layout mode."""
    mode = layout or LAYOUT
    base = Path(recordings or RECORDINGS)
    if mode == "manifest":
        source = manifest or VIDEO_MANIFEST
        if source is None:
            raise ValueError("Manifest layout requires MULTICAM_VIDEO_MANIFEST or manifest=")
        return _manifest_videos(Path(source).expanduser(), sequence)
    if mode == "camera_directories":
        return {camera: _unique(base / sequence, f"{camera}.*") for camera in CAMERAS}
    if mode == "recording02":
        if sequence == "rt":
            directory = base / "RT-computation"
            return {"camera1": _unique(directory, "*A001*"),
                    "camera2": _unique(directory, "*A002*"),
                    "camera3": _unique(directory, "*Chanyunocamera001*")}
        directory = base / "samples" / ("J-Dance" if sequence == "J-Dance" else "")
        return {camera: _unique(directory, f"{sequence}-A00{index}*")
                for index, camera in enumerate(CAMERAS, start=1)}
    raise ValueError(f"Unknown video layout: {mode}")


def calibration_video_paths(*, layout: str | None = None,
                            recordings: Path | None = None,
                            manifest: Path | None = None) -> dict[str, Path]:
    """Resolve calibration clips with the same layout selection."""
    mode = layout or LAYOUT
    base = Path(recordings or RECORDINGS)
    if mode == "manifest":
        source = manifest or VIDEO_MANIFEST
        if source is None:
            raise ValueError("Manifest layout requires MULTICAM_VIDEO_MANIFEST or manifest=")
        return _manifest_videos(Path(source).expanduser(), None)
    if mode == "camera_directories":
        return {camera: _unique(base / "calibration", f"{camera}.*")
                for camera in CAMERAS}
    if mode == "recording02":
        directory = base / "calibration-compute-K"
        return {"camera1": _unique(directory, "*A001*"),
                "camera2": _unique(directory, "*A002*"),
                "camera3": _unique(directory, "*Chanyunocamera001*")}
    raise ValueError(f"Unknown video layout: {mode}")
