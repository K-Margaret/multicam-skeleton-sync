"""Keep selected combined MP4s and remove redundant standalone outputs."""

import argparse
import json
from pathlib import Path


def curate(videos: Path, keep_names: set[str], *, expected_count: int,
           expected_remove: int, manifest: Path) -> dict:
    if not videos.is_dir():
        raise FileNotFoundError(videos)
    files = sorted(videos.glob("*.mp4"))
    if len(files) != expected_count:
        raise ValueError(f"Expected {expected_count} MP4s, found {len(files)}")
    actual = {path.name for path in files}
    missing = keep_names - actual
    if missing:
        raise FileNotFoundError(f"Required combined videos are missing: {sorted(missing)}")
    if any(path.is_symlink() or path.stat().st_size == 0 for path in files):
        raise ValueError("Video directory has a symlink or empty MP4")
    retained = [path for path in files
                if path.name.endswith("_four_skeletons.mp4") or path.name in keep_names]
    removed = [path for path in files if path not in retained]
    if len(removed) != expected_remove:
        raise ValueError(f"Expected to remove {expected_remove} MP4s, found {len(removed)}")
    summary = {"video_directory": str(videos.resolve()),
               "policy": "keep each four-skeleton trajectory and named combined comparisons",
               "before": len(files), "retained_count": len(retained),
               "removed_count": len(removed),
               "removed_bytes": sum(path.stat().st_size for path in removed),
               "retained": [path.name for path in retained],
               "removed": [path.name for path in removed]}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({**summary, "status": "planned"}, indent=2) + "\n")
    for path in removed:
        path.unlink()
    manifest.write_text(json.dumps({**summary, "status": "completed"}, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path)
    parser.add_argument("--keep", nargs="+", required=True,
                        help="Combined MP4 basenames to retain alongside four-skeleton trajectories")
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--expected-remove", type=int, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(curate(args.videos, set(args.keep),
                            expected_count=args.expected_count,
                            expected_remove=args.expected_remove,
                            manifest=args.manifest), indent=2), flush=True)


if __name__ == "__main__":
    main()
