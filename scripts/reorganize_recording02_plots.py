"""Group recording02 visuals by format; keep numerical results where they are.

Safe to rerun: existing destinations are never overwritten. The plotting
pipeline writes directly to this layout after migration.
"""

import csv
import json
from pathlib import Path

from extract_recording02_poses import ROOT
from fit_recording02_transforms import MODES
from plot_recording02_quality import quality_filename, visual_mode_name


OUTPUT = ROOT / "outputs/recording02"
PLOTS = OUTPUT / "plots"
SAMPLES = ("J", "K", "M", "Y", "J-Dance")


def move_file(source: Path, destination: Path) -> bool:
    if not source.exists():
        return False
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.rename(destination)
    return True


def remove_empty_tree(root: Path) -> None:
    if not root.exists():
        return
    for path in sorted(root.rglob("*"), key=lambda path: len(path.parts), reverse=True):
        if path.is_file() and path.name == ".DS_Store":
            path.unlink()
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    if root.is_dir() and not any(root.iterdir()):
        root.rmdir()


def update_json(path: Path, **fields) -> None:
    if path.exists():
        data = json.loads(path.read_text())
        data.update(fields)
        path.write_text(json.dumps(data, indent=2) + "\n")


def move_feature_matches() -> int:
    old = PLOTS / "rt_feature_matches"
    new = PLOTS / "feature_matches"
    if not old.exists():
        return 0
    if new.exists():
        raise FileExistsError(f"Refusing to overwrite {new}")
    count = sum(path.suffix.lower() == ".png" for path in old.rglob("*"))
    old.rename(new)
    summary_path = OUTPUT / "rt_feature_matches_summary.json"
    if summary_path.exists():
        text = summary_path.read_text().replace(str(old), str(new))
        summary_path.write_text(text)
    csv_path = OUTPUT / "rt_feature_match_counts.csv"
    if csv_path.exists():
        with csv_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
            fields = list(rows[0]) if rows else []
        for row in rows:
            row["path"] = row["path"].replace(str(old), str(new))
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return count


def main() -> None:
    totals = {"maps": 0, "keyframes": 0, "videos": 0, "quality": 0}
    for sample in SAMPLES:
        old_sample = PLOTS / sample
        for mode in MODES:
            old_mode = old_sample / mode
            data_mode = OUTPUT / "samples" / sample / mode
            map_root = PLOTS / "maps" / sample
            video_root = PLOTS / "videos" / sample
            quality_root = PLOTS / "quality" / sample
            for source in (old_mode / "maps", data_mode / "maps"):
                for path in source.glob("*.png"):
                    totals["maps"] += move_file(
                        path, map_root / f"{visual_mode_name(mode)}_{path.name}")
                for path in (source / "keyframes").glob("*.jpg"):
                    totals["keyframes"] += move_file(
                        path, map_root / "keyframes"
                        / f"{visual_mode_name(mode)}_{path.name}")
            for source in (old_mode / "videos", data_mode / "trajectory"):
                for path in source.glob("*.mp4"):
                    totals["videos"] += move_file(
                        path, video_root / f"{visual_mode_name(mode)}_{path.name}")
            for path in (old_mode / "quality").glob("*.png"):
                totals["quality"] += move_file(
                    path, quality_root / quality_filename(mode, path.stem))
            update_json(data_mode / "maps/summary.json", plots_dir=str(map_root),
                        visual_prefix=f"{visual_mode_name(mode)}_")
            update_json(data_mode / "trajectory/summary.json", videos_dir=str(video_root),
                        visual_prefix=f"{visual_mode_name(mode)}_")
            remove_empty_tree(old_mode)
        totals["quality"] += move_file(
            old_sample / "fusion_weights.png",
            PLOTS / "quality" / sample
            / "3d_global_all_modes_fusion_weights.png")
        remove_empty_tree(old_sample)
    features = move_feature_matches()
    print(json.dumps({**totals, "feature_match_png": features,
                      "plots_root": str(PLOTS)}, indent=2))


if __name__ == "__main__":
    main()
