"""Compare per-camera 3D body-bone scale over synchronized frames."""

import argparse
import csv
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from extract_recording02_poses import ROOT, SEQUENCES
from fit_recording02_transforms import MODES
from plot_recording02_quality import visual_mode_name


# Major body segments are more stable than fingers and small foot segments.
BONES = ((11, 12, "shoulders"), (11, 13, "left upper arm"),
         (12, 14, "right upper arm"), (13, 15, "left forearm"),
         (14, 16, "right forearm"), (11, 23, "left torso"),
         (12, 24, "right torso"), (23, 24, "hips"),
         (23, 25, "left thigh"), (24, 26, "right thigh"),
         (25, 27, "left shin"), (26, 28, "right shin"))
CAMERAS = ("camera1", "camera2", "camera3")
PAIRS = (("camera1", "camera2"), ("camera1", "camera3"),
         ("camera2", "camera3"))
COLORS = {"camera1": "#0086a8", "camera2": "#de8b14",
          "camera3": "#b241a5", "camera2/camera1": "#de8b14",
          "camera3/camera1": "#b241a5", "camera3/camera2": "#257b62"}


def rolling_median(values: np.ndarray, width: int = 15) -> np.ndarray:
    half = width // 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.array([np.nanmedian(values[max(0, i - half):i + half + 1])
                         for i in range(len(values))])


def measure(fused: dict) -> dict:
    result = {"frames": fused["frames"], "time_s": fused["time_s"]}
    lengths, valid = {}, {}
    for camera in CAMERAS:
        xyz = fused[f"{camera}_aligned_xyz"]
        weight = fused[f"{camera}_weight"]
        lengths[camera] = np.stack([
            np.linalg.norm(xyz[:, first] - xyz[:, second], axis=1)
            for first, second, _ in BONES], axis=1)
        valid[camera] = np.stack([
            ((weight[:, first] > 0) & (weight[:, second] > 0)
             & np.isfinite(lengths[camera][:, index])
             & (lengths[camera][:, index] > .05))
            for index, (first, second, _) in enumerate(BONES)], axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result[f"{camera}_median_bone_m"] = np.nanmedian(
                np.where(valid[camera], lengths[camera], np.nan), axis=1)
        result[f"{camera}_valid_bones"] = valid[camera].sum(axis=1)
    for first, second in PAIRS:
        pair = f"{second}/{first}"
        common = valid[first] & valid[second]
        ratios = np.divide(lengths[second], lengths[first],
                           out=np.full_like(lengths[first], np.nan),
                           where=common)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result[f"{pair}_ratio"] = np.nanmedian(ratios, axis=1)
            result[f"{pair}_q25"] = np.nanquantile(ratios, .25, axis=1)
            result[f"{pair}_q75"] = np.nanquantile(ratios, .75, axis=1)
        result[f"{pair}_valid_bones"] = common.sum(axis=1)
    return result


def save_plot(sequence: str, mode: str, data: dict, out: Path) -> None:
    frames = data["frames"]
    fig, axes = plt.subplots(4, 1, figsize=(15, 11.5), sharex=True,
                             constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.15, 1, 1, 1]})
    for camera in CAMERAS:
        values = data[f"{camera}_median_bone_m"]
        color = COLORS[camera]
        label = f"{camera.replace('camera', 'Camera ')} · median {np.nanmedian(values):.3f} m"
        axes[0].plot(frames, values, color=color, alpha=.28, lw=.7)
        axes[0].plot(frames, rolling_median(values), color=color, lw=1.8,
                     label=label)
    axes[0].set_ylabel("Median major-bone length (m)")
    axes[0].set_title("Each camera's 3D skeleton size", loc="left")
    axes[0].legend(ncol=3, fontsize=9, loc="upper right")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}"))
    for axis, (first, second) in zip(axes[1:], PAIRS):
        pair = f"{second}/{first}"
        values = 100 * (data[f"{pair}_ratio"] - 1)
        lower = 100 * (data[f"{pair}_q25"] - 1)
        upper = 100 * (data[f"{pair}_q75"] - 1)
        color = COLORS[pair]
        axis.fill_between(frames, lower, upper, color=color, alpha=.11,
                          label="Across-bone middle 50%")
        axis.plot(frames, values, color=color, alpha=.32, lw=.75,
                  label="Framewise median")
        axis.plot(frames, rolling_median(values), color=color, lw=1.8,
                  label="15-frame rolling median")
        axis.axhline(0, color="#333333", lw=.9, ls="--", alpha=.7)
        axis.set_ylabel("Scale difference (%)")
        axis.set_title(f"Camera {second[-1]} / camera {first[-1]} · "
                       f"median ratio {np.nanmedian(data[f'{pair}_ratio']):.3f}",
                       loc="left", fontsize=10)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}"))
    for axis in axes:
        axis.grid(alpha=.22)
        axis.set_axisbelow(True)
    axes[-1].set_xlabel("Source video frame")
    axes[-1].legend(ncol=3, fontsize=8, loc="upper right")
    fig.suptitle(f"{sequence} · {mode} · 3D skeleton scale over time · camera 1 space",
                 fontsize=14)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def save_csv(data: dict, out: Path) -> None:
    columns = ["frame", "time_s"]
    columns += [f"{camera}_{suffix}" for camera in CAMERAS
                for suffix in ("median_bone_m", "valid_bones")]
    columns += [f"{second}_over_{first}_{suffix}"
                for first, second in PAIRS
                for suffix in ("ratio", "percent_difference", "q25_ratio",
                               "q75_ratio", "valid_bones")]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for index, frame in enumerate(data["frames"]):
            row = [int(frame), float(data["time_s"][index])]
            for camera in CAMERAS:
                row.extend((float(data[f"{camera}_median_bone_m"][index]),
                            int(data[f"{camera}_valid_bones"][index])))
            for first, second in PAIRS:
                pair = f"{second}/{first}"
                ratio = float(data[f"{pair}_ratio"][index])
                row.extend((ratio, 100 * (ratio - 1),
                            float(data[f"{pair}_q25"][index]),
                            float(data[f"{pair}_q75"][index]),
                            int(data[f"{pair}_valid_bones"][index])))
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", nargs="?", choices=SEQUENCES[1:], default="J")
    parser.add_argument("--mode", choices=MODES, default="global_3d")
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/recording02")
    args = parser.parse_args()
    data_path = args.root / "samples" / args.sequence / args.mode
    with np.load(data_path / "fused.npz") as loaded:
        fused = {key: loaded[key] for key in loaded.files}
    data = measure(fused)
    stem = f"{visual_mode_name(args.mode)}_camera_skeleton_scale_over_frames"
    plot = args.root / "plots/quality" / args.sequence / f"{stem}.png"
    csv_path = data_path / "camera_skeleton_scale_over_frames.csv"
    summary_path = data_path / "camera_skeleton_scale_over_frames.json"
    save_plot(args.sequence, args.mode, data, plot)
    save_csv(data, csv_path)
    summary = {"sequence": args.sequence, "mode": args.mode,
               "input": str(data_path / "fused.npz"), "plot": str(plot),
               "csv": str(csv_path), "frames": len(data["frames"]),
               "coordinate_space": "camera1 XYZ, metres",
               "bone_names": [name for _, _, name in BONES],
               "measurement": "3D Euclidean bone lengths; pairwise scale is median length ratio across bones visible in both cameras",
               "rigid_transform_note": "R/T transfer preserves individual bone lengths",
               "pairs": {}}
    for first, second in PAIRS:
        pair = f"{second}/{first}"
        values = data[f"{pair}_ratio"]
        summary["pairs"][pair] = {
            "median_ratio": float(np.nanmedian(values)),
            "median_percent_difference": float(100 * (np.nanmedian(values) - 1)),
            "p05_p95_ratio": np.nanquantile(values, [.05, .95]).tolist(),
            "minimum_common_bones": int(data[f"{pair}_valid_bones"].min())}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
