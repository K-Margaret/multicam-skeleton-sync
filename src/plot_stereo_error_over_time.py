"""Plot first-to-last-frame stereo reprojection error against video time."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def frame_rms(errors: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return per-frame joint RMS, leaving missing frames as NaN."""
    count = valid.sum(axis=1)
    squared = np.where(valid, errors ** 2, 0.0)
    values = np.full(len(errors), np.nan)
    nonempty = count > 0
    values[nonempty] = np.sqrt(squared[nonempty].sum(axis=1) / count[nonempty])
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "outputs/all_frames_stereo")
    args = parser.parse_args()
    summary = json.loads((args.results / "error_comparison.json").read_text())
    with np.load(args.results / "all_frames_joints.npz") as data:
        valid = data["valid"]
        errors = {"camera1": data["camera1_error"], "camera2": data["camera2_error"]}
    times = np.arange(len(valid)) / float(summary["fps"])
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    for axis, camera in zip(axes, ("camera1", "camera2")):
        for mode, color, label in (
            ("all_joints", "#1768ac", "All 17 joints"),
            ("no_face", "#df6b16", "Without 5 face joints"),
        ):
            selected = valid.copy()
            if mode == "no_face":
                selected[:, :5] = False
            values = frame_rms(errors[camera], selected)
            median = float(np.nanmedian(values))
            axis.plot(times, values, color=color, linewidth=1.2, alpha=0.85,
                      label=f"{label} (median {median:.1f} px)")
        axis.set_title(f"{camera} camera")
        axis.set_ylabel("Reprojection RMS (source pixels)")
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right")
        axis.set_xlim(times[0], times[-1])
        axis.set_ylim(bottom=0)
    axes[-1].set_xlabel("Time from video start (seconds)")
    fig.suptitle("Stereo skeleton reprojection error across all frames", fontsize=15)
    destination = args.results / "error_over_time.png"
    fig.savefig(destination, dpi=170)
    plt.close(fig)
    print(destination)

    # Split the same all-joints reconstruction by landmark group.
    group_figure, group_axes = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True, constrained_layout=True,
    )
    for axis, camera in zip(group_axes, ("camera1", "camera2")):
        for group, color, label in (
            ("face", "#8e44ad", "Face: nose, eyes, ears (5)"),
            ("body", "#008b75", "Body: shoulders to ankles (12)"),
        ):
            selected = valid.copy()
            if group == "face":
                selected[:, 5:] = False
            else:
                selected[:, :5] = False
            values = frame_rms(errors[camera], selected)
            median = float(np.nanmedian(values))
            axis.plot(times, values, color=color, linewidth=1.2, alpha=0.9,
                      label=f"{label} (median {median:.1f} px)")
        axis.set_title(f"{camera} camera")
        axis.set_ylabel("Reprojection RMS (source pixels)")
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right")
        axis.set_xlim(times[0], times[-1])
        axis.set_ylim(bottom=0)
    group_axes[-1].set_xlabel("Time from video start (seconds)")
    group_figure.suptitle(
        "Face versus body error from the all-joints stereo reconstruction",
        fontsize=15,
    )
    group_destination = args.results / "error_face_vs_body_over_time.png"
    group_figure.savefig(group_destination, dpi=170)
    plt.close(group_figure)
    print(group_destination)


if __name__ == "__main__":
    main()
