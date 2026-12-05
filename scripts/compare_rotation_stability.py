"""Compare each binned camera rotation with its same-method global rotation.

This diagnostic uses only fitted R matrices. It does not interpret noisy 2D
landmark or SIFT epipolar residuals as ground-truth camera-pose errors.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = (
    ("sift", "2D SIFT image features", "#dc2626"),
    ("continuous", "3D skeleton: continuous VIDEO", "#374151"),
    ("reset", "3D skeleton: tracker reset each bin", "#059669"),
    ("image", "3D skeleton: independent IMAGE", "#7c3aed"),
)


def rotation_cosine(bin_rotation: np.ndarray, global_rotation: np.ndarray) -> float:
    """Cosine of the geodesic angle between two SO(3) rotations."""
    bin_rotation = np.asarray(bin_rotation, dtype=float)
    global_rotation = np.asarray(global_rotation, dtype=float)
    if bin_rotation.shape != (3, 3) or global_rotation.shape != (3, 3):
        raise ValueError("Both rotations must be 3 x 3")
    return float(np.clip((np.trace(bin_rotation @ global_rotation.T) - 1.) / 2.,
                         -1., 1.))


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def make_rows(analysis: Path, seconds: int) -> list[dict]:
    with np.load(analysis / f"{seconds}s_bin_transforms.npz") as data:
        rotations = {key: data[key].copy() for key in data.files if key.endswith("_R_12")}
        starts = data["bin_start_frames"].copy()
        stops = data["bin_stop_frames_exclusive"].copy()
    measurements = read_csv(analysis / f"{seconds}s_bins.csv")
    sift_measurements = read_csv(analysis / f"{seconds}s_sift_bins.csv")
    continuous = {int(row["bin_index"]): row for row in measurements
                  if row["mode"] == "continuous"}
    by_mode = {(row["mode"], int(row["bin_index"])): row
               for row in measurements}
    if len(continuous) != len(starts) or len(sift_measurements) != len(starts):
        raise ValueError(f"Incomplete {seconds}s bin metrics")
    rows = []
    for index, (start, stop) in enumerate(zip(starts, stops)):
        if int(sift_measurements[index]["bin_index"]) != index:
            raise ValueError(f"SIFT rows are out of bin order in {seconds}s data")
        reference = continuous[index]
        row = {"bin_seconds": seconds, "bin_index": index,
               "start_frame": int(start), "stop_frame_exclusive": int(stop),
               "start_s": float(reference["start_s"]),
               "stop_s": float(reference["stop_s"]),
               "motion_class": reference["motion_class"],
               "observed_2d_body_motion_torso_lengths_per_s": float(
                   reference["body_motion_torso_lengths_per_s"]),
               "mediapipe_pnp_hip_depth_motion_m_per_s": float(
                   reference["hip_depth_motion_m_per_s"]),
               "sift_training_matches": int(sift_measurements[index]["train_matches"]),
               "sift_heldout_matches": int(sift_measurements[index]["heldout_matches"])}
        for method, _, _ in METHODS:
            if method == "sift":
                bin_r = rotations["bin_2d_sift_R_12"][index]
                global_r = rotations["global_2d_sift_R_12"]
            else:
                bin_r = rotations[f"{method}_bin_3d_mediapipe_R_12"][index]
                global_r = rotations[f"{method}_global_3d_mediapipe_R_12"]
                row[f"{method}_3d_ransac_inlier_ratio"] = float(
                    by_mode[method, index]["ransac_inlier_ratio"])
            cosine = rotation_cosine(bin_r, global_r)
            row[f"{method}_bin_vs_global_rotation_cosine"] = cosine
            row[f"{method}_bin_vs_global_rotation_deg"] = float(
                np.degrees(np.arccos(cosine)))
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    output = {"bins": len(rows), "methods": {}}
    for method, _, _ in METHODS:
        key = f"{method}_bin_vs_global_rotation_cosine"
        angles = f"{method}_bin_vs_global_rotation_deg"
        values = np.array([row[key] for row in rows])
        output["methods"][method] = {
            "median_cosine": float(np.median(values)),
            "minimum_cosine": float(np.min(values)),
            "median_angle_deg": float(np.median([row[angles] for row in rows])),
            "maximum_angle_deg": float(np.max([row[angles] for row in rows])),
            "lowest_cosine_bin": int(rows[int(np.argmin(values))]["bin_index"]),
        }
    output["interpretation"] = (
        "A fixed camera pair has one true R. Bin-versus-global cosine measures "
        "fitted-rotation stability, not ground-truth accuracy. The global fit "
        "includes training frames from each bin. 2D body motion comes from "
        "MediaPipe image joints; hip-depth motion comes from MediaPipe 3D plus "
        "PnP, so neither is an independent physical depth measurement.")
    return output


def save_plot(rows: list[dict], out: Path, seconds: int) -> None:
    centers = np.array([(row["start_s"] + row["stop_s"]) / 2 for row in rows])
    colors = {"still": "#2563eb", "middle": "#9ca3af", "moving": "#ea580c"}
    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True)
    for method, label, color in METHODS:
        axes[0].plot(centers,
                     [row[f"{method}_bin_vs_global_rotation_cosine"] for row in rows],
                     marker="o", color=color, label=label)
    axes[0].set_ylim(.80, 1.005)
    axes[0].set_ylabel("Rotation cosine\n(1 = same R)")
    axes[0].set_title("A. Is each bin's R consistent with its own method's global R?",
                      loc="left")
    axes[0].legend(ncol=2, fontsize=8)
    axes[1].bar(centers,
                [row["observed_2d_body_motion_torso_lengths_per_s"] for row in rows],
                width=seconds * .78,
                color=[colors[row["motion_class"]] for row in rows])
    axes[1].set_ylabel("2D body movement\n(torso lengths/s)")
    axes[1].set_title("B. Movement visible in the image (blue = least, orange = most)",
                      loc="left")
    axes[2].plot(centers,
                 [row["mediapipe_pnp_hip_depth_motion_m_per_s"] for row in rows],
                 marker="o", color="#a16207")
    axes[2].set_ylabel("Inferred hip-depth\nchange (m/s)")
    axes[2].set_title("C. Depth change inferred by MediaPipe + PnP (may itself be noisy)",
                      loc="left")
    for method, _, color in METHODS[1:]:
        axes[3].plot(centers, [row[f"{method}_3d_ransac_inlier_ratio"] for row in rows],
                     marker="o", color=color, label=method)
    axes[3].set_ylim(0, 1.05)
    axes[3].set_ylabel("3D fit inlier\nfraction")
    axes[3].set_title("D. Fraction of 3D joint pairs that agree with the bin's rigid fit",
                      loc="left")
    axes[3].legend(ncol=3, fontsize=8)
    axes[3].set_xlabel(f"Video time (seconds); one point per nonoverlapping {seconds}s bin")
    for axis in axes:
        axis.grid(alpha=.3)
    fig.suptitle(f"Camera-rotation stability across {seconds}-second bins", fontsize=15)
    fig.text(.05, .015,
             "Rotation cosine = (trace(R_bin R_global^T) - 1)/2 = cos(relative rotation angle). "
             "The SIFT and 3D curves compare each bin with a global fit from the same method.\n"
             "A lower cosine shows fitted rotations disagree; it does not identify which fit is correct. "
             "Panels B and C are motion proxies, not ground-truth depth labels.",
             fontsize=9, va="bottom")
    fig.tight_layout(rect=(0, .07, 1, .97), h_pad=1.5)
    fig.savefig(out / f"{seconds}s_rotation_stability.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path,
                        default=ROOT / "outputs/binned_pose/analysis")
    args = parser.parse_args()
    report = {}
    for seconds in (2, 5):
        rows = make_rows(args.analysis, seconds)
        with (args.analysis / f"{seconds}s_rotation_stability.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        save_plot(rows, args.analysis, seconds)
        report[f"{seconds}s"] = summarize(rows)
    (args.analysis / "rotation_stability_summary.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
