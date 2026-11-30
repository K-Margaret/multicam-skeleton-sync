"""Plot per-frame mean pixel error by anatomical joint group for every mode."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_unified_alignment_errors import METHODS, BODY_ONLY_METHODS, STEREO_METHODS


PROJECT = Path(__file__).resolve().parents[1]
CAMERAS = ("camera1", "camera2")
# Disjoint groups: shoulders and hips belong to torso, elbow/wrist/hand to arms.
GROUPS = {
    "COCO": {
        "Face": [0, 1, 2, 3, 4],
        "Left arm/hand": [7, 9],
        "Right arm/hand": [8, 10],
        "Torso": [5, 6, 11, 12],
        "Legs": [13, 14, 15, 16],
    },
    "MediaPipe": {
        "Face": list(range(11)),
        "Left arm/hand": [13, 15, 17, 19, 21],
        "Right arm/hand": [14, 16, 18, 20, 22],
        "Torso": [11, 12, 23, 24],
        "Legs": list(range(25, 33)),
    },
}
COLORS = {
    "Face": "#9333ea",
    "Left arm/hand": "#2563eb",
    "Right arm/hand": "#dc2626",
    "Torso": "#059669",
    "Legs": "#d97706",
}


def group_curve(errors: np.ndarray, joint_indices: list[int]) -> tuple[np.ndarray, dict]:
    selected = errors[:, joint_indices]
    finite = np.isfinite(selected)
    count = finite.sum(axis=1)
    curve = np.full(len(errors), np.nan)
    np.divide(np.nansum(selected, axis=1), count, out=curve, where=count > 0)
    observations = selected[finite]
    return curve, {
        "joint_indices": joint_indices,
        "joint_observations": int(len(observations)),
        "frames_with_joints": int((count > 0).sum()),
        "mean_px": float(np.mean(observations)) if len(observations) else None,
    }


def mode_specs(outputs: Path, stereo: Path) -> list[tuple[str, str, Path, str, bool]]:
    specs = []
    for slug, (label, relative_path, _) in zip(
        ("stereo_triangulation", "stereo_translation_ransac",
         "stereo_temporal_mean3_ransac"), STEREO_METHODS
    ):
        path = stereo / relative_path
        if path.exists():
            specs.append((slug, label, path, "COCO", False))
            if slug == "stereo_triangulation":
                specs.append(("stereo_triangulation_no_face",
                              "Stereo triangulation (no face)", path, "COCO", True))
    for prefix, methods in (("face_pnp", METHODS),
                            ("body_pnp", BODY_ONLY_METHODS)):
        for slug, (label, relative_path, _) in zip(
            ("ransac", "icp", "scaled_icp", "gaussian_offsets"), methods
        ):
            specs.append((f"{prefix}_{slug}", label,
                          outputs / relative_path, "MediaPipe", False))
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=PROJECT / "outputs")
    parser.add_argument("--stereo", type=Path,
                        default=PROJECT.parent / "final_proj/outputs/all_frames_stereo")
    parser.add_argument("--recording", type=Path,
                        default=PROJECT / "assets/recordings/camera1.mov")
    parser.add_argument("--out-dir", type=Path,
                        default=PROJECT / "outputs/joint_group_error_plots")
    args = parser.parse_args()
    capture = cv2.VideoCapture(str(args.recording))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Cannot read recording FPS: {args.recording}")

    runs = []
    family_max = {"COCO": 0.0, "MediaPipe": 0.0}
    for slug, label, path, family, exclude_face in mode_specs(args.outputs, args.stereo):
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path) as data:
            frames = (np.arange(len(data["camera1_error"])) if family == "COCO"
                      else data["frames"].astype(int))
            errors = {camera: data[f"{camera}_error" if family == "COCO"
                                   else f"{camera}_error_px"].copy()
                      for camera in CAMERAS}
        if exclude_face:
            for camera in CAMERAS:
                errors[camera][:, :5] = np.nan
        expected_joints = 17 if family == "COCO" else 33
        if any(values.shape != (len(frames), expected_joints)
               for values in errors.values()):
            raise ValueError(f"Unexpected joint error shape: {path}")
        curves = {}
        metrics = {}
        for camera in CAMERAS:
            curves[camera] = {}
            metrics[camera] = {}
            for group, indices in GROUPS[family].items():
                curve, statistics = group_curve(errors[camera], indices)
                curves[camera][group] = curve
                metrics[camera][group] = statistics
                if np.isfinite(curve).any():
                    family_max[family] = max(family_max[family],
                                             float(np.nanmax(curve)))
        runs.append((slug, label, family, path, frames, curves, metrics))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"fps": fps,
               "definition": "Per-frame arithmetic mean of Euclidean 2D pixel errors over available joints in each disjoint anatomical group",
               "groups": GROUPS, "modes": {}}
    limits = {family: max(50.0, float(50 * np.ceil(value / 50)))
              for family, value in family_max.items()}
    summary["y_limits_px_by_family"] = limits
    for slug, label, family, path, frames, curves, metrics in runs:
        fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True, sharey=True)
        for axis, camera, display in zip(axes, CAMERAS,
                                         ("camera1 (Yu)", "camera2 (Karla)")):
            has_face = False
            for group in GROUPS[family]:
                curve = curves[camera][group]
                if not np.isfinite(curve).any():
                    continue
                if group == "Face":
                    has_face = True
                mean = metrics[camera][group]["mean_px"]
                axis.plot(frames / fps, curve, color=COLORS[group],
                          linewidth=1.2, alpha=0.9,
                          label=f"{group} ({mean:.1f} px overall)")
            if not has_face:
                axis.text(0.01, 0.94, "Face: excluded in saved errors",
                          transform=axis.transAxes, va="top", fontsize=9)
            axis.set_title(display)
            axis.set_ylabel("Mean joint error (px)")
            axis.set_ylim(0, limits[family])
            axis.grid(alpha=0.25)
            axis.legend(loc="upper right", fontsize=9, framealpha=0.92)
        axes[-1].set_xlabel("Time (s)")
        descriptor = ("face in PnP" if slug.startswith("face_pnp")
                      else "body-only PnP" if slug.startswith("body_pnp")
                      else "COCO joint groups")
        fig.suptitle(f"{label} • {descriptor}",
                     fontsize=14)
        fig.text(0.5, 0.01, "Shoulders and hips: torso; elbows/wrists/hands: arms; knees/ankles/feet: legs.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.025, 1, 0.96))
        image_path = args.out_dir / f"{slug}.png"
        fig.savefig(image_path, dpi=160)
        plt.close(fig)
        summary["modes"][slug] = {
            "label": label, "family": family, "source": str(path),
            "figure": str(image_path), "frames": len(frames),
            "cameras": metrics,
        }
        print(f"Saved {image_path}")
    summary_path = args.out_dir / "joint_group_error_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
