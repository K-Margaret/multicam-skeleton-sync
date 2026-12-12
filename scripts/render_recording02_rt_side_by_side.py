"""Stack RT-recording and J-fitted R/T demos into synchronized comparisons."""

import json
from pathlib import Path

import cv2
import numpy as np

from extract_recording02_poses import ROOT
from render_recording02_cross_camera_overlay import open_encoder
from render_recording02_transferred_skeletons_3d import (SOURCES, VIEWS,
                                                         render as render_xyz)


LEFT_LABEL = "SEPARATE RT RECORDING | global R/T"
RIGHT_LABEL = "J VIDEO | J-fitted global R/T"
HEADER_HEIGHT = 64


def stack_pair(left_path: Path, right_path: Path, out: Path, preview: Path,
               scale: float, left_label: str = LEFT_LABEL,
               right_label: str = RIGHT_LABEL) -> dict:
    captures = (cv2.VideoCapture(str(left_path)),
                cv2.VideoCapture(str(right_path)))
    if not all(capture.isOpened() for capture in captures):
        raise FileNotFoundError(f"Cannot read comparison videos: {left_path}, {right_path}")
    try:
        counts = [int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for capture in captures]
        fps_values = [capture.get(cv2.CAP_PROP_FPS) for capture in captures]
        sizes = [(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                  int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) for capture in captures]
        if counts[0] != counts[1] or abs(fps_values[0] - fps_values[1]) > .001:
            raise ValueError(f"Videos are not frame-synchronized: {counts}, {fps_values}")
        if sizes[0] != sizes[1]:
            raise ValueError(f"Comparison videos have different dimensions: {sizes}")
        width = 2 * round(sizes[0][0] * scale / 2)
        height = 2 * round(sizes[0][1] * scale / 2)
        if width < 320 or height < 180:
            raise ValueError("Output video panels would be too small")
        out.parent.mkdir(parents=True, exist_ok=True)
        preview.parent.mkdir(parents=True, exist_ok=True)
        encoder = open_encoder(out, width * 2, height + HEADER_HEIGHT,
                               fps_values[0])
        try:
            for index in range(counts[0]):
                frames = []
                for capture in captures:
                    okay, frame = capture.read()
                    if not okay:
                        raise RuntimeError(f"Could not decode comparison frame {index}")
                    frames.append(cv2.resize(frame, (width, height),
                                             interpolation=cv2.INTER_AREA))
                header = np.full((HEADER_HEIGHT, width * 2, 3), 24, np.uint8)
                for position, label, accent in ((0, left_label, (175, 140, 100)),
                                                (width, right_label, (75, 160, 230))):
                    cv2.rectangle(header, (position, 0),
                                  (position + width - 1, 5), accent, -1)
                    cv2.putText(header, label, (position + 22, 43),
                                cv2.FONT_HERSHEY_SIMPLEX, .88,
                                (245, 245, 245), 2, cv2.LINE_AA)
                composed = np.vstack((header, np.hstack(frames)))
                if index == 0 and not cv2.imwrite(str(preview), composed):
                    raise RuntimeError(f"Could not save preview {preview}")
                encoder.stdin.write(composed.tobytes())
                if (index + 1) % 50 == 0 or index + 1 == counts[0]:
                    print(f"{out.name}: stacked {index + 1}/{counts[0]} frames",
                          flush=True)
        except Exception:
            encoder.kill()
            encoder.wait()
            raise
        encoder.stdin.close()
        error = encoder.stderr.read().decode(errors="replace")
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {out}: {error}")
        return {"left": str(left_path), "right": str(right_path),
                "output": str(out), "preview": str(preview),
                "frames": counts[0], "fps": fps_values[0],
                "resolution": [width * 2, height + HEADER_HEIGHT],
                "panel_order": [left_label, right_label]}
    finally:
        for capture in captures:
            capture.release()


def main() -> None:
    root = ROOT / "outputs/recording02"
    videos = root / "plots/videos/J"
    quality = root / "plots/quality/J"
    xyz_inputs = {}
    for label, fused in (
            ("rt_recording", root / "samples/J/global_3d/fused.npz"),
            ("j_fitted", root / "samples/J/j_fitted_global_3d/fused.npz")):
        stem = f"3d_global_{label}_cameras_only_oblique_xyz"
        xyz_inputs[label] = videos / f"{stem}.mp4"
        print(f"Rendering {label} 3D cameras only, oblique view", flush=True)
        render_xyz(fused, xyz_inputs[label],
                   quality / f"{stem}_preview.png",
                   quality / f"{stem}_montage.png",
                   3, None, SOURCES[:3], VIEWS[:1])
    comparisons = {
        "cross_camera_pixel_overlay": (
            videos / "3d_global_cross_camera_3d_to_2d_overlay.mp4",
            videos / "3d_global_j_fitted_cross_camera_3d_to_2d_overlay.mp4",
            .75),
        "transferred_skeletons_xyz": (
            xyz_inputs["rt_recording"],
            xyz_inputs["j_fitted"],
            1.)}
    summary = {"sequence": "J", "comparisons": {}}
    for kind, (left, right, scale) in comparisons.items():
        stem = f"3d_global_rt_recording_vs_j_fitted_{kind}_side_by_side"
        out = videos / f"{stem}.mp4"
        preview = quality / f"{stem}_preview.png"
        summary["comparisons"][kind] = stack_pair(left, right, out, preview, scale)
    output = root / "samples/J/j_fitted_global_3d/side_by_side_comparison_summary.json"
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
