"""Render K-to-J pixel registration and append its projection to the J comparison."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.analysis.pixel_registered_reference import CAMERAS, load_npz
from src.pipeline.multicam_config import OUTPUT_ROOT, video_paths
from src.visualization.render_cross_camera_overlay import open_encoder, render
from src.visualization.skeleton_edges import BODY_EDGES


PANEL_W, PANEL_H, HEADER = 480, 270, 30
K_COLOR, J_COLOR = (45, 165, 245), (235, 190, 45)
OLD_STACK = "3d_global_j_fitted_rt_scaled_rt_own_t_j_own_t_rt_pixel_overlay_vertical.mp4"
LABELS = (
    "R/T FITTED BY 3D SKELETON ALIGNMENT IN J VIDEO",
    "R/T FITTED BY 3D SKELETON ALIGNMENT IN K VIDEO",
    "R/T FITTED BY 3D SKELETON ALIGNMENT IN RESCALED K VIDEO",
    "R FROM K 3D FIT; T FROM J CAMERA/3D-SKELETON VECTORS",
    "R FROM K 3D FIT; T FROM K CAMERA/3D-SKELETON VECTORS",
    "R/T FROM PIXEL-REGISTERED K 3D SKELETONS",
)


def seek_forward(capture: cv2.VideoCapture, positions: dict, key: tuple,
                 frame: int) -> np.ndarray:
    while positions[key] < frame:
        if not capture.grab():
            raise RuntimeError(f"Cannot skip to {key} frame {frame}")
        positions[key] += 1
    good, image = capture.read()
    if not good:
        raise RuntimeError(f"Cannot read {key} frame {frame}")
    positions[key] = frame + 1
    return image


def geometry(shift: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Place full K and J frames on one padded canvas, then letterbox to a panel."""
    dx, dy = shift
    left, top = min(0., dx), min(0., dy)
    padded_w, padded_h = width + abs(dx), height + abs(dy)
    scale = min(PANEL_W / padded_w, PANEL_H / padded_h)
    margin_x = (PANEL_W - padded_w * scale) / 2
    margin_y = (PANEL_H - padded_h * scale) / 2
    def affine(offset_x, offset_y):
        return np.array([[scale, 0, margin_x + (offset_x - left) * scale],
                         [0, scale, margin_y + (offset_y - top) * scale]], np.float32)
    return affine(dx, dy), affine(0., 0.)


def warp(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(image, matrix, (PANEL_W, PANEL_H),
                          flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(22, 22, 22))


def transformed_joints(uv: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return uv @ matrix[:, :2].T + matrix[:, 2]


def draw_pose(canvas: np.ndarray, uv: np.ndarray, visibility: np.ndarray,
              matrix: np.ndarray, color: tuple[int, int, int]) -> None:
    points = transformed_joints(uv, matrix)
    good = np.isfinite(points).all(1) & (visibility >= .5)
    good[:11] = False
    xy = np.rint(np.nan_to_num(points)).astype(np.int32)
    for first, second in BODY_EDGES:
        if good[first] and good[second]:
            cv2.line(canvas, tuple(xy[first]), tuple(xy[second]), color,
                     2, cv2.LINE_AA)
    for joint in np.flatnonzero(good):
        cv2.circle(canvas, tuple(xy[joint]), 3, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(xy[joint]), 2, color, -1, cv2.LINE_AA)


def titled(panel: np.ndarray, label: str) -> np.ndarray:
    header = np.full((HEADER, PANEL_W, 3), 24, np.uint8)
    cv2.putText(header, label, (9, 21), cv2.FONT_HERSHEY_SIMPLEX, .48,
                (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack((header, panel))


def finish_encoder(encoder) -> None:
    encoder.stdin.close()
    stderr = encoder.stderr.read().decode(errors="replace")
    if encoder.wait() != 0:
        raise RuntimeError(f"ffmpeg encoding failed: {stderr}")


def render_corrected(root: Path, summary: dict, raw_out: Path,
                     overlay_out: Path, raw_preview: Path,
                     overlay_preview: Path) -> dict:
    k = load_npz(Path(summary["reference_pose"]))
    j = load_npz(Path(summary["subject_pose"]))
    paths = {"K": video_paths("rt"), "J": video_paths("J")}
    captures = {(sequence, camera): cv2.VideoCapture(str(paths[sequence][camera]))
                for sequence in ("K", "J") for camera in CAMERAS}
    if not all(capture.isOpened() for capture in captures.values()):
        raise FileNotFoundError("Could not open all six K/J source videos")
    positions = {key: 0 for key in captures}
    sizes = {camera: (int(captures["J", camera].get(cv2.CAP_PROP_FRAME_WIDTH)),
                      int(captures["J", camera].get(cv2.CAP_PROP_FRAME_HEIGHT)))
             for camera in CAMERAS}
    matrices = {camera: geometry(np.asarray(summary["pixel_shifts"][camera]["K_to_J_shift_px"]),
                                 *sizes[camera]) for camera in CAMERAS}
    selected = np.arange(0, len(j["frames"]), 3)
    fps = float(j["fps"]) / 3
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    raw_preview.parent.mkdir(parents=True, exist_ok=True)
    raw_encoder = open_encoder(raw_out, 3 * PANEL_W, 2 * (PANEL_H + HEADER), fps)
    overlay_encoder = open_encoder(overlay_out, 3 * PANEL_W, PANEL_H + HEADER, fps)
    try:
        for output_index, j_index in enumerate(selected):
            k_index = round(j_index * (len(k["frames"]) - 1) / (len(j["frames"]) - 1))
            raw_rows = {"K": [], "J": []}
            overlay_panels = []
            for camera in CAMERAS:
                k_matrix, j_matrix = matrices[camera]
                k_frame = int(k["frames"][k_index])
                j_frame = int(j["frames"][j_index])
                k_image = seek_forward(captures["K", camera], positions,
                                       ("K", camera), k_frame)
                j_image = seek_forward(captures["J", camera], positions,
                                       ("J", camera), j_frame)
                k_panel = warp(k_image, k_matrix)
                j_panel = warp(j_image, j_matrix)
                raw_rows["K"].append(titled(k_panel,
                                             f"K shifted + padded | C{camera[-1]} | frame {k_frame}"))
                raw_rows["J"].append(titled(j_panel,
                                             f"J reference | C{camera[-1]} | frame {j_frame}"))
                overlay = cv2.addWeighted(k_panel, .5, j_panel, .5, 0)
                draw_pose(overlay, k[f"{camera}_uv"][k_index],
                          k[f"{camera}_visibility"][k_index], k_matrix, K_COLOR)
                draw_pose(overlay, j[f"{camera}_uv"][j_index],
                          j[f"{camera}_visibility"][j_index], j_matrix, J_COLOR)
                overlay_panels.append(titled(overlay,
                    f"C{camera[-1]} | K orange | J cyan | relative-time frames"))
            raw = np.vstack((np.hstack(raw_rows["K"]), np.hstack(raw_rows["J"])))
            overlay = np.hstack(overlay_panels)
            if output_index == 0:
                if not cv2.imwrite(str(raw_preview), raw):
                    raise RuntimeError(f"Cannot write {raw_preview}")
                if not cv2.imwrite(str(overlay_preview), overlay):
                    raise RuntimeError(f"Cannot write {overlay_preview}")
            raw_encoder.stdin.write(raw.tobytes())
            overlay_encoder.stdin.write(overlay.tobytes())
            if (output_index + 1) % 50 == 0 or output_index + 1 == len(selected):
                print(f"Corrected K/J views: {output_index + 1}/{len(selected)}", flush=True)
    except Exception:
        for encoder in (raw_encoder, overlay_encoder):
            encoder.kill()
            encoder.wait()
        raise
    finally:
        for capture in captures.values():
            capture.release()
    for encoder in (raw_encoder, overlay_encoder):
        finish_encoder(encoder)
    return {"corrected_video": str(raw_out), "skeleton_overlay_video": str(overlay_out),
            "corrected_preview": str(raw_preview),
            "skeleton_overlay_preview": str(overlay_preview),
            "frame_count": len(selected), "fps": fps,
            "pairing": "K and J sampled at matching relative progress; actions are not synchronized"}


def append_sixth(old: Path, new: Path, output: Path, preview: Path) -> dict:
    first, sixth = cv2.VideoCapture(str(old)), cv2.VideoCapture(str(new))
    try:
        if not first.isOpened() or not sixth.isOpened():
            raise FileNotFoundError("Could not open five-row or new sixth-row video")
        counts = [int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in (first, sixth)]
        fps_values = [cap.get(cv2.CAP_PROP_FPS) for cap in (first, sixth)]
        if counts[0] != counts[1] or abs(fps_values[0] - fps_values[1]) > .01:
            raise ValueError(f"Comparison videos differ: {counts} frames, {fps_values} fps")
        width, height = (int(first.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(first.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if height % 5:
            raise ValueError("Five-row composite height is not divisible by five")
        row_height = height // 5
        content_height = row_height - 64
        output.parent.mkdir(parents=True, exist_ok=True)
        preview.parent.mkdir(parents=True, exist_ok=True)
        encoder = open_encoder(output, width, row_height * 6, fps_values[0])
        try:
            for index in range(counts[0]):
                okay_old, old_frame = first.read()
                okay_new, new_frame = sixth.read()
                if not okay_old or not okay_new:
                    raise RuntimeError(f"Could not decode comparison frame {index}")
                for position, label in enumerate(LABELS[:5], start=1):
                    header = old_frame[(position - 1) * row_height:
                                       (position - 1) * row_height + 64]
                    header[6:] = 24
                    cv2.putText(header, f"{position}/6  {label}", (22, 43),
                                cv2.FONT_HERSHEY_SIMPLEX, .82,
                                (245, 245, 245), 2, cv2.LINE_AA)
                sixth_header = np.full((64, width, 3), 24, np.uint8)
                cv2.rectangle(sixth_header, (0, 0), (width - 1, 5),
                              (140, 180, 85), -1)
                cv2.putText(sixth_header, f"6/6  {LABELS[5]}", (22, 43),
                            cv2.FONT_HERSHEY_SIMPLEX, .82,
                            (245, 245, 245), 2, cv2.LINE_AA)
                sixth_content = cv2.resize(new_frame, (width, content_height),
                                           interpolation=cv2.INTER_AREA)
                composite = np.vstack((old_frame, sixth_header, sixth_content))
                if index == 0 and not cv2.imwrite(str(preview), composite):
                    raise RuntimeError(f"Cannot save {preview}")
                encoder.stdin.write(composite.tobytes())
                if (index + 1) % 50 == 0 or index + 1 == counts[0]:
                    print(f"Six-row comparison: {index + 1}/{counts[0]}", flush=True)
        except Exception:
            encoder.kill()
            encoder.wait()
            raise
        finish_encoder(encoder)
        return {"output": str(output), "preview": str(preview),
                "rows_top_to_bottom": list(LABELS), "frames": counts[0],
                "fps": fps_values[0], "resolution": [width, row_height * 6]}
    finally:
        first.release()
        sixth.release()


def main(root: Path = OUTPUT_ROOT) -> dict:
    data = root / "samples/J/pixel_registered_reference"
    summary = json.loads((data / "summary.json").read_text())
    videos = root / "plots/videos/J"
    previews = root / "plots/quality/J"
    raw_out = videos / "3d_global_pixel_registered_K_vs_J_corrected_raw.mp4"
    overlay_out = videos / "3d_global_pixel_registered_K_vs_J_2d_skeleton_overlay.mp4"
    raw_preview = previews / "3d_global_pixel_registered_K_vs_J_corrected_raw_preview.png"
    overlay_preview = previews / "3d_global_pixel_registered_K_vs_J_2d_skeleton_overlay_preview.png"
    if all(path.exists() for path in (raw_out, overlay_out,
                                      raw_preview, overlay_preview)):
        visual = {"corrected_video": str(raw_out),
                  "skeleton_overlay_video": str(overlay_out),
                  "corrected_preview": str(raw_preview),
                  "skeleton_overlay_preview": str(overlay_preview),
                  "frame_count": 202,
                  "pairing": "K and J sampled at matching relative progress; actions are not synchronized"}
    else:
        visual = render_corrected(root, summary, raw_out, overlay_out,
                                  raw_preview, overlay_preview)
    sixth_source = data / "sixth_row_cross_camera_projection.mp4"
    sixth_preview = previews / "3d_global_pixel_registered_K_cross_camera_projection_preview.png"
    projection = render("J", "global_3d", root, sixth_source, sixth_preview,
                        3, None, 960, "K shifted-2D fit R/T",
                        Path(summary["J_fused"]), Path(summary["adjusted_transforms"]),
                        Path(summary["subject_pose"]))
    stack_out = videos / "3d_global_six_method_pixel_overlay_vertical.mp4"
    stack_preview = previews / "3d_global_six_method_pixel_overlay_vertical_preview.png"
    stacked = append_sixth(videos / OLD_STACK, sixth_source, stack_out, stack_preview)
    manifest = {"registration": summary, "corrected_views": visual,
                "sixth_projection": projection, "six_row_comparison": stacked}
    manifest_path = data / "visualization_summary.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"visualization_summary": str(manifest_path),
                      **visual, "six_row_comparison": str(stack_out)}, indent=2), flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    main(parser.parse_args().root)
