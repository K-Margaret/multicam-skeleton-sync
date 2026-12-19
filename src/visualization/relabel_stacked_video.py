"""Replace row annotations in a stacked MP4 without its intermediate source videos."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.visualization.render_cross_camera_overlay import open_encoder


ACCENTS = ((180, 125, 70), (75, 160, 230), (100, 175, 95),
           (190, 105, 150), (100, 180, 200))


def put_fitted_text(image: np.ndarray, value: str, origin: tuple[int, int],
                    initial_scale: float, thickness: int) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    available = image.shape[1] - origin[0] - 22
    width = cv2.getTextSize(value, font, initial_scale, thickness)[0][0]
    scale = initial_scale * min(1., available / max(width, 1))
    cv2.putText(image, value, origin, font, scale,
                (245, 245, 245) if thickness > 1 else (215, 225, 230),
                thickness, cv2.LINE_AA)


def replace_annotations(video: Path, preview: Path, summary_path: Path,
                        labels: tuple[str, ...], details: tuple[str, ...],
                        old_header_height: int = 64,
                        new_header_height: int = 96) -> dict:
    if not labels or len(labels) != len(details):
        raise ValueError("Every video row needs a title and detail line")
    if new_header_height < 80 or new_header_height % 2:
        raise ValueError("New header height must be even and at least 80 pixels")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(video)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rows = len(labels)
    if not count or height % rows or width % 2:
        capture.release()
        raise ValueError("Video dimensions or frame count do not match the row layout")
    old_row_height = height // rows
    content_height = old_row_height - old_header_height
    if content_height < 100:
        capture.release()
        raise ValueError("Old row header leaves too little video content")
    new_height = rows * (new_header_height + content_height)
    if new_height % 2:
        capture.release()
        raise ValueError("Output height must be even for H.264")
    temporary = video.with_name(video.stem + "_relabeling.mp4")
    preview.parent.mkdir(parents=True, exist_ok=True)
    encoder = open_encoder(temporary, width, new_height, fps)
    try:
        for index in range(count):
            okay, frame = capture.read()
            if not okay:
                raise RuntimeError(f"Cannot decode source frame {index}")
            pieces = []
            for position, (label, detail) in enumerate(zip(labels, details)):
                header = np.full((new_header_height, width, 3), 24, np.uint8)
                cv2.rectangle(header, (0, 0), (width - 1, 5),
                              ACCENTS[position % len(ACCENTS)], -1)
                put_fitted_text(header, f"{position + 1}/{rows}  {label}",
                                (22, 38), .77, 2)
                put_fitted_text(header, detail, (24, 76), .56, 1)
                start = position * old_row_height + old_header_height
                stop = (position + 1) * old_row_height
                pieces.extend((header, frame[start:stop]))
            picture = np.vstack(pieces)
            if index == 0 and not cv2.imwrite(str(preview), picture):
                raise RuntimeError(f"Cannot save preview: {preview}")
            encoder.stdin.write(picture.tobytes())
            if (index + 1) % 50 == 0 or index + 1 == count:
                print(f"Relabeled {index + 1}/{count} video frames", flush=True)
        encoder.stdin.close()
        error = encoder.stderr.read().decode(errors="replace")
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {error}")
    except Exception:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        if temporary.exists():
            temporary.unlink()
        raise
    finally:
        capture.release()
    check = cv2.VideoCapture(str(temporary))
    valid = (check.isOpened()
             and int(check.get(cv2.CAP_PROP_FRAME_COUNT)) == count
             and int(check.get(cv2.CAP_PROP_FRAME_HEIGHT)) == new_height)
    check.release()
    if not valid:
        temporary.unlink()
        raise RuntimeError("Relabeled MP4 failed frame-count or size verification")
    temporary.replace(video)
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update({"output": str(video), "preview": str(preview),
                    "labels_top_to_bottom": list(labels),
                    "details_top_to_bottom": list(details),
                    "frames": count, "fps": fps,
                    "resolution": [width, new_height],
                    "source_videos_removed_after_stacking": True})
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--details", nargs="+", required=True)
    parser.add_argument("--old-header-height", type=int, default=64)
    parser.add_argument("--new-header-height", type=int, default=96)
    args = parser.parse_args()
    result = replace_annotations(args.video, args.preview, args.summary,
                                 tuple(args.labels), tuple(args.details),
                                 args.old_header_height, args.new_header_height)
    print(json.dumps({key: result[key] for key in (
        "output", "preview", "labels_top_to_bottom", "details_top_to_bottom",
        "frames", "resolution")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
