"""Stack synchronized R/T comparison videos vertically with row labels."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.visualization.render_cross_camera_overlay import open_encoder


LABEL_HEIGHT = 64
DEFAULT_LABELS = ("REFERENCE-VIDEO R/T | ORIGINAL SCALE",
                  "J-VIDEO R/T | FITTED ON J",
                  "REFERENCE-VIDEO R/T | SCALED TO J CAMERAS")


def stack_vertical(inputs: tuple[Path, ...], output: Path, preview: Path,
                   labels: tuple[str, ...] = DEFAULT_LABELS,
                   width: int | None = None) -> dict:
    if not inputs or len(inputs) != len(labels):
        raise ValueError("Provide one label for each input video")
    captures = [cv2.VideoCapture(str(path)) for path in inputs]
    try:
        if not all(capture.isOpened() for capture in captures):
            raise FileNotFoundError(f"Could not open all comparison videos: {inputs}")
        counts = [int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for capture in captures]
        fps_values = [capture.get(cv2.CAP_PROP_FPS) for capture in captures]
        sizes = [(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                  int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) for capture in captures]
        if len(set(counts)) != 1 or max(fps_values) - min(fps_values) > .001:
            raise ValueError(f"Videos are not synchronized: {counts} frames, {fps_values} fps")
        if len(set(sizes)) != 1:
            raise ValueError(f"Videos have different sizes: {sizes}")
        if counts[0] < 1:
            raise ValueError("Input videos have no frames")
        source_width, source_height = sizes[0]
        target_width = width or source_width
        if target_width < 320 or target_width % 2:
            raise ValueError("Output width must be even and at least 320 pixels")
        target_height = 2 * round(source_height * target_width / source_width / 2)
        row_height = LABEL_HEIGHT + target_height
        output.parent.mkdir(parents=True, exist_ok=True)
        preview.parent.mkdir(parents=True, exist_ok=True)
        encoder = open_encoder(output, target_width, len(inputs) * row_height,
                               fps_values[0])
        try:
            for index in range(counts[0]):
                rows = []
                for position, (capture, label) in enumerate(zip(captures, labels), start=1):
                    okay, frame = capture.read()
                    if not okay:
                        raise RuntimeError(f"Cannot decode row {position}, frame {index}")
                    if (target_width, target_height) != (source_width, source_height):
                        frame = cv2.resize(frame, (target_width, target_height),
                                           interpolation=cv2.INTER_AREA)
                    header = np.full((LABEL_HEIGHT, target_width, 3), 24, np.uint8)
                    accents = ((180, 125, 70), (75, 160, 230), (100, 175, 95),
                               (190, 105, 150), (100, 180, 200))
                    cv2.rectangle(header, (0, 0), (target_width - 1, 5),
                                  accents[(position - 1) % len(accents)], -1)
                    cv2.putText(header, f"{position}/{len(inputs)}  {label}", (22, 43),
                                cv2.FONT_HERSHEY_SIMPLEX, .82,
                                (245, 245, 245), 2, cv2.LINE_AA)
                    rows.append(np.vstack((header, frame)))
                picture = np.vstack(rows)
                if index == 0 and not cv2.imwrite(str(preview), picture):
                    raise RuntimeError(f"Cannot save preview: {preview}")
                encoder.stdin.write(picture.tobytes())
                if (index + 1) % 50 == 0 or index + 1 == counts[0]:
                    print(f"{output.name}: stacked {index + 1}/{counts[0]} frames", flush=True)
        except Exception:
            encoder.kill()
            encoder.wait()
            raise
        encoder.stdin.close()
        error = encoder.stderr.read().decode(errors="replace")
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {output}: {error}")
        return {"inputs_top_to_bottom": [str(path) for path in inputs],
                "labels_top_to_bottom": list(labels), "output": str(output),
                "preview": str(preview), "frames": counts[0],
                "fps": fps_values[0],
                "resolution": [target_width, len(inputs) * row_height]}
    finally:
        for capture in captures:
            capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("subject_fitted", type=Path)
    parser.add_argument("scale_matched", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--width", type=int)
    parser.add_argument("--more", nargs="*", type=Path, default=[],
                        help="Additional synchronized rows after the first three")
    parser.add_argument("--labels", nargs="+",
                        help="One label for every input, in top-to-bottom order")
    args = parser.parse_args()
    inputs = (args.reference, args.subject_fitted, args.scale_matched, *args.more)
    labels = tuple(args.labels) if args.labels else DEFAULT_LABELS
    summary = stack_vertical(inputs,
                             args.output, args.preview or args.output.with_suffix(".png"),
                             labels, args.width)
    summary_path = args.summary or args.output.with_suffix(".json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
