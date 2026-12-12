"""Draw SIFT point correspondences for every reference camera pair.

Each pair uses mutual k=2 ratio matches on synchronized frames. Green lines
are pooled essential-matrix RANSAC inliers; red lines are rejected matches.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.registration.estimate_stereo_pose_2d import fit_essential_pose, knn_ratio_matches
from src.pipeline.multicam_config import OUTPUT_ROOT, video_paths

PAIRS = (("camera1", "camera2"), ("camera1", "camera3"),
         ("camera2", "camera3"))


def collect(videos: dict[str, Path], frames: np.ndarray, width: int,
            max_features: int, ratio: float, limit: int):
    captures = {camera: cv2.VideoCapture(str(path)) for camera, path in videos.items()}
    if not all(capture.isOpened() for capture in captures.values()):
        raise FileNotFoundError("Could not open all three R/T videos")
    native_widths = {camera: int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                     for camera, capture in captures.items()}
    sift = cv2.SIFT_create(nfeatures=max_features)
    images = {}
    pairs = {pair: {"first": [], "second": [], "frame": []} for pair in PAIRS}
    try:
        for frame in frames:
            features = {}
            for camera, capture in captures.items():
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot decode {camera} frame {frame}")
                scale = min(1., width / image.shape[1])
                small = cv2.resize(image, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA)
                keypoints, descriptors = sift.detectAndCompute(
                    cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
                images[(camera, int(frame))] = small
                features[camera] = (keypoints, descriptors, scale)
            for pair in PAIRS:
                key1, desc1, scale1 = features[pair[0]]
                key2, desc2, scale2 = features[pair[1]]
                matches = sorted(knn_ratio_matches(desc1, desc2, ratio),
                                 key=lambda match: match.distance)[:limit]
                entry = pairs[pair]
                for match in matches:
                    entry["first"].append(np.array(key1[match.queryIdx].pt) / scale1)
                    entry["second"].append(np.array(key2[match.trainIdx].pt) / scale2)
                    entry["frame"].append(int(frame))
                print(f"Frame {frame}, {pair[0]}-{pair[1]}: {len(matches)} matches",
                      flush=True)
    finally:
        for capture in captures.values():
            capture.release()
    for pair, entry in pairs.items():
        entry["first"] = np.asarray(entry["first"], np.float64).reshape(-1, 2)
        entry["second"] = np.asarray(entry["second"], np.float64).reshape(-1, 2)
        entry["frame"] = np.asarray(entry["frame"], np.int32)
    return images, pairs, native_widths


def fit_inliers(entry, first, second, calibration, threshold_px):
    if len(entry["frame"]) < 8:
        return np.zeros(len(entry["frame"]), bool), {"fit_status": "too_few_matches"}
    matrices = {"camera1": np.load(calibration / f"{first}_K.npy"),
                "camera2": np.load(calibration / f"{second}_K.npy")}
    distortion = {"camera1": np.load(calibration / f"{first}_dist.npy"),
                  "camera2": np.load(calibration / f"{second}_dist.npy")}
    cv2.setRNGSeed(0)
    try:
        fit = fit_essential_pose({"camera1": entry["first"],
                                  "camera2": entry["second"]},
                                 np.ones(len(entry["frame"]), bool),
                                 matrices, distortion, threshold_px, 3000)
    except ValueError as exc:
        return np.zeros(len(entry["frame"]), bool), {
            "fit_status": "failed", "reason": str(exc)}
    return fit["ransac_inlier_mask"], {
        "fit_status": "ok", "ransac_inliers": int(fit["ransac_inliers"]),
        "positive_depth_matches": int(fit["positive_depth"]),
        "rotation_first_to_second": fit["rotation"].tolist(),
        "translation_unit_first_to_second": fit["translation_unit"].tolist()}


def draw_frame(image1, image2, entry, inliers, frame, first, second,
               native_width1, native_width2):
    height = max(len(image1), len(image2))
    width1, width2 = image1.shape[1], image2.shape[1]
    header = 54
    canvas = np.full((header + height, width1 + width2, 3), 27, np.uint8)
    canvas[header:header+image1.shape[0], :width1] = image1
    canvas[header:header+image2.shape[0], width1:width1+width2] = image2
    chosen = np.flatnonzero(entry["frame"] == frame)
    for index in chosen:
        p1 = tuple(np.rint(entry["first"][index] * width1/native_width1).astype(int))
        p2xy = np.rint(entry["second"][index] * width2/native_width2).astype(int)
        p2 = (int(p2xy[0] + width1), int(p2xy[1]))
        p1 = (p1[0], p1[1] + header)
        p2 = (p2[0], p2[1] + header)
        color = (40, 210, 40) if inliers[index] else (40, 40, 230)
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 3, color, 1, cv2.LINE_AA)
    kept = int(inliers[chosen].sum())
    title = (f"{first.upper()}  <->  {second.upper()}     Frame {frame}     "
             f"SIFT {len(chosen)} matches | {kept} RANSAC inliers     "
             "GREEN kept  /  RED rejected")
    cv2.putText(canvas, title, (15, 36), cv2.FONT_HERSHEY_SIMPLEX,
                .75, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas, {"frame": int(frame), "matches": int(len(chosen)),
                    "inliers": kept, "outliers": int(len(chosen)-kept)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=OUTPUT_ROOT / "plots/feature_matches")
    parser.add_argument("--calibration", type=Path,
                        default=OUTPUT_ROOT / "calibration")
    parser.add_argument("--stride", type=int, default=48)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--max-features", type=int, default=1400)
    parser.add_argument("--ratio", type=float, default=.75)
    parser.add_argument("--max-matches", type=int, default=150)
    parser.add_argument("--threshold-px", type=float, default=3.)
    args = parser.parse_args()
    if args.stride < 1 or args.width < 64 or args.max_features < 8 or not 0 < args.ratio < 1:
        parser.error("Invalid SIFT settings")
    videos = video_paths("rt")
    capture = cv2.VideoCapture(str(videos["camera1"]))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    frames = np.arange(0, count, args.stride)
    images, pairs, native_widths = collect(videos, frames, args.width,
                                           args.max_features, args.ratio,
                                           args.max_matches)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"videos": {camera: str(path) for camera, path in videos.items()},
               "frames": frames.tolist(), "stride": args.stride,
               "width": args.width, "max_features": args.max_features,
               "mutual_knn_ratio": args.ratio,
               "essential_ransac_threshold_px": args.threshold_px, "pairs": {}}
    rows = []
    data = {}
    overview = []
    for first, second in PAIRS:
        entry = pairs[(first, second)]
        inliers, fit = fit_inliers(entry, first, second, args.calibration,
                                   args.threshold_px)
        pair_name = f"pair_{first[-1]}{second[-1]}"
        data[f"{pair_name}_first_uv"] = entry["first"]
        data[f"{pair_name}_second_uv"] = entry["second"]
        data[f"{pair_name}_frame"] = entry["frame"]
        data[f"{pair_name}_ransac_inlier"] = inliers
        pair_dir = args.out / pair_name
        pair_dir.mkdir(parents=True, exist_ok=True)
        best = None
        details = []
        for frame in frames:
            canvas, row = draw_frame(images[(first, int(frame))],
                                     images[(second, int(frame))],
                                     entry, inliers, int(frame), first, second,
                                     native_widths[first], native_widths[second])
            path = pair_dir / f"frame_{int(frame):04d}.png"
            if not cv2.imwrite(str(path), canvas):
                raise RuntimeError(f"Could not save {path}")
            row.update({"pair": pair_name, "path": str(path)})
            rows.append(row)
            details.append(row)
            if best is None or (row["inliers"], row["matches"]) > best[0]:
                best = ((row["inliers"], row["matches"]), canvas, row)
        overview.append(best[1])
        summary["pairs"][pair_name] = {
            "cameras": [first, second], "total_matches": len(entry["frame"]),
            "total_inliers": int(inliers.sum()), "fit": fit,
            "best_frame": best[2], "frames": details}
        print(f"{pair_name}: {len(entry['frame'])} total matches, "
              f"{int(inliers.sum())} inliers", flush=True)
    overview_path = args.out / "overview.png"
    if not cv2.imwrite(str(overview_path), np.vstack(overview)):
        raise RuntimeError(f"Could not save {overview_path}")
    root = OUTPUT_ROOT
    with (root / "rt_feature_match_counts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("pair", "frame", "matches",
                                                    "inliers", "outliers", "path"))
        writer.writeheader()
        writer.writerows(rows)
    (root / "rt_feature_matches_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    np.savez_compressed(root / "transforms/rt_sift_correspondences.npz", **data)
    print(f"Overview: {overview_path}", flush=True)


if __name__ == "__main__":
    main()
