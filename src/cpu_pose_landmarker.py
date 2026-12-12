"""CPU BlazePose inference for macOS sessions without an OpenGL context.

Uses the two TFLite models inside the project's MediaPipe .task bundle. The
detector is run independently on each frame; coordinates and world joints use
the same 33-landmark convention as MediaPipe Pose Landmarker.

Anchor and ROI parameters follow MediaPipe's pose_detection_cpu.pbtxt and
pose_detection_to_roi.pbtxt graphs.
"""

from __future__ import annotations

import math
from pathlib import Path
import zipfile

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter


def _anchors() -> np.ndarray:
    # MediaPipe pose detector: 224 input, strides 8,16,32,32,32. Equal
    # stride layers are interleaved at each grid cell.
    points = []
    for stride, copies in ((8, 2), (16, 2), (32, 6)):
        n = math.ceil(224 / stride)
        for y in range(n):
            for x in range(n):
                points.extend([((x + .5) / n, (y + .5) / n)] * copies)
    result = np.asarray(points, np.float32)
    assert result.shape == (2254, 2)
    return result


class CPUPoseLandmarker:
    def __init__(self, bundle: str | Path, detection_score: float = .5,
                 presence_score: float = .5):
        self.detection_score = detection_score
        self.presence_score = presence_score
        self.anchors = _anchors()
        with zipfile.ZipFile(bundle) as archive:
            self.detector = Interpreter(model_content=archive.read("pose_detector.tflite"),
                                        num_threads=4)
            self.landmarker = Interpreter(model_content=archive.read("pose_landmarks_detector.tflite"),
                                          num_threads=4)
        self.detector.allocate_tensors()
        self.landmarker.allocate_tensors()

    @staticmethod
    def _infer(model: Interpreter, rgb: np.ndarray) -> dict[str, np.ndarray]:
        model.set_tensor(model.get_input_details()[0]["index"], rgb[None].astype(np.float32))
        model.invoke()
        return {detail["name"]: model.get_tensor(detail["index"])[0]
                for detail in model.get_output_details()}

    def detect(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        height, width = bgr.shape[:2]
        side = max(height, width)
        pad_x = (side - width) / 2
        pad_y = (side - height) / 2
        square = cv2.copyMakeBorder(bgr, int(pad_y), int(side-height-pad_y),
                                    int(pad_x), int(side-width-pad_x),
                                    cv2.BORDER_CONSTANT)
        detector_rgb = cv2.cvtColor(cv2.resize(square, (224, 224)), cv2.COLOR_BGR2RGB)
        raw = self._infer(self.detector, detector_rgb / 127.5 - 1.)
        scores = raw["Identity_1"].ravel()
        best = int(np.argmax(scores))
        if 1 / (1 + np.exp(-np.clip(scores[best], -100, 100))) < self.detection_score:
            return None
        box = raw["Identity"][best]
        # Keypoint 0 is mid hip, keypoint 1 encodes body size and rotation.
        keypoints = box[4:8].reshape(2, 2) / 224 + self.anchors[best]
        center, scale_point = (keypoints * side - (pad_x, pad_y))
        vector = scale_point - center
        radius = float(np.linalg.norm(vector))
        if radius < 5:
            return None
        angle = math.pi / 2 - math.atan2(-vector[1], vector[0])
        crop_side = 2 * radius * 1.25
        xaxis = np.array([math.cos(angle), math.sin(angle)]) * crop_side
        yaxis = np.array([-math.sin(angle), math.cos(angle)]) * crop_side
        top_left = center - .5 * (xaxis + yaxis)
        src = np.float32([top_left, top_left + xaxis, top_left + yaxis])
        dst = np.float32([[0, 0], [256, 0], [0, 256]])
        warp = cv2.getAffineTransform(src, dst)
        crop = cv2.warpAffine(bgr, warp, (256, 256), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        raw_lm = self._infer(self.landmarker, crop_rgb / 255.)
        if float(raw_lm["Identity_1"].ravel()[0]) < self.presence_score:
            return None
        landmarks = raw_lm["Identity"].reshape(39, 5)[:33]
        crop_xy = landmarks[:, :2]
        original_xy = cv2.transform(crop_xy[None], cv2.invertAffineTransform(warp))[0]
        normalized = original_xy / (width, height)
        visibility = 1 / (1 + np.exp(-np.clip(landmarks[:, 3], -100, 100)))
        world = raw_lm["Identity_4"].reshape(39, 3)[:33].copy()
        rotation = np.array([[math.cos(angle), -math.sin(angle), 0],
                             [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
        world = world @ rotation.T
        return normalized, world, visibility
