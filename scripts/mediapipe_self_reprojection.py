"""Project each camera's independent MediaPipe 3D pose into its own 2D image."""

from pathlib import Path

import cv2
import numpy as np

from project_independent_skeletons import load_intrinsics, project


def self_reprojection_errors(source: Path, calibration: Path,
                             camera2_recording: Path,
                             camera2_calibration_width: int = 1214) -> dict:
    capture = cv2.VideoCapture(str(camera2_recording))
    camera2_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    capture.release()
    if camera2_width <= 0:
        raise ValueError(f"Cannot read camera 2 width: {camera2_recording}")
    matrices, distortion = load_intrinsics(calibration,
                                           camera2_calibration_width,
                                           camera2_width)
    with np.load(source) as data:
        frames = data["frames"].astype(int)
        xyz = {camera: data[f"{camera}_xyz"].copy()
               for camera in ("camera1", "camera2")}
        observed = {camera: data[f"{camera}_uv"].copy()
                    for camera in ("camera1", "camera2")}
        saved_valid = {camera: data[f"{camera}_valid"].copy()
                       for camera in ("camera1", "camera2")}
    errors = {}
    for camera in ("camera1", "camera2"):
        if xyz[camera].shape != (len(frames), 33, 3):
            raise ValueError(f"Expected 33 MediaPipe joints in {source}")
        error = np.full((len(frames), 33), np.nan)
        for index in range(len(frames)):
            projected = project(xyz[camera][index], matrices[camera],
                                distortion[camera])
            valid = (saved_valid[camera][index]
                     & np.isfinite(observed[camera][index]).all(axis=1)
                     & np.isfinite(projected).all(axis=1))
            error[index, valid] = np.linalg.norm(
                projected[valid] - observed[camera][index, valid], axis=1)
        errors[camera] = error
    return {"frames": frames, "errors": errors,
            "definition": "Same-camera MediaPipe world pose -> body/face PnP -> camera 3D -> original 2D detections"}
