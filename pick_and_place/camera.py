"""Pictures from the camera above the table, and image files.

cv2.imread and cv2.imwrite fail on paths with letters like "ó", so files go through numpy instead.
"""
import os

import cv2
import numpy as np

import settings


def take_picture(camera_index=settings.CAMERA_INDEX, warmup_frames=3):
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera {camera_index}: try another index with --camera")
    for _ in range(warmup_frames):
        capture.read()
    ok, image = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Camera {camera_index} did not deliver a picture")
    return image


def read_image(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def save_image(path, image):
    ok, data = cv2.imencode("." + str(path).rsplit(".", 1)[-1], image)
    if ok:
        data.tofile(path)
    return ok


def open_in_image_viewer(path):
    """Opens the picture in the Windows image viewer. The program goes on without waiting for it."""
    try:
        os.startfile(path)
    except OSError as problem:
        # Not seeing the picture is no reason to stop the robot
        print(f"Could not open {path}: {problem}")

