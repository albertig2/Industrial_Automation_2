"""Pictures from the camera above the table, and image files.

cv2.imread and cv2.imwrite fail on paths with letters like "ó", so files go through numpy instead.
"""
import sys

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


def get_picture(image_file=None, camera_index=settings.CAMERA_INDEX):
    if image_file:
        image = read_image(image_file)
        if image is None:
            sys.exit(f"Could not read {image_file}")
        return image
    image = take_picture(camera_index)
    save_image(settings.LAST_IMAGE_FILE, image)
    print(f"Picture saved to {settings.LAST_IMAGE_FILE}")
    return image
