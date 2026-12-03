"""Take pictures with the camera above the table, and read or save image files (OpenCV).

cv2.imread / cv2.imwrite fail on paths with letters like "ó", so files are read and
written through numpy instead.
"""
import cv2
import numpy as np

import settings


def take_picture(camera_index=settings.CAMERA_INDEX, warmup_frames=10):
    """One BGR picture from the camera. The first frames are thrown away while auto-exposure settles."""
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
    """Read an image file (BGR). Returns None if it cannot be read."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def save_image(path, image):
    """Save an image; the format comes from the file extension."""
    ok, data = cv2.imencode("." + str(path).rsplit(".", 1)[-1], image)
    if ok:
        data.tofile(path)
    return ok
