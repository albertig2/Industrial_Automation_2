"""Convert camera pixels to robot millimetres with the calibration (a homography).

The calibration is made by calibration/calibrate_camera.py and saved in calibration.json.
"""
import json

import cv2
import numpy as np

import settings


def load_calibration(path=settings.CALIBRATION_FILE):
    """The 3x3 homography H that maps a pixel (u, v) to a table point (x, y) in mm."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run calibration/calibrate_camera.py first")
    with open(path, encoding="utf-8") as file:
        return np.array(json.load(file)["H"], dtype=float)


def pixel_to_robot(H, u, v):
    """Robot (x, y) in mm of the table point seen at pixel (u, v)."""
    pixel = np.array([[[u, v]]], dtype=np.float32)
    x, y = cv2.perspectiveTransform(pixel, H)[0, 0]
    return float(x), float(y)
