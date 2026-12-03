"""Camera pixels to robot millimetres, with the homography from calibration/calibrate_camera.py."""
import json

import cv2
import numpy as np

import settings


def load_calibration(path=settings.CALIBRATION_FILE):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run calibration/calibrate_camera.py first")
    with open(path, encoding="utf-8") as file:
        return np.array(json.load(file)["H"], dtype=float)


def pixel_to_robot(H, u, v):
    pixel = np.array([[[u, v]]], dtype=np.float32)
    x, y = cv2.perspectiveTransform(pixel, H)[0, 0]
    return float(x), float(y)
