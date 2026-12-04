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


def robot_to_pixel(H, x, y):
    point = np.array([[[x, y]]], dtype=np.float32)
    u, v = cv2.perspectiveTransform(point, np.linalg.inv(H))[0, 0]
    return float(u), float(v)


def obstacle_on_table(obstacle, H):
    """The smallest circle (x, y, radius) in mm that holds the obstacle's outline. The outline is
    turned into mm first, so the circle is right on the table even where the camera sees it at a slant."""
    outline_pixels = np.float32(obstacle.outline_pixels).reshape(-1, 1, 2)
    (x, y), radius = cv2.minEnclosingCircle(cv2.perspectiveTransform(outline_pixels, H))
    return float(x), float(y), float(radius)
