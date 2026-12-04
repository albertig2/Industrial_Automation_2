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


def obstacle_on_table(obstacle, H):
    """A circle (x, y, radius) in mm around the obstacle, reaching its bounding box's farthest corner."""
    corners = [pixel_to_robot(H, u, v) for u in (obstacle.u_min, obstacle.u_max) for v in (obstacle.v_min, obstacle.v_max)]
    x, y = pixel_to_robot(H, (obstacle.u_min + obstacle.u_max) / 2, (obstacle.v_min + obstacle.v_max) / 2)
    radius = max(np.hypot(corner_x - x, corner_y - y) for corner_x, corner_y in corners)
    return x, y, float(radius)
