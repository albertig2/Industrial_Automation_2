

import cv2

import numpy as np

# One point per row, in the same order in both arrays
P_pix = np.array([[548, 200], [415, 148], [444, 242], [508, 274]], dtype=np.float32)
P_mm = np.array([[55, 350], [-140, 425], [-90, 284], [-1, 243]], dtype=np.float32)

H, _ = cv2.findHomography(P_pix, P_mm) # pixels -> mm

def pixel_to_robot(H, u, v):
    point = np.array([[[u, v]]], dtype=np.float32)
    x, y = cv2.perspectiveTransform(point, H)[0, 0]
    return float(x), float(y)

x, y = pixel_to_robot(H, 509, 272)
print(f"block: X={x:.1f} mm, Y={y:.1f} mm")

8