"""Find the blocks and the obstacles on the green cutting mat (Machine Vision Toolbox).

The mat is the largest green area, so anything on it that isn't green is an object. After the grid
lines are removed and the pips filled, square blobs of block size are blocks and the rest are obstacles.
A tower of blocks looks like a single block from above.
"""
from typing import NamedTuple

import cv2
import numpy as np
from machinevisiontoolbox import Image

import settings


class BlockInImage(NamedTuple):
    u: float
    v: float
    angle: float
    side_pixels: float


class ObstacleInImage(NamedTuple):
    u_min: float
    u_max: float
    v_min: float
    v_max: float


def green_mat_mask(image_bgr):
    # OpenCV's HSV, because the toolbox's hue and saturation scales differ between versions
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue, saturation = hsv[..., 0], hsv[..., 1]
    low, high = settings.MAT_HUE_RANGE
    return Image((hue > low) & (hue < high) & (saturation > settings.MAT_MIN_SATURATION))


def looks_like_a_block(blob):
    smallest_area, largest_area = settings.BLOCK_AREA_PIXELS
    width, height = blob.MER[2], blob.MER[3]
    is_square = 0.8 < width / height < 1.25 and blob.area / (width * height) > 0.85
    return smallest_area <= blob.area <= largest_area and is_square


def find_blocks_and_obstacles(image_bgr):
    green = green_mat_mask(image_bgr)

    mat = green.blobs().sort(by="area", reverse=True)[0]
    u_min, u_max, v_min, v_max = mat.bbox
    not_green_on_mat = (~green).roi([u_min, u_max, v_min, v_max])

    square = np.ones((settings.CLEANUP_SIZE, settings.CLEANUP_SIZE))
    objects_without_grid_lines_or_pips = not_green_on_mat.open(square).close(square)

    blocks, obstacles = [], []
    for blob in objects_without_grid_lines_or_pips.blobs():
        # Blobs touching the edge are the mat's border and the grid lines joined to it
        if blob.touch or blob.area < settings.MIN_OBSTACLE_AREA_PIXELS:
            continue
        if looks_like_a_block(blob):
            blocks.append(BlockInImage(u=float(blob.uc + u_min), v=float(blob.vc + v_min), angle=float(blob.MER[4]),
                                       side_pixels=float(blob.MER[2] + blob.MER[3]) / 2))
        else:
            blob_u_min, blob_u_max, blob_v_min, blob_v_max = blob.bbox
            obstacles.append(ObstacleInImage(u_min=float(blob_u_min + u_min), u_max=float(blob_u_max + u_min),
                                             v_min=float(blob_v_min + v_min), v_max=float(blob_v_max + v_min)))
    return blocks, obstacles


def print_found_blocks_and_obstacles(block_positions, obstacles):
    print(f"Found {len(block_positions)} block(s) or tower(s) and {len(obstacles)} obstacle(s):")
    for number, (x, y) in enumerate(block_positions, start=1):
        print(f"  block {number}: X = {x:7.1f} mm, Y = {y:7.1f} mm")
    for number, (x, y, radius) in enumerate(obstacles, start=1):
        print(f"  obstacle {number}: X = {x:7.1f} mm, Y = {y:7.1f} mm, radius {radius:.0f} mm")
