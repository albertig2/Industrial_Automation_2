"""Find the blocks on the green cutting mat (Machine Vision Toolbox).

The mat is the largest green area, so anything on it that isn't green is an object. Blobs
of block size, after the grid lines are removed and the pips filled, are the blocks.
"""
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from machinevisiontoolbox import Image

import settings


class BlockInImage(NamedTuple):
    u: float
    v: float
    angle: float
    area: float


def green_mat_mask(image):
    hsv = image.colorspace("hsv")
    hue, saturation = hsv.plane("h"), hsv.plane("s")
    low, high = settings.MAT_HUE_RANGE
    return (hue > low) & (hue < high) & (saturation > settings.MAT_MIN_SATURATION)


def find_blocks(image_bgr):
    image = Image(image_bgr, colororder="BGR")
    green = green_mat_mask(image)

    mat = green.blobs().sort(by="area", reverse=True)[0]
    u_min, u_max, v_min, v_max = mat.bbox
    not_green_on_mat = (~green).roi([u_min, u_max, v_min, v_max])

    square = np.ones((settings.CLEANUP_SIZE, settings.CLEANUP_SIZE))
    objects_without_grid_lines_or_pips = not_green_on_mat.open(square).close(square)

    blobs = objects_without_grid_lines_or_pips.blobs().filter(area=settings.BLOCK_AREA_PIXELS, touch=False)
    blobs = blobs.sort(by="area", reverse=True)[:settings.NUMBER_OF_BLOCKS]
    return [BlockInImage(u=float(blob.uc + u_min), v=float(blob.vc + v_min),
                         angle=float(blob.MER[4]), area=float(blob.area))
            for blob in blobs]


def print_found_blocks(robot_positions):
    print(f"Found {len(robot_positions)} block(s):")
    for number, (x, y) in enumerate(robot_positions, start=1):
        print(f"  {number}: X = {x:7.1f} mm, Y = {y:7.1f} mm")


def show_found_blocks(image_bgr, blocks, robot_positions):
    Image(image_bgr, colororder="BGR").disp(title=f"{len(blocks)} block(s) found")
    for number, (block, (x, y)) in enumerate(zip(blocks, robot_positions), start=1):
        plt.plot(block.u, block.v, "r+", markersize=18, markeredgewidth=2)
        plt.text(block.u + 12, block.v - 12, f"{number}: ({x:.0f}, {y:.0f}) mm",
                 color="yellow", fontsize=10, fontweight="bold")
