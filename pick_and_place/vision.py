"""Find the blocks on the green cutting mat (Peter Corke's Machine Vision Toolbox).

Idea: the mat is the only large green, saturated area. Everything on the mat that is
not green (white dice, black pips, coloured paper) is an object. Small things (the
white grid lines) are removed, holes (the pips) are filled, and the blobs that have
the size of a block are the blocks.
"""
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from machinevisiontoolbox import Image

import settings


class BlockInImage(NamedTuple):
    u: float            # centre, pixels of the full image
    v: float
    angle: float        # rotation of the block's edges in the image (degrees)
    area: float         # pixels


def green_mat_mask(image):
    """True where the pixel has the hue and saturation of the mat."""
    hsv = image.colorspace("hsv")
    hue, saturation = hsv.plane("h"), hsv.plane("s")
    low, high = settings.MAT_HUE_RANGE
    return (hue > low) & (hue < high) & (saturation > settings.MAT_MIN_SATURATION)


def find_blocks(image_bgr):
    """Blocks found on the mat, largest first (at most NUMBER_OF_BLOCKS)."""
    image = Image(image_bgr, colororder="BGR")
    green = green_mat_mask(image)

    mat = green.blobs().sort(by="area", reverse=True)[0]
    u_min, u_max, v_min, v_max = mat.bbox
    not_green_on_mat = (~green).roi([u_min, u_max, v_min, v_max])

    square = np.ones((settings.CLEANUP_SIZE, settings.CLEANUP_SIZE))
    objects = not_green_on_mat.open(square).close(square)   # remove grid lines, fill the pips

    blobs = objects.blobs().filter(area=settings.BLOCK_AREA_PIXELS, touch=False)  # touching = mat edge
    blobs = blobs.sort(by="area", reverse=True)[:settings.NUMBER_OF_BLOCKS]
    return [BlockInImage(u=float(blob.uc + u_min), v=float(blob.vc + v_min),
                         angle=float(blob.MER[4]), area=float(blob.area))
            for blob in blobs]


def show_found_blocks(image_bgr, blocks, robot_positions):
    """Show the picture with every block marked, numbered and labelled with its robot position."""
    Image(image_bgr, colororder="BGR").disp(title=f"{len(blocks)} block(s) found")
    for number, (block, (x, y)) in enumerate(zip(blocks, robot_positions), start=1):
        plt.plot(block.u, block.v, "r+", markersize=18, markeredgewidth=2)
        plt.text(block.u + 12, block.v - 12, f"{number}: ({x:.0f}, {y:.0f}) mm",
                 color="yellow", fontsize=10, fontweight="bold")
