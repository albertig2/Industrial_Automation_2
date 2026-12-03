"""Turn each block while carrying it so the stack ends up square, with its edges at STACK_ORIENTATION.

If the blocks end up turned the wrong way in the lab, set TURN_DIRECTION = -1.
"""
import numpy as np

import settings
from coordinates import pixel_to_robot

TURN_DIRECTION = 1


def edge_angle_on_table(block, H):
    """Two pixels along the edge are converted to mm, so the calibration takes care of camera tilt."""
    along_edge = 20 * np.array([np.cos(np.radians(block.angle)), np.sin(np.radians(block.angle))])
    x0, y0 = pixel_to_robot(H, block.u, block.v)
    x1, y1 = pixel_to_robot(H, block.u + along_edge[0], block.v + along_edge[1])
    return np.degrees(np.arctan2(y1 - y0, x1 - x0))


def rotation_to_square_the_stack(block, H):
    difference = edge_angle_on_table(block, H) - settings.STACK_ORIENTATION
    smallest_turn = (difference + 45) % 90 - 45  # a square looks the same every 90 degrees
    return -TURN_DIRECTION * smallest_turn
