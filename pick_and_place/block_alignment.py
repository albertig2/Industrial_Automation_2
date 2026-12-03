"""Optional: turn each block while carrying it, so the stack ends up square at a chosen orientation.

Used only when "square_the_stack" is true in parameters.json. The block is picked with
Rz = 0 and placed with the Rz returned here, which turns its edges to "orientation_deg"
(measured from the robot X axis).

Check once in the lab: if the blocks end up turned the wrong way, set TURN_DIRECTION = -1.
"""
import numpy as np

from coordinates import pixel_to_robot

TURN_DIRECTION = 1


def edge_angle_on_table(block, H):
    """Angle (degrees) of one of the block's edges, measured in the robot frame.

    Two pixels along the edge are converted to mm, so camera tilt and mirroring
    are taken into account by the calibration.
    """
    along_edge = 20 * np.array([np.cos(np.radians(block.angle)), np.sin(np.radians(block.angle))])
    x0, y0 = pixel_to_robot(H, block.u, block.v)
    x1, y1 = pixel_to_robot(H, block.u + along_edge[0], block.v + along_edge[1])
    return np.degrees(np.arctan2(y1 - y0, x1 - x0))


def rotation_to_square_the_stack(block, H, stack_orientation):
    """Rz (degrees, between -45 and 45) to use at the place pose for this block, so that
    its edges end up at stack_orientation degrees from the robot X axis."""
    difference = edge_angle_on_table(block, H) - stack_orientation
    smallest_turn = (difference + 45) % 90 - 45     # a square looks the same every 90 degrees
    return -TURN_DIRECTION * smallest_turn
