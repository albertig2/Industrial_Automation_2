"""Finding the plates spread on the mat: the pick-and-place vision finds the squares, and they are
sorted by their side in mm to say which plate each one is."""
import math
import sys
from typing import NamedTuple

import numpy as np

# First, because it puts the pick_and_place folder on the import path
import hanoi_settings  # noqa: I001

import block_alignment
import coordinates
import vision


class PlateOnTable(NamedTuple):
    plate: int
    x: float
    y: float
    side: float
    turn: float  # how much to turn it while carrying it, so the tower ends up square


def side_on_table(block, H):
    """The two ends of an edge are converted to mm, so the calibration takes care of camera tilt."""
    along_edge = block.side_pixels * np.array([np.cos(np.radians(block.angle)), np.sin(np.radians(block.angle))])
    start = coordinates.pixel_to_robot(H, block.u - along_edge[0] / 2, block.v - along_edge[1] / 2)
    end = coordinates.pixel_to_robot(H, block.u + along_edge[0] / 2, block.v + along_edge[1] / 2)
    return math.dist(start, end)


def find_plates_and_obstacles(image_bgr, H):
    """Returns the plates, largest first, and the obstacles. The squares are sorted by their measured
    side from small to large, so the smallest is plate 0, whatever their exact size. Stops if it
    doesn't find one square for each plate."""
    blocks, obstacles_in_image = vision.find_blocks_and_obstacles(image_bgr)
    obstacles = [coordinates.obstacle_on_table(obstacle, H) for obstacle in obstacles_in_image]
    if len(blocks) != hanoi_settings.NUMBER_OF_PLATES:
        sys.exit(f"Expected {hanoi_settings.NUMBER_OF_PLATES} plates, found {len(blocks)} square(s): "
                 "spread the plates out so none touch, and check the picture")

    blocks_small_to_large = sorted(blocks, key=lambda block: side_on_table(block, H))
    plates = []
    for plate, block in enumerate(blocks_small_to_large):
        x, y = coordinates.pixel_to_robot(H, block.u, block.v)
        plates.append(PlateOnTable(plate, x, y, side_on_table(block, H),
                                   block_alignment.rotation_to_square_the_stack(block, H)))
    return plates[::-1], obstacles


def print_found_plates_and_obstacles(plates, obstacles):
    print(f"Found {len(plates)} plate(s) and {len(obstacles)} obstacle(s):")
    for plate in plates:
        print(f"  plate {hanoi_settings.PLATE_WIDTHS[plate.plate]} mm: X = {plate.x:7.1f} mm, Y = {plate.y:7.1f} mm, "
              f"measured {plate.side:.0f} mm wide, turned {plate.turn:+.0f} degrees to square it")
    for number, (x, y, radius) in enumerate(obstacles, start=1):
        print(f"  obstacle {number}: X = {x:7.1f} mm, Y = {y:7.1f} mm, radius {radius:.0f} mm")
