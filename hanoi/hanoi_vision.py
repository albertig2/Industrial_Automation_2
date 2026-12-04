"""Finding the plates spread on the mat: the pick-and-place vision finds the squares, and each
square's side in mm says which plate it is."""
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


def which_plate(side):
    """The plate whose width is closest to side, or None if no plate is close enough."""
    plate = int(np.argmin([abs(side - width) for width in hanoi_settings.PLATE_WIDTHS]))
    width = hanoi_settings.PLATE_WIDTHS[plate]
    return plate if abs(side - width) <= hanoi_settings.PLATE_SIZE_TOLERANCE * width else None


def find_plates_and_obstacles(image_bgr, H):
    """Returns the plates, largest first, and the obstacles. Stops if it doesn't find exactly one
    of each plate."""
    blocks, obstacles_in_image = vision.find_blocks_and_obstacles(image_bgr)
    obstacles = [coordinates.obstacle_on_table(obstacle, H) for obstacle in obstacles_in_image]
    plates = []
    for block in blocks:
        x, y = coordinates.pixel_to_robot(H, block.u, block.v)
        side = side_on_table(block, H)
        plate = which_plate(side)
        if plate is None:
            sys.exit(f"The square at ({x:.0f}, {y:.0f}) mm is {side:.0f} mm wide, which is none of the plates "
                     f"{hanoi_settings.PLATE_WIDTHS} mm")
        plates.append(PlateOnTable(plate, x, y, side, block_alignment.rotation_to_square_the_stack(block, H)))

    found = sorted(plate.plate for plate in plates)
    if found != list(range(hanoi_settings.NUMBER_OF_PLATES)):
        widths = [hanoi_settings.PLATE_WIDTHS[plate] for plate in found]
        sys.exit(f"Expected one plate of each size {hanoi_settings.PLATE_WIDTHS} mm, found {widths} mm: "
                 "spread the plates out so none touch, and check the picture")
    return sorted(plates, key=lambda plate: plate.plate, reverse=True), obstacles


def print_found_plates_and_obstacles(plates, obstacles):
    print(f"Found {len(plates)} plate(s) and {len(obstacles)} obstacle(s):")
    for plate in plates:
        print(f"  plate {hanoi_settings.PLATE_WIDTHS[plate.plate]} mm: X = {plate.x:7.1f} mm, Y = {plate.y:7.1f} mm, "
              f"measured {plate.side:.0f} mm wide, turned {plate.turn:+.0f} degrees to square it")
    for number, (x, y, radius) in enumerate(obstacles, start=1):
        print(f"  obstacle {number}: X = {x:7.1f} mm, Y = {y:7.1f} mm, radius {radius:.0f} mm")
