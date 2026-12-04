"""Find the blocks and the obstacles on the green cutting mat (Machine Vision Toolbox).

The mat is the largest green area, so anything on it that isn't green is an object. After the grid
lines are removed and the pips filled, square blobs of block size are blocks and the rest are obstacles.
A tower of blocks looks like a single block from above.
"""
import textwrap
from typing import NamedTuple

import cv2
import numpy as np
from machinevisiontoolbox import Image

import coordinates
import settings

REACHABLE_BGR = (0, 200, 0)
NOT_CHECKED_BGR = (200, 200, 200)
LEFT_OUT_BGR = (0, 0, 255)
OBSTACLE_BGR = (0, 140, 255)
STACK_BGR = (255, 100, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


class BlockInImage(NamedTuple):
    u: float
    v: float
    angle: float
    side_pixels: float


class ObstacleInImage(NamedTuple):
    outline_pixels: np.ndarray  # the (u, v) points around its edge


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
            obstacles.append(ObstacleInImage(outline_pixels=blob.perimeter.T + [u_min, v_min]))
    return blocks, obstacles


def circle_in_image(H, x, y, radius_mm):
    """A circle on the table, as the points of its outline in the picture."""
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    return np.int32([coordinates.robot_to_pixel(H, x + radius_mm * np.cos(angle), y + radius_mm * np.sin(angle))
                     for angle in angles])


def write_label(image, text, u, v, colour, size=0.45):
    """Writes text at (u, v) on a dark box, so it can be read on the green mat and on white blocks.
    It is moved inside the picture if it would stick out."""
    (width, height), _ = cv2.getTextSize(text, FONT, size, 1)
    u = int(min(max(u, 2), image.shape[1] - width - 2))
    v = int(min(max(v, height + 3), image.shape[0] - 4))
    cv2.rectangle(image, (u - 2, v - height - 3), (u + width + 2, v + 3), (0, 0, 0), -1)
    cv2.putText(image, text, (u, v), FONT, size, colour, 1, cv2.LINE_AA)


def summary_strip(width, lines_and_colours, size=0.45):
    """A black strip with one line of text per row, to go under the picture."""
    line_height = 20
    strip = np.zeros((line_height * len(lines_and_colours) + 8, width, 3), np.uint8)
    for row, (line, colour) in enumerate(lines_and_colours, start=1):
        cv2.putText(strip, line, (8, line_height * row), FONT, size, colour, 1, cv2.LINE_AA)
    return strip


def draw_what_was_found(image_bgr, H, blocks, obstacles, left_out=None, stop_reason=None):
    """A copy of the picture where every object found is labelled as a block or an obstacle,
    numbered as in the printout, with a strip underneath saying why any block won't be picked, or
    why the task stopped.
    Each obstacle has its circle, and around it a thin ring at the safety margin, which no part of
    the arm crosses."""
    left_out = left_out or {}
    drawing = image_bgr.copy()
    for number, (x, y, radius) in enumerate(obstacles, start=1):
        cv2.polylines(drawing, [circle_in_image(H, x, y, radius)], True, OBSTACLE_BGR, 2)
        cv2.polylines(drawing, [circle_in_image(H, x, y, radius + settings.OBSTACLE_MARGIN)], True, OBSTACLE_BGR, 1)
        u, v = coordinates.robot_to_pixel(H, x, y)
        write_label(drawing, f"obstacle {number}", u - 35, v + 5, OBSTACLE_BGR)

    stack_u, stack_v = coordinates.robot_to_pixel(H, *settings.STACK_POSITION_XY)
    cv2.drawMarker(drawing, (int(stack_u), int(stack_v)), STACK_BGR, cv2.MARKER_CROSS, 20, 2)
    write_label(drawing, "stack", stack_u + 8, stack_v - 8, STACK_BGR)

    # Blocks last, so their labels are drawn over the circles
    for number, block in enumerate(blocks, start=1):
        if stop_reason:
            # The task stopped before the blocks could all be checked, so none is marked as unreachable
            colour = NOT_CHECKED_BGR
        else:
            colour = LEFT_OUT_BGR if number in left_out else REACHABLE_BGR
        corners = cv2.boxPoints(((block.u, block.v), (block.side_pixels, block.side_pixels), block.angle))
        cv2.polylines(drawing, [np.int32(corners)], True, colour, 2)
        write_label(drawing, f"block {number}", block.u - 25, block.v + block.side_pixels / 2 + 16, colour)

    found = f"Found {len(blocks)} block(s) and {len(obstacles)} obstacle(s)"
    if stop_reason:
        summary = found + ": none will be picked"
        reasons = f"Task stopped: {stop_reason}".splitlines()
    else:
        summary = found + f": {len(blocks) - len(left_out)} block(s) to pick, {len(left_out)} not picked"
        reasons = [f"block {number} not picked: {reason}" for number, reason in left_out.items()]
    lines = [(summary, (255, 255, 255))]
    if obstacles:
        lines.append((f"Thin ring: the arm keeps {settings.OBSTACLE_MARGIN:g} mm from each obstacle "
                      "(obstacle_safety_margin_mm in parameters.json)", OBSTACLE_BGR))
    for reason in reasons:
        lines += [(line, LEFT_OUT_BGR) for line in textwrap.wrap(reason, 85)]
    return np.vstack([drawing, summary_strip(drawing.shape[1], lines)])


def print_found_blocks_and_obstacles(block_positions, obstacles):
    print(f"Found {len(block_positions)} block(s) or tower(s) and {len(obstacles)} obstacle(s):")
    for number, (x, y) in enumerate(block_positions, start=1):
        print(f"  block {number}: X = {x:7.1f} mm, Y = {y:7.1f} mm")
    for number, (x, y, radius) in enumerate(obstacles, start=1):
        print(f"  obstacle {number}: X = {x:7.1f} mm, Y = {y:7.1f} mm, radius {radius:.0f} mm")
