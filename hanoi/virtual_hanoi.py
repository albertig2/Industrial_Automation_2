"""A made-up Tower of Hanoi table, for testing main.py without the lab.

The plates start spread on the mat as set in parameters.json, and the table is drawn as the camera
would see it, so the real vision finds them. The virtual robot from pick_and_place/virtual_table.py
does the moving, the drawing and the arm checks; here it only learns that the plates come in
different sizes, and it stops with an error if it puts a bigger plate on a smaller one or runs
into the plates.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

# First, because it puts the pick_and_place folder on the import path
import hanoi_settings  # noqa: I001

import coordinates
import robot_model
import settings
import virtual_table
import virtual_view

PLATE_WHITE_BGR = (245, 245, 245)
PIN_BLUE_BGR = (255, 0, 0)


def plate_corners(x, y, width, angle):
    half = width / 2
    turn = math.radians(angle)
    return [(x + dx * math.cos(turn) - dy * math.sin(turn), y + dx * math.sin(turn) + dy * math.cos(turn))
            for dx, dy in [(-half, -half), (half, -half), (half, half), (-half, half)]]


def distance_inside(corners, x, y):
    """How far (x, y) is inside the outline; negative outside."""
    return cv2.pointPolygonTest(np.array(corners, dtype=np.float32), (float(x), float(y)), True)


@dataclass
class VirtualPlate:
    """virtual_view draws it like a tower, from its corners and its top."""
    plate: int
    x: float
    y: float
    angle: float
    level: int = 0

    def corners(self):
        return plate_corners(self.x, self.y, hanoi_settings.PLATE_WIDTHS[self.plate], self.angle)

    def top_z(self):
        return settings.TABLE_Z + (self.level + 1) * hanoi_settings.PLATE_HEIGHT


class HanoiTable:
    def __init__(self, pins):
        self.pins = pins
        self.towers = [VirtualPlate(plate, *spot) for plate, spot in enumerate(hanoi_settings.VIRTUAL_PLATES)]
        self.obstacles = [tuple(obstacle) for obstacle in hanoi_settings.VIRTUAL_OBSTACLES]
        self.mat_corners = virtual_table.MAT_CORNERS
        self.robot_to_pixel = np.linalg.inv(coordinates.load_calibration())
        self.view = virtual_view.VirtualView(self)

    def take_picture(self):
        image = np.full((virtual_table.IMAGE_HEIGHT, virtual_table.IMAGE_WIDTH, 3), virtual_table.BACKGROUND_BGR,
                        dtype=np.uint8)
        self._draw(image, self.mat_corners, virtual_table.MAT_GREEN_BGR)
        # From the bottom up, so the camera sees the top plate of a stack
        for plate in sorted(self.towers, key=lambda plate: plate.level):
            self._draw(image, plate.corners(), PLATE_WHITE_BGR)
        for x, y, radius in self.obstacles:
            circle = [(x + radius * math.cos(a), y + radius * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 36)]
            self._draw(image, circle, virtual_table.OBSTACLE_RED_BGR)
        return image

    def _draw(self, image, points_mm, colour):
        cv2.fillPoly(image, [np.round(self._pixels(points_mm)).astype(np.int32)], colour)

    def _pixels(self, points_mm):
        return cv2.perspectiveTransform(np.array([points_mm], dtype=np.float32), self.robot_to_pixel)[0]

    def top_plate_under(self, x, y):
        under = [plate for plate in self.towers if distance_inside(plate.corners(), x, y) > 0]
        return max(under, key=lambda plate: plate.level, default=None)

    def show_found(self, image, plates, obstacles):
        """The picture with the pins marked, and crosses on the plates the vision found."""
        image = image.copy()
        for number, (u, v) in enumerate(self._pixels(self.pins), start=1):
            cv2.drawMarker(image, (round(u), round(v)), PIN_BLUE_BGR, cv2.MARKER_CROSS, 20, 2)
            cv2.putText(image, f"pin {number}", (round(u) + 8, round(v) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        PIN_BLUE_BGR, 2)
        self.view.show_picture(image, [(plate.x, plate.y) for plate in plates], obstacles)

    def show_final_table(self):
        print("Virtual table at the end (plates from the bottom up):")
        for number, pin in enumerate(self.pins, start=1):
            on_pin = sorted((plate for plate in self.towers if math.dist((plate.x, plate.y), pin) < 5),
                            key=lambda plate: plate.level)
            described = [f"{hanoi_settings.PLATE_WIDTHS[plate.plate]} mm at {(plate.angle + 45) % 90 - 45:.1f} degrees"
                         for plate in on_pin]
            print(f"  pin {number}: " + (", ".join(described) or "empty"))
        self.view.keep_open()


class HanoiVirtualRobot(virtual_table.VirtualRobot):
    """The pick-and-place virtual robot, holding plates of different sizes. held_block_angle is set
    while a plate is held, so the inherited methods know it is holding something."""

    def __init__(self, table):
        self.held_plate = None
        super().__init__(table)

    def _held_block_corners(self, q_deg):
        if self.held_plate is None:
            return None
        cup_x, cup_y, _ = robot_model.arm_points(q_deg)[6]
        return plate_corners(cup_x, cup_y, hanoi_settings.PLATE_WIDTHS[self.held_plate.plate], self.held_block_angle)

    def _stop_if_hitting_something(self, point):
        x, y, flange_z = point[:3]
        cup_tip_z = flange_z - settings.TOOL_LENGTH
        lowest_z, held_plate_reach = cup_tip_z, 0
        if self.held_plate is not None:
            lowest_z = cup_tip_z - (hanoi_settings.PLATE_HEIGHT - settings.PRESS_DEPTH)
            held_plate_reach = hanoi_settings.plate_reach(self.held_plate.plate)
        where = f"at ({x:.0f}, {y:.0f}, {flange_z:.0f}) mm"
        if lowest_z < settings.TABLE_Z - 0.5:
            raise RuntimeError(f"Virtual robot crashed into the table {where}")
        for plate in self.table.towers:
            is_over_the_plate = distance_inside(plate.corners(), x, y) > -held_plate_reach
            if is_over_the_plate and lowest_z < plate.top_z() - settings.PRESS_DEPTH - 0.5:
                raise RuntimeError(f"Virtual robot crashed into the {hanoi_settings.PLATE_WIDTHS[plate.plate]} mm "
                                   f"plate {where}")

    def _grip_if_pressing_on_a_block(self):
        if not self.vacuum_on or self.held_plate is not None:
            return
        x, y, flange_z = self.pose[:3]
        plate = self.table.top_plate_under(x, y)
        cup_tip_z = flange_z - settings.TOOL_LENGTH
        if plate is None or abs(cup_tip_z - (plate.top_z() - settings.PRESS_DEPTH)) > 1:
            return
        if self.grips_to_fail:
            self.grips_to_fail -= 1
            return
        self.table.towers.remove(plate)
        self.held_plate = plate
        self.held_block_angle = plate.angle
        self.rz_when_gripped = self.pose[5]
        self.table.view.draw_table()
        self.table.view.draw_robot(self.q, self._held_block_corners(self.q))

    def _put_down_block(self):
        x, y = self.pose[:2]
        plate = self.held_plate
        below = self.table.top_plate_under(x, y)
        if below is not None and below.plate < plate.plate:
            raise RuntimeError(f"Virtual robot put the {hanoi_settings.PLATE_WIDTHS[plate.plate]} mm plate on a "
                               f"smaller one, at ({x:.0f}, {y:.0f}) mm")
        # The same turning convention as block_alignment: the plate turns with the cup's Rz
        plate.angle = self.held_block_angle + self.pose[5] - self.rz_when_gripped
        plate.x, plate.y = x, y
        plate.level = below.level + 1 if below is not None else 0
        self.table.towers.append(plate)
        self.held_plate, self.held_block_angle = None, None
