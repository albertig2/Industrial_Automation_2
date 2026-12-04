"""A made-up table for testing the whole program without the lab.

The table is drawn as the camera would see it, using the real calibration, so the real vision finds
the blocks and obstacles. The virtual robot moves blocks on it: the vacuum only holds when the cup
presses on the top of a tower, and the robot stops with an error if it would hit something.
Obstacles are infinitely tall, so no part of the arm may cross one seen from above.
The towers and obstacles are set in parameters.json, under "virtual_table". virtual_view.py shows
it all while the task runs.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

import coordinates
import robot_model
import settings
import trajectory
import virtual_view

# Corners of the cutting mat in robot mm, read off a real camera picture
MAT_CORNERS = [(108, 84), (-456, 89), (-470, 509), (102, 536)]
IMAGE_WIDTH, IMAGE_HEIGHT = 640, 480
BACKGROUND_BGR = (200, 200, 200)
MAT_GREEN_BGR = (117, 121, 71)
BLOCK_WHITE_BGR = (245, 245, 245)
OBSTACLE_RED_BGR = (40, 40, 190)
CUP_TRAVEL_PER_DRAWING = 15


@dataclass
class Tower:
    x: float
    y: float
    blocks: int
    angle: float

    def top_z(self):
        return settings.TABLE_Z + self.blocks * settings.BLOCK_HEIGHT

    def corners(self):
        return square_corners(self.x, self.y, self.angle)


def square_corners(x, y, angle):
    half = settings.BLOCK_WIDTH / 2
    turn = math.radians(angle)
    return [(x + dx * math.cos(turn) - dy * math.sin(turn), y + dx * math.sin(turn) + dy * math.cos(turn))
            for dx, dy in [(-half, -half), (half, -half), (half, half), (-half, half)]]


class VirtualTable:
    def __init__(self):
        self.towers = [Tower(*tower) for tower in settings.VIRTUAL_TOWERS]
        self.obstacles = [tuple(obstacle) for obstacle in settings.VIRTUAL_OBSTACLES]
        self.mat_corners = MAT_CORNERS
        self.robot_to_pixel = np.linalg.inv(coordinates.load_calibration())
        self.view = virtual_view.VirtualView(self)

    def take_picture(self):
        image = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), BACKGROUND_BGR, dtype=np.uint8)
        self._draw(image, MAT_CORNERS, MAT_GREEN_BGR)
        for tower in self.towers:
            self._draw(image, tower.corners(), BLOCK_WHITE_BGR)
        for x, y, radius in self.obstacles:
            circle = [(x + radius * math.cos(a), y + radius * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 36)]
            self._draw(image, circle, OBSTACLE_RED_BGR)
        return image

    def _draw(self, image, points_mm, colour):
        pixels = cv2.perspectiveTransform(np.array([points_mm], dtype=np.float32), self.robot_to_pixel)[0]
        cv2.fillPoly(image, [np.round(pixels).astype(np.int32)], colour)

    def tower_under(self, x, y, reach=settings.BLOCK_WIDTH / 2):
        for tower in self.towers:
            if math.hypot(x - tower.x, y - tower.y) < reach:
                return tower
        return None

    def show_found(self, image, block_positions, obstacles):
        self.view.show_picture(image, block_positions, obstacles)

    def show_final_table(self):
        print("Virtual table at the end:")
        for tower in self.towers:
            print(f"  tower of {tower.blocks} at ({tower.x:.0f}, {tower.y:.0f}) mm, edges at {(tower.angle + 45) % 90 - 45:.1f} degrees")
        for x, y, radius in self.obstacles:
            print(f"  obstacle at ({x:.0f}, {y:.0f}) mm, radius {radius:.0f} mm")
        self.view.keep_open()


class VirtualRobot:
    """Has the same methods as robot_interface.RealRobot."""

    def __init__(self, table):
        self.table = table
        self.q = np.array(settings.REST_JOINT_ANGLES, dtype=float)
        self.pose = self._cup_down_pose_at(self.q)
        self.vacuum_on = False
        self.held_block_angle = None
        self.rz_when_gripped = 0
        self.grips_to_fail = 1 if settings.VIRTUAL_FIRST_PICK_FAILS else 0
        self.table.view.draw_robot(self.q, self._held_block_corners(self.q))

    def move_to_joint_angles(self, q_deg):
        self._move_through_joint_angles(trajectory.plan_joint_move(self.q, q_deg))
        self.pose = self._cup_down_pose_at(q_deg)
        self._grip_if_pressing_on_a_block()

    def move_to_pose(self, pose):
        self._move_through_joint_angles(trajectory.plan_joint_move(self.q, self._joint_angles_for(pose)))
        self.pose = np.array(pose, dtype=float)
        self._grip_if_pressing_on_a_block()

    def move_in_straight_line(self, pose):
        start, end = self.pose, np.array(pose, dtype=float)
        for point in trajectory.points_along_path(np.array([start, end]))[1:]:
            self._stop_if_hitting_something(point)
        drawings = max(int(np.linalg.norm(end[:3] - start[:3]) / CUP_TRAVEL_PER_DRAWING), 1)
        for fraction in np.linspace(0, 1, drawings + 1)[1:]:
            self.q = self._joint_angles_for(start + fraction * (end - start))
            self._stop_if_arm_crosses_an_obstacle(self.q)
            self.table.view.draw_robot(self.q, self._held_block_corners(self.q))
        self.pose = end
        self._grip_if_pressing_on_a_block()

    def read_pose(self):
        return self.pose.copy()

    def set_vacuum(self, on):
        self.vacuum_on = on
        if on:
            self._grip_if_pressing_on_a_block()
        elif self.held_block_angle is not None:
            self._put_down_block()
            self.table.view.draw_table()
            self.table.view.draw_robot(self.q, self._held_block_corners(self.q))

    def is_holding_block(self):
        return self.held_block_angle is not None

    @staticmethod
    def _cup_down_pose_at(q_deg):
        return trajectory.cup_down_pose(*robot_model.flange_position(q_deg))

    def _held_block_corners(self, q_deg):
        if self.held_block_angle is None:
            return None
        cup_x, cup_y, _ = robot_model.arm_points(q_deg)[6]
        return square_corners(cup_x, cup_y, self.held_block_angle)

    def _joint_angles_for(self, pose):
        q, reasons = robot_model.find_safe_joint_angles(*pose[:3], q_seed=self.q)
        if q is None:
            raise RuntimeError(f"Virtual robot can't reach {np.round(pose[:3])}: " + ", ".join(reasons))
        return q

    def _move_through_joint_angles(self, q_path):
        for number, q in enumerate(q_path):
            cup_tip = robot_model.arm_points(q)[6]
            self._stop_if_hitting_something(cup_tip + [0, 0, settings.TOOL_LENGTH])
            self._stop_if_arm_crosses_an_obstacle(q)
            if number % 5 == 0 or number == len(q_path) - 1:
                self.table.view.draw_robot(q, self._held_block_corners(q))
        self.q = np.array(q_path[-1], dtype=float)

    def _stop_if_hitting_something(self, point):
        x, y, flange_z = point[:3]
        cup_tip_z = flange_z - settings.TOOL_LENGTH
        holding = self.held_block_angle is not None
        lowest_z = cup_tip_z - (settings.BLOCK_HEIGHT - settings.PRESS_DEPTH) if holding else cup_tip_z
        carried_block_reach = settings.CARRIED_BLOCK_RADIUS if holding else 0
        where = f"at ({x:.0f}, {y:.0f}, {flange_z:.0f}) mm"
        if lowest_z < settings.TABLE_Z - 0.5:
            raise RuntimeError(f"Virtual robot crashed into the table {where}")
        tower = self.table.tower_under(x, y, reach=settings.BLOCK_WIDTH / 2 + carried_block_reach)
        if tower and lowest_z < tower.top_z() - settings.PRESS_DEPTH - 0.5:
            raise RuntimeError(f"Virtual robot crashed into the tower at ({tower.x:.0f}, {tower.y:.0f}) {where}")

    def _stop_if_arm_crosses_an_obstacle(self, q_deg):
        if not trajectory.arm_is_clear_of_obstacles(trajectory.arm_points_from_above(q_deg), self.table.obstacles,
                                                    margin=0):
            raise RuntimeError(f"Virtual robot's arm hit an obstacle, with the cup at "
                               f"{np.round(robot_model.arm_points(q_deg)[6])} mm")

    def _grip_if_pressing_on_a_block(self):
        if not self.vacuum_on or self.held_block_angle is not None:
            return
        x, y, flange_z = self.pose[:3]
        cup_tip_z = flange_z - settings.TOOL_LENGTH
        tower = self.table.tower_under(x, y)
        if tower is None or abs(cup_tip_z - (tower.top_z() - settings.PRESS_DEPTH)) > 1:
            return
        if self.grips_to_fail:
            self.grips_to_fail -= 1
            return
        tower.blocks -= 1
        if tower.blocks == 0:
            self.table.towers.remove(tower)
        self.held_block_angle = tower.angle
        self.rz_when_gripped = self.pose[5]
        self.table.view.draw_table()
        self.table.view.draw_robot(self.q, self._held_block_corners(self.q))

    def _put_down_block(self):
        x, y = self.pose[:2]
        # The same turning convention as block_alignment: the block turns with the cup's Rz
        angle = self.held_block_angle + self.pose[5] - self.rz_when_gripped
        tower = self.table.tower_under(x, y)
        if tower:
            tower.blocks += 1
            tower.angle = angle
        else:
            self.table.towers.append(Tower(x, y, 1, angle))
        self.held_block_angle = None
