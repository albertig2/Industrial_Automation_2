"""Trajectory planning, collision checking and path following (Part 2).

The E6 firmware has no ServoP or ServoJ (see archive/scratch_scripts/probe_servo_commands.py),
so we can't stream points to it. Each straight line of a path is one MovL instead, and every
line is planned and checked before the robot moves.
"""
import matplotlib.pyplot as plt
import numpy as np
import roboticstoolbox as rtb

import robot_model
import settings

CHECK_SPACING = 2
MAX_JOINT_JUMP = 10


class UnsafePathError(ValueError):
    pass


def cup_down_pose(x, y, z, rz=0):
    rx, ry, _ = settings.CUP_POINTING_DOWN
    return np.array([x, y, z, rx, ry, rz], dtype=float)


def plan_path(start_pose, goal_pose):
    """Straight up to TRAVEL_Z, straight across, and straight down, so the cup never slides into other blocks."""
    start_pose, goal_pose = np.asarray(start_pose, float), np.asarray(goal_pose, float)
    above_start = start_pose.copy()
    above_start[2] = settings.TRAVEL_Z
    above_goal = goal_pose.copy()
    above_goal[2] = settings.TRAVEL_Z

    waypoints = [start_pose]
    for pose in [above_start, above_goal, goal_pose]:
        if not np.allclose(pose, waypoints[-1]):
            waypoints.append(pose)
    return np.array(waypoints)


def points_along_path(waypoints):
    points = [waypoints[0]]
    for start, end in zip(waypoints[:-1], waypoints[1:]):
        length = np.linalg.norm(end[:3] - start[:3])
        steps = max(int(np.ceil(length / CHECK_SPACING)), 1)
        for fraction in np.linspace(0, 1, steps + 1)[1:]:
            points.append(start + fraction * (end - start))
    return np.array(points)


def plan_joint_move(q_start, q_goal):
    """The straight line in joint space that a MovJ follows."""
    return rtb.jtraj(np.asarray(q_start, float), np.asarray(q_goal, float), 50).q


def check_path_is_safe(waypoints, q_start):
    """Returns the joint angles at the end of the path. Each solution seeds the next, so the arm
    keeps one configuration along the path, as it does in a MovL."""
    q_previous = np.asarray(q_start, float)
    for x, y, z, *_ in points_along_path(waypoints):
        where = f"path point ({x:.0f}, {y:.0f}, {z:.0f}) mm: "
        q, reasons = robot_model.find_safe_joint_angles(x, y, z, q_seed=q_previous)
        if q is None:
            raise UnsafePathError(where + ", ".join(reasons))
        if np.abs(q[:5] - q_previous[:5]).max() > MAX_JOINT_JUMP:  # joint 6 only spins the cup
            raise UnsafePathError(where + "the arm would have to flip to another configuration")
        q_previous = q
    return q_previous


def check_joint_move_is_safe(q_path):
    for q in q_path:
        reasons = robot_model.broken_safety_rules(q)
        if reasons:
            raise UnsafePathError(f"joint move through {np.round(q, 0)}: " + ", ".join(reasons))


def follow_path(waypoints, robot):
    for waypoint in waypoints[1:]:
        robot.move_in_straight_line(waypoint)
        measured = robot.read_pose()
        miss = np.linalg.norm(measured[:3] - waypoint[:3])
        if miss > settings.MAX_ARRIVAL_ERROR:
            raise RuntimeError(f"robot is {miss:.1f} mm from waypoint {np.round(waypoint[:3], 1)} "
                               f"(measured {np.round(measured[:3], 1)}): stopped the task")


def plot_planned_paths(paths, block_positions):
    figure = plt.figure("Planned paths", figsize=(13, 6))
    view_3d = figure.add_subplot(1, 2, 1, projection="3d")
    top_view = figure.add_subplot(1, 2, 2)

    for number, waypoints in enumerate(paths, start=1):
        cup = waypoints[:, :3] - [0, 0, settings.TOOL_LENGTH]
        view_3d.plot(*cup.T, label=f"path {number}")
        top_view.plot(cup[:, 0], cup[:, 1])
    for x, y in block_positions:
        view_3d.scatter(x, y, settings.TABLE_Z + settings.BLOCK_HEIGHT, color="black", marker="s", s=40)
        top_view.plot(x, y, "ks", markersize=8)
    view_3d.scatter(*settings.STACK_POSITION_XY, settings.TABLE_Z, color="red", marker="x", s=80, label="stack")
    top_view.plot(*settings.STACK_POSITION_XY, "rx", markersize=12, markeredgewidth=2)

    top_view.add_patch(plt.Circle((0, 0), settings.MIN_CUP_RADIUS, color="red", alpha=0.2, label="base keep-out (cup)"))
    top_view.plot(0, 0, "k+", markersize=12)

    view_3d.set_xlabel("X (mm)"); view_3d.set_ylabel("Y (mm)"); view_3d.set_zlabel("Z (mm)")
    view_3d.set_aspect("equal")
    view_3d.legend(fontsize=8)
    view_3d.set_title("Cup tip paths (all points checked safe)")
    top_view.set_xlabel("X (mm)"); top_view.set_ylabel("Y (mm)")
    top_view.set_aspect("equal"); top_view.grid(True)
    top_view.legend(fontsize=8, loc="lower left")
    top_view.set_title("Seen from above")
    figure.tight_layout()
    return figure
