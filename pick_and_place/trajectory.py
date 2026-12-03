"""Trajectory planning, collision checking and path following (Part 2).

A pose is [x, y, z, rx, ry, rz] of the flange (mm and degrees).
A path is a short list of waypoints joined by straight lines: up, across, down.

The robot moves along each straight line with its own MovL command. The Magician E6
firmware has no ServoP / ServoJ (tested with archive/scratch_scripts/probe_servo_commands.py), so a
point-by-point streaming loop is not possible; the robot's controller interpolates
each line, and we plan and check the lines before anything moves.
"""
import matplotlib.pyplot as plt
import numpy as np
import roboticstoolbox as rtb

import robot_model
import settings

CHECK_STEP = 2          # mm between the points checked along a straight line
MAX_JOINT_STEP = 10     # degrees between two checked points; a bigger jump means the arm would flip
ARC_STEP = 10           # degrees of turn about the base per straight line of the move across


class UnsafePathError(ValueError):
    pass


# ---------- planning ----------

def cup_down_pose(x, y, z, rz=0):
    """Flange pose with the suction cup pointing straight down, turned rz degrees about Z."""
    rx, ry, _ = settings.CUP_POINTING_DOWN
    return np.array([x, y, z, rx, ry, rz], dtype=float)


def plan_path(start_pose, goal_pose):
    """Waypoints: straight up to TRAVEL_Z, across at TRAVEL_Z, straight down to the goal.

    Going up and down vertically keeps the cup (and a carried block) away from
    the other blocks and the stack. The move across swings around the base
    (move_across), so it never passes closer to the base than its two ends.
    Rz turns during the sideways part only.
    """
    start_pose, goal_pose = np.asarray(start_pose, float), np.asarray(goal_pose, float)
    above_start = start_pose.copy()
    above_start[2] = settings.TRAVEL_Z
    above_goal = goal_pose.copy()
    above_goal[2] = settings.TRAVEL_Z

    waypoints = [start_pose]
    for pose in [*move_across(above_start, above_goal), goal_pose]:
        if not np.allclose(pose, waypoints[-1]):        # skip moves of zero length
            waypoints.append(pose)
    return np.array(waypoints)


def move_across(start_pose, end_pose):
    """Poses for the move across: the angle about the base axis and the distance from it
    change evenly from start to end, the shorter way round, like turning J1. One straight
    line (MovL) per ARC_STEP degrees of turn."""
    (xa, ya), (xb, yb) = start_pose[:2], end_pose[:2]
    angle_a = np.arctan2(ya, xa)
    turn = (np.arctan2(yb, xb) - angle_a + np.pi) % (2 * np.pi) - np.pi
    lines = max(int(np.ceil(abs(np.degrees(turn)) / ARC_STEP)), 1)
    s = np.linspace(0, 1, lines + 1)[:, None]
    poses = start_pose + s * (end_pose - start_pose)    # height and orientation change evenly
    radius = np.hypot(xa, ya) + s[:, 0] * (np.hypot(xb, yb) - np.hypot(xa, ya))
    angle = angle_a + s[:, 0] * turn
    poses[:, 0], poses[:, 1] = radius * np.cos(angle), radius * np.sin(angle)
    return list(poses)


def points_along_path(waypoints):
    """Poses every CHECK_STEP mm along the straight lines between the waypoints."""
    points = [waypoints[0]]
    for start, end in zip(waypoints[:-1], waypoints[1:]):
        length = np.linalg.norm(end[:3] - start[:3])
        steps = max(int(np.ceil(length / CHECK_STEP)), 1)
        for s in np.linspace(0, 1, steps + 1)[1:]:
            points.append(start + s * (end - start))
    return np.array(points)


def plan_joint_move(q_start, q_goal):
    """Joint angles in a straight line in joint space, like the robot's MovJ (used to check it)."""
    return rtb.jtraj(np.asarray(q_start, float), np.asarray(q_goal, float), 50).q


# ---------- collision checking ----------

def check_path_is_safe(waypoints, q_start):
    """Find safe joint angles for every point along the path, before anything moves.

    q_start is the arm configuration at the start of the path; each solution seeds
    the next one so the whole path stays in one configuration, as the robot's MovL does.
    Returns the joint angles at the end of the path; raises UnsafePathError on the first bad point.
    """
    q_previous = np.asarray(q_start, float)
    for x, y, z, *_ in points_along_path(waypoints):
        where = f"path point ({x:.0f}, {y:.0f}, {z:.0f}) mm: "
        q, reasons = robot_model.find_safe_joint_angles(x, y, z, q_seed=q_previous)
        if q is None:
            raise UnsafePathError(where + ", ".join(reasons))
        if np.abs(q[:5] - q_previous[:5]).max() > MAX_JOINT_STEP:   # joint 6 only spins the cup
            raise UnsafePathError(where + "the arm would have to flip to another configuration")
        q_previous = q
    return q_previous


def check_joint_move_is_safe(q_path):
    for q in q_path:
        reasons = robot_model.broken_safety_rules(q)
        if reasons:
            raise UnsafePathError(f"joint move through {np.round(q, 0)}: " + ", ".join(reasons))


# ---------- following a path ----------

def follow_path(waypoints, robot):
    """Move along the straight lines between the waypoints (MovL), and check after
    each line that the robot really arrived."""
    for waypoint in waypoints[1:]:
        robot.move_in_straight_line(waypoint)          # waits until the robot has arrived
        measured = robot.read_pose()
        miss = np.linalg.norm(measured[:3] - waypoint[:3])
        if miss > settings.MAX_ARRIVAL_ERROR:
            raise RuntimeError(f"robot is {miss:.1f} mm from waypoint {np.round(waypoint[:3], 1)} "
                               f"(measured {np.round(measured[:3], 1)}): stopped the task")


# ---------- plot ----------

def plot_planned_paths(paths, block_positions):
    """Every planned cup path in 3D and seen from above, with the blocks, the stack
    and the keep-out circle around the base."""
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
