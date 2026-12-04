"""Trajectory planning, collision checking and path following (Part 2).

The E6 firmware has no ServoP or ServoJ (see archive/scratch_scripts/probe_servo_commands.py),
so we can't stream points to it. Each straight line of a path is one MovL instead, and every
line is planned and checked before the robot moves.

Obstacles are circles (x, y, radius) in mm. Their height is unknown, so they count as infinitely
tall: seen from above, no part of the arm may cross one. The move across bends around them, and
is a straight line otherwise.
"""
import math

import matplotlib.pyplot as plt
import numpy as np
import roboticstoolbox as rtb

import robot_model
import settings

CHECK_SPACING = 2
MAX_JOINT_JUMP = 10
PLANNING_AREA_X = (-520, 320)
PLANNING_AREA_Y = (-200, 620)


class UnsafePathError(ValueError):
    pass


def cup_down_pose(x, y, z, rz=0):
    rx, ry, _ = settings.CUP_POINTING_DOWN
    return np.array([x, y, z, rx, ry, rz], dtype=float)


def plan_path(start_pose, goal_pose, obstacles=()):
    """Straight up to TRAVEL_Z, across, and straight down, so the cup never slides into other blocks."""
    start_pose, goal_pose = np.asarray(start_pose, float), np.asarray(goal_pose, float)
    above_start = start_pose.copy()
    above_start[2] = settings.TRAVEL_Z
    above_goal = goal_pose.copy()
    above_goal[2] = settings.TRAVEL_Z
    around_obstacles = [cup_down_pose(x, y, settings.TRAVEL_Z, rz=goal_pose[5])
                        for x, y in route_across(above_start[:2], above_goal[:2], obstacles)[1:-1]]

    waypoints = [start_pose]
    for pose in [above_start, *around_obstacles, above_goal, goal_pose]:
        if not np.allclose(pose, waypoints[-1]):
            waypoints.append(pose)
    return np.array(waypoints)


def distance_to_segment(point, start, end):
    point, start, end = np.asarray(point, float), np.asarray(start, float), np.asarray(end, float)
    along = end - start
    fraction = np.clip(np.dot(point - start, along) / max(np.dot(along, along), 1e-9), 0, 1)
    return np.linalg.norm(point - (start + fraction * along))


def arm_is_clear_of_obstacles(arm_xy, obstacles, margin=settings.OBSTACLE_MARGIN):
    """arm_xy is the arm seen from above, as the points from the base to the cup."""
    for obstacle_x, obstacle_y, radius in obstacles:
        for start, end in zip(arm_xy[:-1], arm_xy[1:]):
            if distance_to_segment((obstacle_x, obstacle_y), start, end) < radius + settings.ARM_HALF_WIDTH + margin:
                return False
    return True


def arm_points_from_above(q_deg):
    return np.vstack([[0, 0], robot_model.arm_points(q_deg)[:, :2]])


def arm_seen_from_above(cup_x, cup_y):
    """Base, shoulder and cup, with the cup pointing down, worked out without the joint angles.
    The arm's vertical plane touches a circle of radius L2 around the base axis, at the shoulder,
    which is on the clockwise side in the arm's usual configuration. Only the planner uses this;
    the path checks use the real joint positions."""
    distance = math.hypot(cup_x, cup_y)
    along = np.array([cup_x, cup_y]) / distance
    clockwise = np.array([along[1], -along[0]])
    shoulder_along = robot_model.L2 ** 2 / distance
    shoulder_sideways = math.sqrt(robot_model.L2 ** 2 - shoulder_along ** 2)
    shoulder = shoulder_along * along + shoulder_sideways * clockwise
    return [(0, 0), tuple(shoulder), (cup_x, cup_y)]


def cup_position_is_clear(x, y, obstacles, margin=settings.OBSTACLE_MARGIN):
    """True if the whole arm, reaching for the cup at (x, y), keeps clear of the obstacles."""
    return arm_is_clear_of_obstacles(arm_seen_from_above(x, y), obstacles, margin)


def line_is_clear(start_xy, end_xy, obstacles, keep_away_from_base=False):
    steps = max(int(math.dist(start_xy, end_xy) / CHECK_SPACING), 1)
    for fraction in np.linspace(0, 1, steps + 1):
        x, y = np.asarray(start_xy) + fraction * (np.asarray(end_xy) - np.asarray(start_xy))
        if not cup_position_is_clear(x, y, obstacles):
            return False
        if keep_away_from_base and math.hypot(x, y) < settings.MIN_CUP_RADIUS:
            return False
    return True


def route_across(start_xy, goal_xy, obstacles):
    """The xy points of the move across at TRAVEL_Z: the straight line if it is clear, otherwise
    the shortest way around the obstacles, as few straight lines as possible."""
    for x, y in (start_xy, goal_xy):
        if not cup_position_is_clear(x, y, obstacles):
            raise UnsafePathError(f"the arm reaching ({x:.0f}, {y:.0f}) mm would cross an obstacle")
    if line_is_clear(start_xy, goal_xy, obstacles):
        return [tuple(start_xy), tuple(goal_xy)]
    return fewest_straight_lines(path_on_grid_around_obstacles(start_xy, goal_xy, obstacles), obstacles)


def path_on_grid_around_obstacles(start_xy, goal_xy, obstacles):
    """Shortest path between grid cells where the arm keeps clear of the obstacles, the cup keeps
    clear of the base, and the cup is within reach, found with the Robotics Toolbox's distance
    transform planner."""
    cell = settings.PLANNING_GRID_CELL
    xs = np.arange(PLANNING_AREA_X[0], PLANNING_AREA_X[1] + cell, cell)
    ys = np.arange(PLANNING_AREA_Y[0], PLANNING_AREA_Y[1] + cell, cell)
    x, y = np.meshgrid(xs, ys)
    cup_height_above_shoulder = settings.TRAVEL_Z - settings.TOOL_LENGTH - robot_model.SHOULDER[2]
    reach_at_travel_height = math.sqrt(settings.MAX_REACH_FROM_SHOULDER ** 2 - cup_height_above_shoulder ** 2)
    blocked = (np.hypot(x, y) < settings.MIN_CUP_RADIUS + cell) | (np.hypot(x, y) > reach_at_travel_height - cell)
    for row, column in zip(*np.nonzero(~blocked)):
        # One cell wider than needed, so the lines between neighbouring cells stay clear too
        if not cup_position_is_clear(x[row, column], y[row, column], obstacles, settings.OBSTACLE_MARGIN + cell):
            blocked[row, column] = True

    def grid_cell(point):
        return int(round((point[0] - xs[0]) / cell)), int(round((point[1] - ys[0]) / cell))

    start_cell, goal_cell = grid_cell(start_xy), grid_cell(goal_xy)
    blocked[start_cell[1], start_cell[0]] = blocked[goal_cell[1], goal_cell[0]] = False
    planner = rtb.DistanceTransformPlanner(blocked)
    planner.plan(goal=goal_cell)
    try:
        cells = planner.query(start=start_cell)
    except Exception:
        raise UnsafePathError(f"no way around the obstacles from ({start_xy[0]:.0f}, {start_xy[1]:.0f}) mm "
                             f"to ({goal_xy[0]:.0f}, {goal_xy[1]:.0f}) mm")
    return [tuple(start_xy), *[(xs[column], ys[row]) for column, row in cells[1:-1]], tuple(goal_xy)]


def fewest_straight_lines(points, obstacles):
    """From each kept point, jump to the farthest later point that can be reached in a clear straight line."""
    kept, current = [points[0]], 0
    while current < len(points) - 1:
        farthest = len(points) - 1
        while farthest > current + 1 and not line_is_clear(points[current], points[farthest], obstacles,
                                                           keep_away_from_base=True):
            farthest -= 1
        kept.append(points[farthest])
        current = farthest
    return kept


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


def check_path_is_safe(waypoints, q_start, obstacles=()):
    """Returns the joint angles at the end of the path. Each solution seeds the next, so the arm
    keeps one configuration along the path, as it does in a MovL."""
    q_previous = np.asarray(q_start, float)
    for x, y, z, *_ in points_along_path(waypoints):
        where = f"path point ({x:.0f}, {y:.0f}, {z:.0f}) mm: "
        q, reasons = robot_model.find_safe_joint_angles(x, y, z, q_seed=q_previous)
        if q is None:
            raise UnsafePathError(where + ", ".join(reasons))
        if not arm_is_clear_of_obstacles(arm_points_from_above(q), obstacles):
            raise UnsafePathError(where + "the arm would cross an obstacle")
        if np.abs(q[:5] - q_previous[:5]).max() > MAX_JOINT_JUMP:  # joint 6 only spins the cup
            raise UnsafePathError(where + "the arm would have to flip to another configuration")
        q_previous = q
    return q_previous


def check_joint_move_is_safe(q_path, obstacles=()):
    for q in q_path:
        reasons = robot_model.broken_safety_rules(q)
        if not arm_is_clear_of_obstacles(arm_points_from_above(q), obstacles):
            reasons.append("the arm would cross an obstacle")
        if reasons:
            angles = ", ".join(f"{angle:.0f}" for angle in q)
            raise UnsafePathError(f"on the way through joint angles ({angles}) degrees, " + ", ".join(reasons))


def follow_path(waypoints, robot):
    for waypoint in waypoints[1:]:
        robot.move_in_straight_line(waypoint)
        measured = robot.read_pose()
        miss = np.linalg.norm(measured[:3] - waypoint[:3])
        if miss > settings.MAX_ARRIVAL_ERROR:
            raise RuntimeError(f"robot is {miss:.1f} mm from waypoint {np.round(waypoint[:3], 1)} "
                               f"(measured {np.round(measured[:3], 1)}): stopped the task")


def show_planned_task(cup_paths, block_positions, left_out, obstacles):
    """Shows the planned cup path in 3D and from above, with the arm at rest, the blocks (red if left
    out), the stack, and each obstacle as a column with its safety margin. The robot doesn't wait for it."""
    figure = plt.figure("Planned path", figsize=(15, 7))
    figure.clear()
    view_3d = figure.add_subplot(1, 2, 1, projection="3d")
    top_view = figure.add_subplot(1, 2, 2)

    for label, points in cup_paths:
        # Dashed, as the way back to rest runs over the way out
        style = "--" if label == "back to rest" else "-"
        line, = view_3d.plot(*points.T, style, label=label, linewidth=2)
        top_view.plot(points[:, 0], points[:, 1], style, color=line.get_color(), linewidth=2)
    arm_at_rest = np.vstack([[0, 0, 0], robot_model.arm_points(settings.REST_JOINT_ANGLES)])
    view_3d.plot(*arm_at_rest.T, "o-", color="black", linewidth=3, label="arm at rest")
    top_view.plot(arm_at_rest[:, 0], arm_at_rest[:, 1], "o-", color="black", linewidth=3)

    for number, (x, y) in enumerate(block_positions, start=1):
        colour = "red" if number in left_out else "green"
        view_3d.scatter(x, y, settings.TABLE_Z + settings.BLOCK_HEIGHT, color=colour, marker="s", s=60)
        view_3d.text(x, y, settings.TABLE_Z + settings.BLOCK_HEIGHT + 15, f"block {number}", color=colour)
        top_view.plot(x, y, "s", color=colour, markersize=9)
        top_view.annotate(f"block {number}", (x, y), textcoords="offset points", xytext=(8, 8), color=colour)
    view_3d.scatter(*settings.STACK_POSITION_XY, settings.TABLE_Z, color="blue", marker="x", s=80, label="stack")
    top_view.plot(*settings.STACK_POSITION_XY, "bx", markersize=12, markeredgewidth=2)

    # The obstacles count as reaching up forever, so they are drawn up past the travel height
    angle = np.linspace(0, 2 * math.pi, 48)
    for x, y, radius in obstacles:
        around, height = np.meshgrid(angle, [settings.TABLE_Z, settings.TRAVEL_Z])
        view_3d.plot_surface(x + radius * np.cos(around), y + radius * np.sin(around), height,
                             color="firebrick", alpha=0.35)
        margin = radius + settings.OBSTACLE_MARGIN
        view_3d.plot(x + margin * np.cos(angle), y + margin * np.sin(angle), settings.TABLE_Z,
                     color="firebrick", linestyle="--")
        top_view.add_patch(plt.Circle((x, y), radius, color="firebrick", alpha=0.6))
        top_view.add_patch(plt.Circle((x, y), margin, fill=False, color="firebrick", linestyle="--"))
    top_view.add_patch(plt.Circle((0, 0), settings.MIN_CUP_RADIUS, color="grey", alpha=0.2))
    top_view.plot(0, 0, "k^", markersize=10)

    view_3d.set_xlabel("X (mm)"); view_3d.set_ylabel("Y (mm)"); view_3d.set_zlabel("Z (mm)")
    view_3d.set_aspect("equal")
    view_3d.legend(fontsize=8, loc="upper left")
    view_3d.set_title("Planned path of the cup (every point checked safe)")
    top_view.set_xlabel("X (mm)"); top_view.set_ylabel("Y (mm)")
    top_view.set_aspect("equal"); top_view.grid(True)
    top_view.set_title(f"Seen from above (dashed: the {settings.OBSTACLE_MARGIN:g} mm safety margin, "
                       "grey: too close to the base)")
    figure.tight_layout()
    plt.show(block=False)
    plt.pause(0.5)


def keep_plot_windows_open():
    """Waits until the plot windows are closed, so they can still be turned and zoomed after the run."""
    plt.ioff()
    plt.show()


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
