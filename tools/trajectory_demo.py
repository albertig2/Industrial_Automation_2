"""Part 2 on its own: move the cup from a start point to a goal point along a safe path.

The robot goes from the rest pose to the start with a joint move, then up, across and down
to the goal in straight lines. The whole path is checked and shown before anything moves,
and the robot only moves after you answer y.

Run:  py trajectory_demo.py --goal -100 300 120
      py trajectory_demo.py --start 0 250 170 --goal -100 300 120

Positions are flange positions in mm (the cup is TOOL_LENGTH below). The start defaults to
the point above the stack.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pick_and_place"))
import robot_interface  # noqa: E402
import robot_model      # noqa: E402
import settings         # noqa: E402
import trajectory       # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Safe trajectory from a start point to a goal point.")
    parser.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        default=[*settings.STACK_POSITION_XY, settings.TRAVEL_Z])
    parser.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "Z"), required=True)
    arguments = parser.parse_args()

    start = trajectory.cup_down_pose(*arguments.start)
    goal = trajectory.cup_down_pose(*arguments.goal)
    q_start, reasons = robot_model.find_safe_joint_angles(*arguments.start)
    if q_start is None:
        sys.exit("The start is not safe: " + ", ".join(reasons))
    path = trajectory.plan_path(start, goal)
    try:
        trajectory.check_joint_move_is_safe(trajectory.plan_joint_move(settings.REST_JOINT_ANGLES, q_start))
        trajectory.check_path_is_safe(path, q_start)
    except trajectory.UnsafePathError as problem:
        sys.exit(f"Unsafe, nothing moved: {problem}")
    print(f"Path: {len(path) - 1} straight moves, every point checked safe")
    trajectory.plot_planned_paths([path], [])
    plt.show()

    if not robot_interface.ask_yes_no("Clear the table, emergency stop at hand. Move?"):
        sys.exit("Nothing moved.")
    robot = robot_interface.RealRobot()
    robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)
    robot.move_to_pose(start)

    trajectory.follow_path(path, robot)
    print("At the goal:", robot.read_pose().round(1))


if __name__ == "__main__":
    main()
