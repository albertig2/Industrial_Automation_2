"""Part 2 on its own: move the cup from a start point to a goal point along a safe path.

Plan:  rest pose -> joint move (MovJ) to the start -> straight-line moves (MovL):
       straight up to TRAVEL_Z -> across, swinging around the base -> straight down to the goal.
Every pose is checked with the robot model before anything moves.

Run:  py trajectory_demo.py --goal -100 300 120                        (simulation, fake robot)
      py trajectory_demo.py --start 0 250 170 --goal -100 300 120       (choose the start too)
      py trajectory_demo.py --goal -100 300 120 --robot                 (real robot)
Positions are the flange in mm (the cup is TOOL_LENGTH below it). The default start
is above the stack position.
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
    parser.add_argument("--robot", action="store_true", help="use the real robot (default: simulation)")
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

    if arguments.robot:
        if input("Clear the table, emergency stop at hand. Move? [y/N] ").strip().lower() != "y":
            sys.exit("Nothing moved.")
        robot = robot_interface.RealRobot()
    else:
        robot = robot_interface.FakeRobot()
    robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)
    robot.move_to_pose(start)

    trajectory.follow_path(path, robot)
    print("At the goal:", robot.read_pose().round(1))


if __name__ == "__main__":
    main()
