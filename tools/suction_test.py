"""Turn the suction cup on for a number of seconds, then off again (the robot does not move).

Both tool inputs are printed with the vacuum off and on. Run it once with a block held against
the cup and once without: the input that only reads 1 with the block is the vacuum sensor,
and goes in VACUUM_SENSOR_TOOL_INPUT in settings.py.

Run:  py suction_test.py 3
"""
import argparse
import sys
import time
from pathlib import Path

from DobotTCP import Dobot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pick_and_place"))
import settings  # noqa: E402


def print_tool_inputs(robot, label):
    readings = [robot.ToolDI(index)[1].strip("{} ") for index in (1, 2)]
    print(f"{label}: tool DI_1 = {readings[0]}, DI_2 = {readings[1]} "
          f"(the program reads DI_{settings.VACUUM_SENSOR_TOOL_INPUT})")


def main():
    parser = argparse.ArgumentParser(description="Turn the suction cup on for some seconds.")
    parser.add_argument("seconds", type=float, help="how long the vacuum stays on")
    seconds = parser.parse_args().seconds

    robot = Dobot(ip=settings.ROBOT_IP, port=settings.DASHBOARD_PORT)
    robot.Connect()
    if robot.connection is None:
        sys.exit("Could not connect to the robot")
    robot.connection.settimeout(10)

    print_tool_inputs(robot, "Vacuum OFF")
    print(f"Vacuum ON (tool output {settings.VACUUM_TOOL_OUTPUT}) for {seconds:g} s")
    robot.ToolDOInstant(settings.VACUUM_TOOL_OUTPUT, 1)
    try:
        time.sleep(min(seconds, settings.GRIP_TIME))
        print_tool_inputs(robot, "Vacuum ON ")
        time.sleep(max(seconds - settings.GRIP_TIME, 0))
    finally:
        robot.ToolDOInstant(settings.VACUUM_TOOL_OUTPUT, 0)
        print("Vacuum OFF")


if __name__ == "__main__":
    main()
