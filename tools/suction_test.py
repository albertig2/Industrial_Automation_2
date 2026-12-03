"""Turn the suction cup on for a number of seconds, then off again (the robot does not move).

Run:  py suction_test.py 3
"""
import argparse
import sys
import time
from pathlib import Path

from DobotTCP import Dobot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pick_and_place"))
import settings  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Turn the suction cup on for some seconds.")
    parser.add_argument("seconds", type=float, help="how long the vacuum stays on")
    seconds = parser.parse_args().seconds

    robot = Dobot(ip=settings.ROBOT_IP, port=settings.DASHBOARD_PORT)
    robot.Connect()
    if robot.connection is None:
        sys.exit("Could not connect to the robot")
    robot.connection.settimeout(10)

    print(f"Vacuum ON (tool output {settings.VACUUM_TOOL_OUTPUT}) for {seconds:g} s")
    robot.ToolDOInstant(settings.VACUUM_TOOL_OUTPUT, 1)
    try:
        time.sleep(seconds)
    finally:                                   # also switches off after Ctrl+C
        robot.ToolDOInstant(settings.VACUUM_TOOL_OUTPUT, 0)
        print("Vacuum OFF")


if __name__ == "__main__":
    main()
