"""Turn the suction cup vacuum on for a number of seconds, then off again.

Run:  py suction.py 3          (3 seconds; asked if not given)
      py suction.py 3 --base   use a base digital output instead of the tool output
      py suction.py 3 --index 2

The robot stays connected and enabled as it was: the script does not disable
or disconnect it at the end.
"""
import argparse
import time

from DobotTCP import Dobot

ROBOT_IP = "192.168.5.1"
PORT = 29999          # dashboard port
USE_TOOL_DO = True    # TUNE: True = output on the tool flange, False = output on the base
DO_INDEX = 1          # TUNE: number of the output the vacuum is connected to
BLOW_DO_INDEX = None  # TUNE: output of the blow-off valve (same tool/base side), None = no blowing


def set_vacuum(robot, on, use_tool, index):
    status = 1 if on else 0
    if use_tool:
        return robot.ToolDOInstant(index, status)
    return robot.DOInstant(index, status)


def main():
    parser = argparse.ArgumentParser(description="Turn the suction cup on for some seconds.")
    parser.add_argument("seconds", type=float, nargs="?", help="how long the vacuum stays on")
    parser.add_argument("--base", action="store_true", help="use a base output, not the tool output")
    parser.add_argument("--index", type=int, default=DO_INDEX, help=f"output number (default {DO_INDEX})")
    args = parser.parse_args()

    seconds = args.seconds
    while seconds is None or seconds <= 0:
        try:
            seconds = float(input("How many seconds should the vacuum be on? ").replace(",", "."))
        except ValueError:
            seconds = None
        if seconds is None or seconds <= 0:
            print("    Type a positive number, for example 3")
    use_tool = USE_TOOL_DO and not args.base
    where = "tool" if use_tool else "base"

    robot = Dobot(ip=ROBOT_IP, port=PORT)
    robot.Connect()
    if robot.connection is None:
        raise SystemExit("Could not connect to the robot")
    robot.connection.settimeout(10)  # error instead of hanging if the robot does not answer

    print(f"Vacuum ON ({where} output {args.index}) for {seconds:g} s")
    set_vacuum(robot, True, use_tool, args.index)
    try:
        time.sleep(seconds)
    finally:                         # also turns it off after Ctrl+C
        set_vacuum(robot, False, use_tool, args.index)
        print("Vacuum OFF")


if __name__ == "__main__":
    main()
