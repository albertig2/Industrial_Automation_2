"""Find out which servo commands (ServoP / ServoJ) this robot's firmware accepts.

Every command is sent with the robot's CURRENT pose or joint angles as target, so the
robot should not move. After each command the pose is read again; if the robot moved
more than 1 mm it is stopped and the probe ends. Run it only with someone at the robot.

Run:  py probe_servo_commands.py
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
from DobotTCP import Dobot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pick_and_place"))
import settings  # noqa: E402

ROBOT_IDLE = 5


def numbers_in(text):
    return [float(n) for n in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", str(text))]


def main():
    robot = Dobot(ip=settings.ROBOT_IP, port=settings.DASHBOARD_PORT)
    robot.debugLevel = 0
    robot.SetRaiseOnError(False)              # we want to see every answer, also errors
    robot.Connect()
    if robot.connection is None:
        sys.exit("Could not connect to the robot")
    robot.connection.settimeout(10)

    mode = numbers_in(robot.RobotMode()[1])[0]
    if mode != ROBOT_IDLE:
        sys.exit(f"Robot mode is {mode:.0f}, not 5 (enabled and idle): enable it first, nothing was sent")

    pose = numbers_in(robot.GetPose()[1])
    joints = numbers_in(robot.GetAngle()[1])
    p = ",".join(f"{v:.4f}" for v in pose)
    j = ",".join(f"{v:.4f}" for v in joints)
    print("Current pose  :", np.round(pose, 2))
    print("Current joints:", np.round(joints, 2))

    tests = [
        f"ServoP({p})",
        f"ServoP({p},t=0.1)",
        f"ServoP({p},t=0.1,aheadtime=50,gain=500)",
        f"ServoJ({j})",
        f"ServoJ({j},t=0.1)",
        f"ServoJ({j},t=0.1,aheadtime=50,gain=500)",
    ]
    for command in tests:
        result = robot.SendCommand(command)
        time.sleep(0.5)
        moved = np.linalg.norm(np.array(numbers_in(robot.GetPose()[1])[:3]) - pose[:3])
        print(f"\n{command}\n  -> {result[0]}  {result[1]}   (moved {moved:.2f} mm)")
        if moved > 1.0:
            robot.Stop()
            sys.exit("The robot moved: stopped, probe ended.")

    print(f"\nRobot mode at the end: {numbers_in(robot.RobotMode()[1])[0]:.0f}")
    robot.Disconnect()


if __name__ == "__main__":
    main()
