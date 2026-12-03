"""Print where the robot is, as the robot reports it and as our model computes it.

Read-only: the robot is not enabled and does not move.
Use it to compare the model with the real robot (lab checklist item 1):
the flange position from GetPose and from the model should agree.

Run:  py read_robot_state.py
"""
import re
import sys
from pathlib import Path

import numpy as np
from DobotTCP import Dobot, Feedback

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pick_and_place"))
import robot_model  # noqa: E402
import settings     # noqa: E402


def numbers_in(text):
    return [float(n) for n in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", str(text))]


def main():
    robot = Dobot(ip=settings.ROBOT_IP, port=settings.DASHBOARD_PORT)
    robot.debugLevel = 0
    robot.Connect()
    if robot.connection is None:
        sys.exit("Could not connect to the robot")
    robot.connection.settimeout(10)

    joint_angles = numbers_in(robot.GetAngle()[1])
    pose = numbers_in(robot.GetPose()[1])
    feedback = Feedback(robot, port=settings.FEEDBACK_PORT)
    feedback.Connect()
    feedback.Get()

    print("Joint angles  (GetAngle)                  :", np.round(joint_angles, 1))
    print("Flange pose   (GetPose)                   :", np.round(pose, 1))
    print("Feedback      ToolVectorActual            :", np.round(feedback.data["ToolVectorActual"], 1))
    print("Feedback      QActual (joint angles)      :", np.round(feedback.data["QActual"], 1))
    print("Feedback      RobotMode, tool, user frame :", feedback.data["RobotMode"],
          feedback.data.get("ToolCoordinateSystem"), feedback.data.get("UserCoordinateSystem"))
    print("Model         flange position from angles :", np.round(robot_model.flange_position(joint_angles), 1))


if __name__ == "__main__":
    main()
