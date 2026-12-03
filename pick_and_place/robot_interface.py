"""The only module that sends commands to the Dobot E6. Every move waits until the robot has arrived."""
import sys

import numpy as np
from DobotTCP import Dobot

import settings


def connect_to_robot():
    if not ask_yes_no("The robot will move to its rest pose. Is the area clear?"):
        sys.exit("Nothing moved.")
    return RealRobot()


def ask_yes_no(question):
    return input(f"{question} [y/N] ").strip().lower() == "y"


class RealRobot:
    """The pose is read with GetPose rather than the feedback port, because after a pause
    the feedback port first hands over old packets."""

    def __init__(self):
        self.dobot = Dobot(ip=settings.ROBOT_IP, port=settings.DASHBOARD_PORT)
        self.dobot.Connect()
        if self.dobot.connection is None:
            raise ConnectionError(f"Could not connect to the robot at {settings.ROBOT_IP}")
        self.dobot.connection.settimeout(10)
        self.dobot.debugLevel = 0
        self._stop_if_not_in_tcp_mode()
        self.dobot.ClearError()
        self.dobot.EnableRobot()
        self.dobot.SpeedFactor(settings.ROBOT_SPEED_PERCENT)

    def move_to_joint_angles(self, q_deg):
        joints = ",".join(f"{angle:.3f}" for angle in q_deg)
        self.dobot.MovJ(f"joint={{{joints}}}")

    def move_to_pose(self, pose):
        self.dobot.MovJ(f"pose={{{self._pose_text(pose)}}}")

    def move_in_straight_line(self, pose):
        self.dobot.MovL(f"pose={{{self._pose_text(pose)}}}")

    def read_pose(self):
        error, values, command = self.dobot.GetPose()
        return np.array(values.split(","), dtype=float)

    def set_vacuum(self, on):
        self.dobot.ToolDOInstant(settings.VACUUM_TOOL_OUTPUT, 1 if on else 0)

    def is_holding_block(self):
        """The vacuum sensor only reads 1 when the cup is sealed on a block."""
        error, value, command = self.dobot.ToolDI(settings.VACUUM_SENSOR_TOOL_INPUT)
        return value.strip("{} ") == "1"

    def _stop_if_not_in_tcp_mode(self):
        """DobotStudio Pro can switch the robot out of TCP/IP mode. The reply then lacks the ';'
        DobotTCP waits for, which would only show up as a time-out."""
        self.dobot.connection.sendall(b"RobotMode()\n")
        answer = ""
        while not answer.rstrip().endswith(";") and "Not Tcp" not in answer:
            answer += self.dobot.connection.recv(1024).decode(errors="ignore")
        if "Not Tcp" in answer:
            raise ConnectionError("The robot is not in TCP/IP mode. In DobotStudio Pro: "
                                  "Switch mode -> TCP -> Confirm, then run again.")

    @staticmethod
    def _pose_text(pose):
        return ",".join(f"{value:.3f}" for value in pose)
