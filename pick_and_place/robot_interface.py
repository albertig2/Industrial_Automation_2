"""The two robots the program can drive: the real Dobot E6, or a fake one for simulation.

Both have the same methods, so the rest of the program does not care which one it gets:
    move_to_joint_angles(q)      joint move (MovJ) to joint angles
    move_to_pose(pose)           joint move (MovJ) to a flange pose
    move_in_straight_line(pose)  straight-line move (MovL) to a flange pose
    read_pose()                  measured flange pose [x, y, z, rx, ry, rz]
    set_vacuum(on)               suction cup on or off
Every move waits until the robot has arrived.
"""
import numpy as np

import robot_model
import settings


class RealRobot:
    """The Dobot E6 over TCP/IP (DobotTCP library), all through the dashboard port.

    DobotTCP waits after every MovJ / MovL until the robot is idle again, so each
    move method returns when the robot has arrived. The measured pose comes from
    GetPose, which always answers with the current pose (the feedback port 30004
    streams packets, and after a pause the first packets read are old)."""

    def __init__(self):
        from DobotTCP import Dobot                # imported here so simulation works without a robot

        self.dobot = Dobot(ip=settings.ROBOT_IP, port=settings.DASHBOARD_PORT)
        self.dobot.Connect()
        if self.dobot.connection is None:
            raise ConnectionError(f"Could not connect to the robot at {settings.ROBOT_IP}")
        self.dobot.connection.settimeout(10)      # error instead of hanging if the robot does not answer
        self.dobot.debugLevel = 0                 # the program prints its own steps
        self._stop_if_not_in_tcp_mode()
        self.dobot.ClearError()
        self.dobot.EnableRobot()
        self.dobot.SpeedFactor(settings.ROBOT_SPEED_PERCENT)

    def move_to_joint_angles(self, q_deg):
        joints = ",".join(f"{angle:.3f}" for angle in q_deg)
        self.dobot.MovJ(f"joint={{{joints}}}")

    def move_to_pose(self, pose):
        self.dobot.MovJ(f"pose={{{self._pose_text(pose)}}}")    # the robot finds the joint angles

    def move_in_straight_line(self, pose):
        self.dobot.MovL(f"pose={{{self._pose_text(pose)}}}")

    def read_pose(self):
        error, values, command = self.dobot.GetPose()   # values = "x,y,z,rx,ry,rz"
        return np.array(values.split(","), dtype=float)

    def set_vacuum(self, on):
        self.dobot.ToolDOInstant(settings.VACUUM_TOOL_OUTPUT, 1 if on else 0)

    def _stop_if_not_in_tcp_mode(self):
        """DobotStudio Pro can switch the robot out of TCP/IP mode. The robot then answers
        every command with 'Control Mode Is Not Tcp', without the ';' that DobotTCP waits
        for, so DobotTCP would only report a time-out. Ask once and explain instead."""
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


class FakeRobot:
    """Stand-in for the robot: every move arrives exactly where it was sent."""

    def __init__(self):
        self.pose = np.zeros(6)

    def move_to_joint_angles(self, q_deg):
        self.pose[:3] = robot_model.flange_position(q_deg)
        self.pose[3:] = settings.CUP_POINTING_DOWN

    def move_to_pose(self, pose):
        self.pose = np.array(pose, dtype=float)

    def move_in_straight_line(self, pose):
        self.pose = np.array(pose, dtype=float)

    def read_pose(self):
        return self.pose.copy()

    def set_vacuum(self, on):
        print(f"  (simulation) vacuum {'ON' if on else 'OFF'}")
