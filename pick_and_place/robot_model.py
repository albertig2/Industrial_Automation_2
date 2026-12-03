"""Model of the Dobot Magician E6 (Peter Corke's Robotics Toolbox) and the safety rules.

Python version of matlab/model.m and matlab/limites_seguros.m.
The toolbox works in radians; every function here takes and returns degrees, like the robot.
"""
import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3

import settings

L1, L2, L3, L4, L5, L6 = 167, 86, 189, 160, 101, 65     # link lengths (mm)
SHOULDER = np.array([0, 0, L1])


def build_robot_model():
    """The E6 as a modified-DH robot, with the suction cup as its tool."""
    h = np.pi / 2
    links = [
        rtb.RevoluteMDH(d=L1, a=0,  alpha=0,  offset=0,  qlim=np.radians([-360, 360])),
        rtb.RevoluteMDH(d=L2, a=0,  alpha=h,  offset=h,  qlim=np.radians([-135, 135])),
        rtb.RevoluteMDH(d=0,  a=L3, alpha=0,  offset=0,  qlim=np.radians([-154, 154])),
        rtb.RevoluteMDH(d=0,  a=L4, alpha=0,  offset=-h, qlim=np.radians([-160, 160])),
        rtb.RevoluteMDH(d=L5, a=0,  alpha=-h, offset=0,  qlim=np.radians([-173, 173])),
        rtb.RevoluteMDH(d=L6, a=0,  alpha=h,  offset=0,  qlim=np.radians([-360, 360])),
    ]
    return rtb.DHRobot(links, name="Dobot E6", tool=SE3.Tz(settings.TOOL_LENGTH))


ROBOT = build_robot_model()


def arm_points(q_deg):
    """7x3 array: the origins of joint frames 1-6 and the cup tip (mm)."""
    frames = ROBOT.fkine_all(np.radians(q_deg))     # base frame + one frame per joint
    joints = np.array([T.t for T in frames])[1:7]
    cup_tip = ROBOT.fkine(np.radians(q_deg)).t      # includes the tool
    return np.vstack([joints, cup_tip])


def flange_position(q_deg):
    """Flange position (mm) for joint angles q, as the robot reports it with tool 0."""
    return arm_points(q_deg)[5]


def broken_safety_rules(q_deg):
    """List of the safety rules a pose breaks. An empty list means the pose is safe."""
    q_deg = np.asarray(q_deg, dtype=float)
    points = arm_points(q_deg)
    joints_and_link_middles = np.vstack([points[:6], (points[:-1] + points[1:]) / 2])
    wrist = points[4]
    flange_and_cup = points[5:]
    cup_tip = points[6]
    low, high = np.array(settings.SAFE_JOINT_LIMITS).T

    broken = []
    if np.any(q_deg < low) or np.any(q_deg > high):
        broken.append("joint limit")
    if np.any(joints_and_link_middles[:, 2] < settings.TABLE_Z + settings.ARM_CLEARANCE):
        broken.append("arm too close to the mat")
    if cup_tip[2] < settings.TABLE_Z + settings.CUP_CLEARANCE:
        broken.append("cup inside the mat")
    if cup_tip[2] > settings.MAX_CUP_HEIGHT:
        broken.append("cup too high")
    if (np.hypot(wrist[0], wrist[1]) < settings.MIN_RADIUS
            or np.any(np.hypot(flange_and_cup[:, 0], flange_and_cup[:, 1]) < settings.MIN_CUP_RADIUS)):
        broken.append("too close to the base")
    if np.linalg.norm(cup_tip - SHOULDER) > settings.MAX_REACH:
        broken.append("out of reach")
    return broken


def find_safe_joint_angles(x, y, z, q_seed=None, attempts=30):
    """Joint angles (degrees) that put the flange at (x, y, z) with the cup pointing down.

    Inverse kinematics is tried from q_seed first (keeps the arm in the same
    configuration along a path), then from random starts.
    Returns (q, []) when a safe solution is found, otherwise (None, reasons).
    """
    cup_tip_target = SE3(x, y, z - settings.TOOL_LENGTH) * SE3.Rx(np.pi)   # tool z-axis pointing down
    ignore_turn_about_z = [1, 1, 1, 1, 1, 0]
    random = np.random.default_rng(0)
    reasons = ["no joint angles reach it with the cup pointing down"]
    for attempt in range(attempts):
        if attempt == 0 and q_seed is not None:
            # from the seed only, with time to converge: the solver's own random restarts
            # can land in the mirrored arm configuration, which a path check reports as a flip
            solution = ROBOT.ikine_LM(cup_tip_target, q0=np.radians(q_seed), mask=ignore_turn_about_z,
                                      joint_limits=True, ilimit=300, slimit=1)
        else:
            solution = ROBOT.ikine_LM(cup_tip_target, q0=random.uniform(-np.pi, np.pi, 6),
                                      mask=ignore_turn_about_z, joint_limits=True)
        if not solution.success:
            continue
        q = (np.degrees(solution.q) + 180) % 360 - 180          # wrap to [-180, 180)
        if q_seed is not None:
            # J1 can turn ±360: take the J1 angle nearest the seed, so a path that crosses
            # ±180 keeps turning the same way instead of looking like a 360 degree flip
            q[0] = q_seed[0] + (q[0] - q_seed[0] + 180) % 360 - 180
        reasons = broken_safety_rules(q)
        if not reasons:
            return q, []
    return None, reasons
