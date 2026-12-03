"""Part 2: move the suction cup from a start point to a goal point along a safe path,
with our own trajectory control loop (ServoP + measured position).

Plan:  rest pose -> start -> straight up to TRAVEL_Z -> across -> straight down -> goal
Each point of the path is checked with the robot model before anything moves.

Run:   py trajectory_control.py --goal -100 300 120            (fake robot, no hardware)
       py trajectory_control.py --goal -100 300 120 --robot    (real robot)

SKELETON: the functions marked TODO are yours to write. Each one raises
NotImplementedError until it is done, so the script tells you what is missing next.
Units: mm and degrees (poses are X, Y, Z, Rx, Ry, Rz, like DobotStudio with tool 0).
"""
import argparse
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

import robot_model
import safety
from move_to_image_point import safe_joints   # IK with the cup pointing down + all safety checks

# ---------- settings ----------
REST_Q = None              # TODO: rest position, joint angles in degrees, e.g. [j1, j2, j3, j4, j5, j6]
TRAVEL_Z = 170             # flange height for the sideways part of the path (mm)
ORIENTATION = (180, 0, 0)  # Rx, Ry, Rz: suction cup pointing straight down
DT = 0.03                  # control loop period (s); Dobot recommends about 30 ms for ServoP
SPEED = 50                 # speed along the path (mm/s); keep it low for the first tests
KP_OUT = 0.0               # outer correction gain; start with 0, then try 0.1 - 0.3
MAX_CORRECTION = 2.0       # largest correction added per step (mm)
MAX_ERROR = 15.0           # stop if the measured position is this far from the reference (mm)
ROBOT_IP = "192.168.5.1"


# ---------- 1. rest pose ----------

def check_rest_pose():
    """Make sure REST_Q is set and safe.

    TODO:
      - raise an error if REST_Q is None
      - errors = safety.check_pose(REST_Q) must be an empty list, otherwise raise with the errors
      - tip: safety.positions(REST_Q)[6] is the cup position (mm), print it
    Choose REST_Q so that the arm is folded up, out of the camera view, with the cup
    pointing down (then the path starts with the right orientation).
    """
    raise NotImplementedError("TODO check_rest_pose: choose REST_Q and check it with safety.check_pose")


# ---------- 2. trajectory ----------

def straight_line(p0, p1, speed=SPEED, dt=DT):
    """Points from p0 to p1 (both [x, y, z] in mm) on a straight line, one point every dt.

    TODO:
      - length = distance between p0 and p1;  duration T = length / speed (at least 1 s)
      - times t = 0, dt, 2*dt, ... T
      - quintic time scaling: tau = t / T,  s = 10*tau**3 - 15*tau**4 + 6*tau**5
        (starts and stops with zero speed and acceleration)
      - points = p0 + s * (p1 - p0)   -> array of shape (N, 3)
    Check: first point == p0, last point == p1, steps are small in the middle and tiny at the ends.
    """
    raise NotImplementedError("TODO straight_line: quintic straight line from p0 to p1")


def plan_path(start, goal):
    """Full path as an (N, 6) array of poses [x, y, z, rx, ry, rz].

    TODO:
      - three straight lines with straight_line():
          start -> (start x, start y, TRAVEL_Z) -> (goal x, goal y, TRAVEL_Z) -> goal
        (skip a segment if it has zero length, e.g. when start is already at TRAVEL_Z)
      - stack them (np.vstack), then add the orientation as three extra columns
    """
    raise NotImplementedError("TODO plan_path: up, across, down")


# ---------- 3. collision check ----------

def check_path(poses):
    """Check every pose; return the joint angles (N, 6) in degrees for plotting.

    TODO:
      - for each pose: q, reasons = safe_joints(x, y, z, q_seed=previous_q)
        (using the previous q as seed keeps the arm in the same configuration)
      - if q is None: raise ValueError with the point number, its x, y, z and the reasons
      - also check the work area: robot_model.AREA_X / AREA_Y for the goal
      - return np.array of all q
    This is the "evitando posibles colisiones" part: safe_joints() already checks the
    mat, the base cylinder, the reach and the joint limits (see safety.py).
    """
    raise NotImplementedError("TODO check_path: safe_joints() for every pose")


# ---------- 4. plots ----------

def plot_plan(poses, q_path):
    """Show the planned path before moving.

    TODO:
      - 3D plot of poses[:, 0], poses[:, 1], poses[:, 2] (the flange path); also the cup path
        (z - safety.TOOL), the mat plane at safety.Z_TABLE and the base cylinder (radius safety.R_MIN)
      - optional animation: robot_model.model().plot(np.radians(q_path), backend="pyplot")
    """
    raise NotImplementedError("TODO plot_plan: 3D plot of the planned path")


def plot_tracking(log):
    """Plot reference vs measured after the run.

    log is a dict with "t" (N,), "ref" (N, 6) and "meas" (N, 6), see follow_path().
    TODO:
      - 3 subplots: x, y, z over time, reference dashed and measured solid
      - one more plot: error = norm(ref[:, :3] - meas[:, :3]) over time
    """
    raise NotImplementedError("TODO plot_tracking: reference vs measured")


# ---------- 5. robot interfaces (ready to use) ----------

class FakeRobot:
    """Stand-in for the robot: lags behind the commands like a slow real robot."""

    def __init__(self, start_pose, lag=0.3):
        self.pose = np.array(start_pose, dtype=float)
        self.target = self.pose.copy()
        self.lag = lag                       # 0..1, how much of the gap is closed each step

    def read_pose(self):
        self.pose += self.lag * (self.target - self.pose)
        return self.pose.copy()

    def send(self, pose):
        self.target = np.array(pose, dtype=float)

    def stop(self):
        pass


class RealRobot:
    """The Dobot E6 over TCP/IP: ServoP for commands, feedback port 30004 for the measured pose."""

    def __init__(self, ip=ROBOT_IP):
        from DobotTCP import Dobot, Feedback     # only needed with --robot
        self.robot = Dobot(ip=ip, port=29999)
        self.robot.Connect()
        if self.robot.connection is None:
            raise ConnectionError("Could not connect to the robot")
        self.robot.connection.settimeout(10)
        self.robot.debugLevel = 0                # no printing inside the 30 ms loop
        self.robot.ClearError()
        self.robot.EnableRobot()
        self.feedback = Feedback(self.robot)
        self.feedback.Connect()

    def move_to_rest(self, q_deg):
        """Normal joint move to the rest pose (waits until it is there)."""
        joints = ",".join(f"{a:.3f}" for a in q_deg)
        self.robot.MovJ(f"joint={{{joints}}}")

    def read_pose(self):
        self.feedback.Get()
        return np.array(self.feedback.data["ToolVectorActual"], dtype=float)

    def send(self, pose):
        self.robot.ServoP(*[float(v) for v in pose], t=0.1)

    def stop(self):
        self.robot.Stop()


# ---------- 6. the control loop ----------

def follow_path(poses, io):
    """Send the path to io (FakeRobot or RealRobot) one pose every DT seconds.

    TODO, in a loop over the poses:
      - x_meas = io.read_pose()
      - error = x_ref[:3] - x_meas[:3]            (position only)
      - if np.linalg.norm(error) > MAX_ERROR: io.stop() and raise RuntimeError
      - x_cmd = x_ref.copy();  x_cmd[:3] += np.clip(KP_OUT * error, -MAX_CORRECTION, MAX_CORRECTION)
      - io.send(x_cmd)
      - log t, x_ref and x_meas
      - fixed timing:  next_tick += DT;  time.sleep(max(0, next_tick - time.perf_counter()))
        (with next_tick = time.perf_counter() before the loop)
    After the loop, keep sending the last pose for about 0.5 s so the robot can settle.
    Return {"t": array, "ref": array, "meas": array}.
    """
    raise NotImplementedError("TODO follow_path: 30 ms loop with ServoP and measured pose")


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser(description="Safe trajectory from the rest pose to a goal.")
    parser.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "Z"), required=True,
                        help="goal flange position in mm")
    parser.add_argument("--robot", action="store_true", help="use the real robot (default: fake)")
    args = parser.parse_args()

    check_rest_pose()
    rest_tip = safety.positions(REST_Q)[6]
    start = np.array([rest_tip[0], rest_tip[1], rest_tip[2] + safety.TOOL])   # flange above the cup
    goal = np.array(args.goal)

    poses = plan_path(start, goal)
    q_path = check_path(poses)
    print(f"Path: {len(poses)} points, {len(poses) * DT:.1f} s, all safe")
    plot_plan(poses, q_path)
    plt.show()

    if args.robot:
        if input("Clear the workspace, emergency stop at hand. Move? [y/N] ").strip().lower() != "y":
            sys.exit("Nothing moved.")
        io = RealRobot()
        io.move_to_rest(REST_Q)
        poses[0, :3] = io.read_pose()[:3]   # start exactly where the robot really is
    else:
        io = FakeRobot(poses[0])

    log = follow_path(poses, io)
    plot_tracking(log)
    plt.show()


def run_script():
    """Run main() and exit without the harmless 'nanobind: leaked ...' messages."""
    code = 0
    try:
        main()
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            code = 1
        else:
            code = e.code or 0
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    run_script()
