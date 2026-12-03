"""Click points in a camera image and move the robot to them, in order.

How to use:
  1. Calibrate first with calibrate2_0.py (it saves calibration.json).
  2. Run:  py move_to_image_point.py
  3. Type the height Z to go down to (flange height in mm, see below), and
     choose whether to use suction mode.
  4. Choose to reuse the previous image (move_image.jpg) or take a new one.
     Click the points to visit.
       Backspace or right-click: undo last point    Enter: accept    Esc: cancel
  5. Check the list of targets and confirm. For each point the robot:
       - moves above it at the travel height (MovJ, pose {x, y, 170, 180, 0, 0})
       - goes straight down to Z (MovL)
       - goes straight back up to the travel height (MovL)

Suction mode: points are used in pairs, 1-2, 3-4, ... (same colour in the window,
arrow from pick to place). The vacuum turns on at the bottom of the first point of
a pair and off at the bottom of the second, so the robot carries something from
1 to 2, travels empty to 3, carries from 3 to 4, and so on. It needs an even
number of points. The vacuum output is set in suction.py.

Z is the height of the FLANGE (tool 0 in DobotStudio), not of the suction cup.
The cup is TOOL = 70 mm below the flange, and the top of the mat is at Z_TABLE
(safety.py), so the cup touches the mat at about Z = 76. The lowest Z allowed is
Z_TABLE + TIP_MARGIN + TOOL = 76 (TIP_MARGIN = 0, so the cup may touch the mat). The script refuses a Z that would put the cup into the mat.

Every target is double-checked before the robot moves: it must lie in the work
area (robot_model.py), and the Corke model must find joint angles with the cup
pointing down that pass all checks in safety.py (joint limits, whole arm above
the mat, base keep-out zone, reach), above the point, at Z and along the way down.

Options:  --camera N        camera index (asked if not given or not working)
          --image file.jpg  use an existing image instead of the camera
          --dry-run         show the targets but do not move the robot
"""
import argparse
import datetime
import os
import re
import sys
import time

import cv2
import numpy as np

from calibrate2_0 import (CALIBRATION_FILE, WINDOW, choose_camera,
                          load_calibration, pixel_to_robot, read_image, write_image)
import safety
import robot_model
import suction
from spatialmath import SE3

ROBOT_IP = "192.168.5.1"
PORT = 29999                  # dashboard port
TRAVEL_Z = 170                # flange height while moving between points (mm)
ORIENTATION = (180, 0, 0)     # rx, ry, rz: suction cup pointing straight down
SPEED = 20                    # global speed factor in %, keep low while testing
# last image taken, saved next to this script so it is found from any folder
IMAGE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "move_image.jpg")
# lowest flange height allowed: cup tip at least TIP_MARGIN above the mat (mm)
Z_MIN = safety.Z_TABLE + safety.TIP_MARGIN + safety.TOOL
PICK_DELAY = 1.0              # s to wait at the pick point after vacuum on, so the cup grips
RELEASE_DELAY = 0.3           # s to wait at the place point after vacuum off, before lifting
# one colour per pair in suction mode (BGR)
PAIR_COLORS = [(0, 0, 255), (0, 180, 0), (255, 80, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0)]
MODEL = robot_model.model()  # Corke model, used to double-check every target


def ask_z():
    while True:
        text = input(f"Height Z to go down to (flange, mm, at least {Z_MIN:.0f}): ")
        try:
            z = float(text.replace(",", "."))
        except ValueError:
            print("    Type a number, for example 120")
            continue
        if z < Z_MIN:
            print(f"    Too low: the suction cup would be below Z = {safety.Z_TABLE + safety.TIP_MARGIN} mm.")
            continue
        return z


def ask_yes_no(question):
    return input(f"{question} [y/N] ").strip().lower() == "y"


def capture_image(camera, warmup=10):
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {camera}")
    for _ in range(warmup):               # let auto-exposure settle
        cap.read()
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("Failed to capture image")
    if write_image(IMAGE_FILE, frame):
        print(f"Image saved to {IMAGE_FILE}")
    else:
        print(f"Could not save the image to {IMAGE_FILE}")
    return frame


def draw_targets(image, H, points, msg, suction_mode):
    """Draw numbered targets. In suction mode each pair gets its own colour and an arrow."""
    view = image.copy()
    for i, (u, v) in enumerate(points):
        color = PAIR_COLORS[(i // 2) % len(PAIR_COLORS)] if suction_mode else (0, 0, 255)
        if suction_mode and i % 2 == 1:                  # arrow from pick to place
            cv2.arrowedLine(view, points[i - 1], (u, v), color, 2, tipLength=0.05)
        cv2.drawMarker(view, (u, v), color, cv2.MARKER_CROSS, 20, 2)
        cv2.putText(view, str(i + 1), (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        x, y = pixel_to_robot(H, u, v)
        for thickness, shade in ((3, (0, 0, 0)), (1, (255, 255, 255))):   # white with outline
            cv2.putText(view, f"({x:.0f}, {y:.0f})", (u + 8, v + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, shade, thickness)
    cv2.rectangle(view, (0, 0), (view.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(view, msg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return view


def click_targets(image, H, points=None, refused=(), note="", suction_mode=False):
    """Click any number of points. Returns a list of (u, v), or None if cancelled.

    points:  points to start with (kept from an earlier selection)
    refused: points refused by the safety check, drawn as grey X's for reference
    note:    extra message shown in the window
    suction_mode: points form pick/place pairs, so an even number is needed
    """
    points = list(points or [])

    def on_mouse(event, u, v, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((u, v))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        ready = bool(points) and not (suction_mode and len(points) % 2)
        if suction_mode:
            msg = (f"SUCTION: {len(points)} point(s), pairs pick->place   "
                   + ("Enter: go" if ready else "click an even number")
                   + "   Backspace: undo   Esc: cancel")
        else:
            msg = f"{len(points)} point(s). Click to add   Backspace: undo   Enter: go   Esc: cancel"
        view = draw_targets(image, H, points, msg, suction_mode)
        for u, v in refused:
            cv2.drawMarker(view, (u, v), (128, 128, 128), cv2.MARKER_TILTED_CROSS, 16, 2)
        if note:
            cv2.rectangle(view, (0, view.shape[0] - 28), (view.shape[1], view.shape[0]), (0, 0, 0), -1)
            cv2.putText(view, note, (8, view.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 200, 255), 1)
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            cv2.destroyAllWindows()
            return None
        if key == 8 and points:
            points.pop()
        if key in (13, 10) and ready:
            cv2.destroyAllWindows()
            return points


def wrap(angles):
    """Wrap angles in degrees to [-180, 180)."""
    return (np.asarray(angles) + 180) % 360 - 180


def safe_joints(x, y, z, q_seed=None, tries=30):
    """Find joint angles (degrees) that put the flange at (x, y, z) with the cup pointing
    down and pass every check in safety.py. Returns (q, None) or (None, reasons)."""
    T = SE3(x, y, z - safety.TOOL) * SE3.Rx(np.pi)     # cup tip, z-axis pointing down
    rng = np.random.default_rng(0)
    reasons = ["no joint angles reach it with the cup pointing down"]
    for k in range(tries):
        q0 = np.radians(q_seed) if (k == 0 and q_seed is not None) else rng.uniform(-np.pi, np.pi, 6)
        sol = MODEL.ikine_LM(T, q0=q0, mask=[1, 1, 1, 1, 1, 0], joint_limits=True)
        if not sol.success:
            continue
        q = wrap(np.degrees(sol.q))
        errors = safety.check_pose(q)
        if not errors:
            return q, None
        reasons = errors
    return None, reasons


def check_target(x, y, z, travel_z):
    """Return a problem description, or None if the whole visit to this point is safe."""
    if not (robot_model.AREA_X[0] <= x <= robot_model.AREA_X[1]
            and robot_model.AREA_Y[0] <= y <= robot_model.AREA_Y[1]):
        return (f"outside the work area X {robot_model.AREA_X}, Y {robot_model.AREA_Y} "
                "(set in robot_model.py)")
    if np.hypot(x, y) < safety.R_MIN:
        return f"closer than {safety.R_MIN} mm to the base axis"
    # full check with the model: above the point, the straight move down, and the bottom
    q = None
    for zi in np.linspace(travel_z, z, 6):
        q, reasons = safe_joints(x, y, zi, q_seed=q)
        if q is None:
            return f"at Z = {zi:.0f}: " + ", ".join(reasons)
    return None


def pose(x, y, z):
    rx, ry, rz = ORIENTATION
    return f"pose={{{x:.1f},{y:.1f},{z:.1f},{rx},{ry},{rz}}}"


def check(result, label):
    """Library calls return (error_code, response, command)."""
    err, rsp, cmd = result
    print(f"  [{label}] err={err} rsp={rsp}")
    return err


def main():
    parser = argparse.ArgumentParser(description="Move the robot to points clicked in an image.")
    parser.add_argument("--camera", type=int, default=None, help="camera index")
    parser.add_argument("--image", help="use this image file instead of the camera")
    parser.add_argument("--dry-run", action="store_true", help="do not move the robot")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    calib = CALIBRATION_FILE if os.path.exists(CALIBRATION_FILE) else os.path.join(here, CALIBRATION_FILE)
    if not os.path.exists(calib):
        sys.exit(f"{CALIBRATION_FILE} not found: run calibrate2_0.py first")
    H = load_calibration(calib)
    print(f"Loaded {os.path.abspath(calib)}")

    z = ask_z()
    suction_mode = ask_yes_no("Suction mode (carry from point 1 to 2, 3 to 4, ...)?")

    if args.image:
        image = read_image(args.image)
        if image is None:
            sys.exit(f"Could not read {args.image}")
    else:
        image = None
        if os.path.exists(IMAGE_FILE):
            taken = datetime.datetime.fromtimestamp(os.path.getmtime(IMAGE_FILE))
            answer = input(f"Use the previous image (taken {taken:%Y-%m-%d %H:%M})? [y/N] ")
            if answer.strip().lower() == "y":
                image = read_image(IMAGE_FILE)
                if image is None:
                    print("    Could not read it, taking a new image instead.")
        if image is None:
            camera = choose_camera(args.camera)
            input("Move the robot out of the camera view, then press Enter to take the image...")
            image = capture_image(camera)

    travel_z = max(TRAVEL_Z, z)
    checked = {}                     # (u, v) -> problem or None, so points are checked only once
    pixels, refused, note = [], [], ""
    while True:
        pixels = click_targets(image, H, pixels, refused, note, suction_mode)
        if pixels is None:
            sys.exit("Cancelled, the robot did not move.")

        print(f"\nTargets (travel at Z = {travel_z:.0f}, down to Z = {z:.0f}, "
              f"orientation {ORIENTATION}):")
        refused = []
        for i, (u, v) in enumerate(pixels):
            x, y = pixel_to_robot(H, u, v)
            if (u, v) not in checked:
                checked[(u, v)] = check_target(x, y, z, travel_z)
            problem = checked[(u, v)]
            if problem:
                refused.append((u, v))
            print(f"  {i + 1}: pixel ({u}, {v}) -> X = {x:7.1f}, Y = {y:7.1f}"
                  + (f"   REFUSED: {problem}" if problem else ""))
        if not refused:
            break
        if suction_mode:   # remove the whole pair, so the other pairs keep their meaning
            bad = {i // 2 for i, p in enumerate(pixels) if p in refused}
            refused = [p for i, p in enumerate(pixels) if i // 2 in bad]
        pixels = [p for p in pixels if p not in refused]
        note = (f"{len(refused)} point(s) removed (grey X, reasons in the terminal). "
                "Add points or press Enter.")
        print(f"{len(refused)} point(s) removed (limits in safety.py and robot_model.py). "
              "Back to the selection with the valid points.")

    targets = [pixel_to_robot(H, u, v) for u, v in pixels]
    if args.dry_run:
        print("Dry run: the robot did not move.")
        return

    if input("\nClear the workspace, keep the emergency stop close. Move now? [y/N] ").lower() != "y":
        sys.exit("The robot did not move.")

    from DobotTCP import Dobot       # imported here so --dry-run works without it
    robot = Dobot(ip=ROBOT_IP, port=PORT)
    robot.Connect()
    if robot.connection is None:
        sys.exit("Could not connect to the robot")
    robot.connection.settimeout(10)  # error instead of hanging if the robot does not answer
    check(robot.ClearError(), "ClearError")
    check(robot.EnableRobot(), "EnableRobot")
    check(robot.SpeedFactor(SPEED), "SpeedFactor")

    # remember the joint angles at the start, to return there at the end
    start = [float(n) for n in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?",
                                          str(robot.GetAngle()[1]))]
    if len(start) != 6:
        start = None
        print("  Could not read the start position: the robot will stay at the last point.")
    else:
        print(f"  Start position (joints): {[round(a, 1) for a in start]}")

    use_tool, do_index = suction.USE_TOOL_DO, suction.DO_INDEX
    blow_index = suction.BLOW_DO_INDEX       # None = no blow-off valve
    try:
        for i, (x, y) in enumerate(targets):
            print(f"Point {i + 1}: X = {x:.1f}, Y = {y:.1f}")
            # Cartesian move (x, y, z in mm; rx, ry, rz in degrees)
            check(robot.MovJ(pose(x, y, travel_z)), "MovJ above")
            check(robot.MovL(pose(x, y, z)), "MovL down")
            if suction_mode and i % 2 == 0:      # pick: suck, wait until it grips, lift
                check(suction.set_vacuum(robot, True, use_tool, do_index), "vacuum ON")
                time.sleep(PICK_DELAY)
                check(robot.MovL(pose(x, y, travel_z)), "MovL up")
            elif suction_mode:                   # place: release, blow while lifting
                check(suction.set_vacuum(robot, False, use_tool, do_index), "vacuum OFF")
                if blow_index is not None:
                    check(suction.set_vacuum(robot, True, use_tool, blow_index), "blow ON")
                time.sleep(RELEASE_DELAY)
                check(robot.MovL(pose(x, y, travel_z)), "MovL up")   # waits until at the top
                if blow_index is not None:
                    check(suction.set_vacuum(robot, False, use_tool, blow_index), "blow OFF")
            else:
                check(robot.MovL(pose(x, y, travel_z)), "MovL up")
    finally:
        if suction_mode:                 # never leave the vacuum or blowing on after an error
            try:
                suction.set_vacuum(robot, False, use_tool, do_index)
                if blow_index is not None:
                    suction.set_vacuum(robot, False, use_tool, blow_index)
            except Exception:
                print("  Could not turn the vacuum off: check it in DobotStudio!")

    if start is not None:
        print("Back to the start position")
        joints = ",".join(f"{a:.3f}" for a in start)
        check(robot.MovJ(f"joint={{{joints}}}"), "MovJ start")
    print("Done. The robot stays enabled.")


def run():
    """Run main() and exit without the harmless 'nanobind: leaked ...' messages
    that the Robotics Toolbox prints when Python shuts down normally."""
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
    os._exit(code)     # skip the normal shutdown, where the messages are printed


if __name__ == "__main__":
    run()
