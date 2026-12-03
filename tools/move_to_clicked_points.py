"""Click points in a camera picture and let the robot visit them in order (testing helper).

The robot starts above the stack position. For each point the cup goes up to TRAVEL_Z,
across, and straight down to the chosen height, using the same planning, safety
checks and straight-line moves (MovL) as the main program. At the end it goes back.

Suction mode: points are used in pairs 1-2, 3-4, ...: the vacuum is switched on at
the first point of a pair and off at the second, so something is carried from 1 to 2.

Run:  py move_to_clicked_points.py --z 120                 (simulation, fake robot)
      py move_to_clicked_points.py --z 92 --suction --robot
      add --image file.jpg to click in a saved picture instead of a new one
Clicking:  left: add point    right-click or Backspace: undo    Enter: go    Esc: cancel
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pick_and_place"))
import camera            # noqa: E402
import coordinates       # noqa: E402
import robot_interface   # noqa: E402
import robot_model       # noqa: E402
import settings          # noqa: E402
import trajectory        # noqa: E402

WINDOW = "Click the points to visit"


def click_points(image, H):
    """Let the user click any number of points. Returns a list of (u, v), or None if cancelled."""
    points = []

    def on_mouse(event, u, v, flags, parameter):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((u, v))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        view = image.copy()
        for number, (u, v) in enumerate(points, start=1):
            x, y = coordinates.pixel_to_robot(H, u, v)
            cv2.drawMarker(view, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(view, f"{number} ({x:.0f}, {y:.0f})", (u + 8, v - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            cv2.destroyAllWindows()
            return None
        if key == 8 and points:
            points.pop()
        if key in (13, 10) and points:
            cv2.destroyAllWindows()
            return points


def main():
    parser = argparse.ArgumentParser(description="Move the robot to points clicked in a picture.")
    parser.add_argument("--z", type=float, required=True, help="flange height to go down to (mm)")
    parser.add_argument("--suction", action="store_true", help="carry from point 1 to 2, 3 to 4, ...")
    parser.add_argument("--image", help="use this picture instead of the camera")
    parser.add_argument("--robot", action="store_true", help="use the real robot (default: simulation)")
    arguments = parser.parse_args()

    image = camera.read_image(arguments.image) if arguments.image else camera.take_picture()
    if image is None:
        sys.exit(f"Could not read {arguments.image}")
    H = coordinates.load_calibration()
    pixels = click_points(image, H)
    if pixels is None:
        sys.exit("Cancelled, nothing moved.")
    if arguments.suction and len(pixels) % 2:
        sys.exit("Suction mode needs an even number of points (pick, place, pick, place, ...)")

    # plan and check everything first: above the stack position -> point 1 -> point 2 -> ... -> back
    start_pose = trajectory.cup_down_pose(*settings.STACK_POSITION_XY, settings.TRAVEL_Z)
    q, reasons = robot_model.find_safe_joint_angles(*start_pose[:3])
    if q is None:
        sys.exit("The start pose above the stack position is not safe: " + ", ".join(reasons))
    pose = start_pose
    paths = []
    try:
        for u, v in pixels:
            goal = trajectory.cup_down_pose(*coordinates.pixel_to_robot(H, u, v), arguments.z)
            path = trajectory.plan_path(pose, goal)
            q = trajectory.check_path_is_safe(path, q)
            paths.append(path)
            pose = goal
        paths.append(trajectory.plan_path(pose, start_pose))
        trajectory.check_path_is_safe(paths[-1], q)
    except trajectory.UnsafePathError as problem:
        sys.exit(f"Unsafe, nothing moved: {problem}")
    trajectory.plot_planned_paths(paths, [])
    plt.show()

    if arguments.robot:
        if input("Clear the table, emergency stop at hand. Move? [y/N] ").strip().lower() != "y":
            sys.exit("Nothing moved.")
        robot = robot_interface.RealRobot()
    else:
        robot = robot_interface.FakeRobot()

    robot.move_to_pose(start_pose)
    try:
        for number, path in enumerate(paths[:-1]):
            trajectory.follow_path(path, robot)
            if arguments.suction:
                picking = number % 2 == 0
                robot.set_vacuum(picking)
                time.sleep(settings.GRIP_TIME if picking else settings.RELEASE_TIME)
        trajectory.follow_path(paths[-1], robot)
    finally:
        robot.set_vacuum(False)
    print("Done.")


if __name__ == "__main__":
    main()
