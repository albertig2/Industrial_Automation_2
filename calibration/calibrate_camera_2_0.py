"""Calibration 2.0: the robot shows where the calibration points go, so nothing has to be measured.

How to use it:
  1. Run py calibrate_camera_2_0.py with the table clear and the emergency stop at hand.
  2. The robot holds the cup 20 mm above each of the five CALIBRATION_POINTS in turn. Place a
     calibration object under the cup and press Enter to confirm; the robot moves on to the next.
  3. The robot goes back to rest, out of the camera's view, and a picture is taken.
  4. Click the objects in the same order. Backspace or right-click undoes, Enter accepts and
     Esc cancels.
  5. The errors are printed and the result is saved to calibration.json. Then click anywhere to
     test it, and Esc to finish.

Points 1-4 are the corners; point 5 is the check point in the middle, predicted from 1-4 alone.
The whole tour is planned and checked with the robot model before the robot moves.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pick_and_place"))
import camera            # noqa: E402
import robot_interface   # noqa: E402
import robot_model       # noqa: E402
import settings          # noqa: E402
import trajectory        # noqa: E402
from calibrate_camera import (IMAGE_FILE, click_points, compute_homography,  # noqa: E402
                              report_errors, save_calibration, test_by_clicking)

# The corners are the points of the earlier calibration. The check point was moved to the middle,
# because the line to the earlier one, (-117, 186), passed too close to the base.
CALIBRATION_POINTS = [(-296, 113), (-296, 314), (78, 314), (77, 229), (-110, 240)]
CUP_HEIGHT_ABOVE_TABLE = 20


def plan_tour(points_xy, flange_z):
    """Paths from above the stack to each point in turn and back, every point checked safe."""
    above_stack = trajectory.cup_down_pose(*settings.STACK_POSITION_XY, settings.TRAVEL_Z)
    q, reasons = robot_model.find_safe_joint_angles(*above_stack[:3])
    if q is None:
        sys.exit("The pose above the stack is not safe: " + ", ".join(reasons))
    try:
        trajectory.check_joint_move_is_safe(trajectory.plan_joint_move(settings.REST_JOINT_ANGLES, q))
        pose, paths = above_stack, []
        for goal in [trajectory.cup_down_pose(x, y, flange_z) for x, y in points_xy] + [above_stack]:
            paths.append(trajectory.plan_path(pose, goal))
            q = trajectory.check_path_is_safe(paths[-1], q)
            pose = goal
        trajectory.check_joint_move_is_safe(trajectory.plan_joint_move(q, settings.REST_JOINT_ANGLES))
    except trajectory.UnsafePathError as problem:
        sys.exit(f"Unsafe, nothing moved: {problem}")
    return above_stack, paths


def main():
    flange_z = settings.TABLE_Z + CUP_HEIGHT_ABOVE_TABLE + settings.TOOL_LENGTH
    above_stack, paths = plan_tour(CALIBRATION_POINTS, flange_z)

    robot = robot_interface.RealRobot()
    robot.set_vacuum(False)
    robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)
    robot.move_to_pose(above_stack)
    for number, ((x, y), path) in enumerate(zip(CALIBRATION_POINTS, paths), start=1):
        trajectory.follow_path(path, robot)
        input(f"Point {number} of {len(CALIBRATION_POINTS)} at ({x}, {y}) mm: place the object under the cup, "
              "then press Enter to confirm ")
    trajectory.follow_path(paths[-1], robot)
    robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)

    image = camera.take_picture()
    camera.save_image(IMAGE_FILE, image)
    print(f"Picture saved to {IMAGE_FILE}")

    pixels = click_points(image, len(CALIBRATION_POINTS))
    if pixels is None:
        sys.exit("Cancelled, nothing saved.")
    robot_points = np.array(CALIBRATION_POINTS, dtype=np.float32)
    H = compute_homography(pixels, robot_points)
    errors = report_errors(H, pixels, robot_points)
    save_calibration(H, pixels, robot_points, errors)
    test_by_clicking(image, pixels, H)


if __name__ == "__main__":
    main()
