"""Camera-to-robot calibration: find the homography that turns pixels into table millimetres.

How to use:
  1. Jog the robot tip to 4 marked points on the table (spread out, e.g. the corners of
     a sheet) and, if possible, a fifth check point inside them. Write down X and Y.
  2. Run:  py calibrate_camera.py              (or --image file.jpg to use a saved picture)
  3. Type the robot X, Y of each point, e.g.  55, 350   (Enter skips point 5)
  4. Move the robot out of the camera view; a picture is taken.
  5. Click the points in the same order.
       Backspace or right-click: undo    Enter: accept    Esc: cancel
  6. The errors are printed and the result is saved to calibration.json, which
     pick_and_place/coordinates.py reads. Then click anywhere to test (Esc to finish).

With a fifth point, points 1-4 are fitted alone and the check point is predicted:
its error shows how accurate the calibration is between the points.
"""
import argparse
import datetime
import itertools
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pick_and_place"))
import camera                                       # noqa: E402  (shared library modules)
import settings                                     # noqa: E402
from coordinates import pixel_to_robot              # noqa: E402

IMAGE_FILE = Path(__file__).resolve().parent / "calibration_image.jpg"
POINTS_NEEDED = 4
WINDOW = "Calibration"


def ask_robot_points():
    """Robot (x, y) of 4 points, plus an optional fifth check point."""
    print("Type the robot X, Y (mm) of each point, in order. Example: 55, 350")
    points = []
    while len(points) < POINTS_NEEDED + 1:
        number = len(points) + 1
        text = input(f"  Point {number}: " if number <= POINTS_NEEDED
                     else f"  Point {number} (check point, Enter to skip): ")
        if number > POINTS_NEEDED and not text.strip():
            break
        numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
        if len(numbers) != 2:
            print("    Type two numbers, for example: -140, 425")
            continue
        points.append((float(numbers[0]), float(numbers[1])))
    return np.array(points, dtype=np.float32)


def draw_points(image, points, message):
    view = image.copy()
    for number, (u, v) in enumerate(points, start=1):
        u, v = int(round(u)), int(round(v))
        color = (0, 0, 255) if number <= POINTS_NEEDED else (255, 0, 255)
        cv2.drawMarker(view, (u, v), color, cv2.MARKER_CROSS, 20, 2)
        cv2.putText(view, str(number), (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.rectangle(view, (0, 0), (view.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(view, message, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return view


def click_points(image, count):
    """Let the user click count points. Returns a (count, 2) array, or None if cancelled."""
    points = []

    def on_mouse(event, u, v, flags, parameter):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < count:
            points.append((u, v))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        if len(points) < count:
            message = f"Click point {len(points) + 1} of {count}   (Backspace: undo, Esc: cancel)"
        else:
            message = "All points set. Enter: accept   Backspace: undo   Esc: cancel"
        cv2.imshow(WINDOW, draw_points(image, points, message))
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            cv2.destroyAllWindows()
            return None
        if key == 8 and points:
            points.pop()
        if key in (13, 10) and len(points) == count:
            return np.array(points, dtype=np.float32)


def no_three_on_a_line(points, min_triangle_area=100):
    for a, b, c in itertools.combinations(np.asarray(points, float), 3):
        if abs(np.cross(b - a, c - a)) / 2 < min_triangle_area:
            return False
    return True


def compute_homography(pixels, robot_points):
    """Least-squares fit pixels -> mm using every point."""
    if not no_three_on_a_line(pixels[:POINTS_NEEDED]) or not no_three_on_a_line(robot_points[:POINTS_NEEDED]):
        sys.exit("Three of points 1-4 lie almost on one line: spread them out")
    H, _ = cv2.findHomography(pixels, robot_points, 0)
    if H is None:
        sys.exit("Calibration failed: check the points")
    return H


def errors_mm(H, pixels, robot_points):
    predicted = cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), H).reshape(-1, 2)
    return np.linalg.norm(predicted - robot_points, axis=1)


def report_errors(H, pixels, robot_points):
    """Print the errors and return them for the calibration file."""
    fit_errors = errors_mm(H, pixels, robot_points)
    for number, error in enumerate(fit_errors, start=1):
        print(f"  point {number}: pixel ({pixels[number - 1, 0]:.0f}, {pixels[number - 1, 1]:.0f})  "
              f"error {error:.2f} mm")
    result = {"fit_error_mm": fit_errors.tolist()}
    if len(pixels) == POINTS_NEEDED:
        print("Only 4 points: they always fit exactly. Add a fifth check point to measure the accuracy.")
        return result

    H_from_4, _ = cv2.findHomography(pixels[:POINTS_NEEDED], robot_points[:POINTS_NEEDED], 0)
    check_error = errors_mm(H_from_4, pixels[POINTS_NEEDED:], robot_points[POINTS_NEEDED:])[0]
    print(f"Check point predicted from points 1-4 only: error {check_error:.2f} mm "
          "(expect about this much between the points)")
    result["check_point_error_mm"] = float(check_error)
    return result


def save_calibration(H, pixels, robot_points, errors):
    data = {
        "H": H.tolist(),
        "pixel_points": pixels.tolist(),
        "robot_points_mm": robot_points.tolist(),
        "image": IMAGE_FILE.name,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        **errors,
    }
    with open(settings.CALIBRATION_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    print(f"Calibration saved to {settings.CALIBRATION_FILE}")


def test_by_clicking(image, pixels, H):
    """Click anywhere to see the robot coordinates of that pixel. Esc to finish."""
    clicked = []

    def on_mouse(event, u, v, flags, parameter):
        if event == cv2.EVENT_LBUTTONDOWN:
            x, y = pixel_to_robot(H, u, v)
            clicked.append((u, v, x, y))
            print(f"  pixel ({u}, {v}) -> X = {x:.1f} mm, Y = {y:.1f} mm")

    cv2.setMouseCallback(WINDOW, on_mouse)
    print("Test: click to see robot coordinates. Esc to finish.")
    while True:
        view = draw_points(image, pixels, "Test: click to see robot X, Y.   Esc: finish")
        for u, v, x, y in clicked[-5:]:
            cv2.circle(view, (u, v), 4, (0, 255, 0), -1)
            cv2.putText(view, f"({x:.0f}, {y:.0f})", (u + 6, v + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Calibrate camera pixels to robot mm.")
    parser.add_argument("--camera", type=int, default=settings.CAMERA_INDEX, help="camera index")
    parser.add_argument("--image", help="use this picture instead of the camera")
    arguments = parser.parse_args()

    robot_points = ask_robot_points()

    if arguments.image:
        image = camera.read_image(arguments.image)
        if image is None:
            sys.exit(f"Could not read {arguments.image}")
    else:
        input("Move the robot out of the camera view, then press Enter to take the picture...")
        image = camera.take_picture(arguments.camera)
        camera.save_image(IMAGE_FILE, image)
        print(f"Picture saved to {IMAGE_FILE}")

    pixels = click_points(image, len(robot_points))
    if pixels is None:
        sys.exit("Cancelled, nothing saved.")

    H = compute_homography(pixels, robot_points)
    errors = report_errors(H, pixels, robot_points)
    save_calibration(H, pixels, robot_points, errors)
    test_by_clicking(image, pixels, H)


if __name__ == "__main__":
    main()
