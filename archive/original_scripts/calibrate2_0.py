"""Camera-to-robot calibration with marked points on a test sheet.

How to use:
  1. Jog the robot tip to points 1-4 on the sheet (the corners) and, if you have
     one, a fifth check point (for example the centre). Write down X and Y.
  2. Run:  py calibrate2_0.py
  3. Type the robot points when asked, e.g.  55, 350   (press Enter to skip point 5)
  4. Choose the camera if asked. An image is taken.
  5. Click the points in the same order.
       Backspace or right-click: undo last point    Enter: accept    Esc: cancel
  6. Errors are printed, the result is saved to calibration.json, and you can
     click anywhere to see robot coordinates (Esc to finish).

Errors with a fifth point: points 1-4 are fitted and the check point is predicted.
Its error shows how far off a position the calibration did not see can be.
Put the check point inside the area of points 1-4. The saved calibration uses all points.

Other scripts can use the result:
    from calibrate2_0 import load_calibration, pixel_to_robot
    H = load_calibration()
    x, y = pixel_to_robot(H, u, v)

Options:  --camera N        camera index (asked if not given or not working)
          --image file.jpg  use an existing image instead of the camera
"""
import argparse
import datetime
import itertools
import json
import re
import sys

import cv2
import numpy as np

CALIBRATION_FILE = "calibration.json"
IMAGE_FILE = "calibration_image.jpg"
N_REQUIRED = 4          # points needed for the fit
N_MAX = 5               # optional fifth check point
WINDOW = "Calibration"


# ---------- images (OpenCV's imread/imwrite fail on paths with letters like "ó") ----------

def read_image(path):
    """Read an image file. Returns None if it cannot be read."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_image(path, image):
    """Save an image file (format from the extension). Returns True on success."""
    ext = "." + str(path).rsplit(".", 1)[-1]
    ok, data = cv2.imencode(ext, image)
    if ok:
        data.tofile(path)
    return ok


# ---------- results, usable from other scripts ----------

def pixel_to_robot(H, u, v):
    """Convert one pixel (u, v) to robot (x, y) in mm."""
    point = np.array([[[u, v]]], dtype=np.float32)
    x, y = cv2.perspectiveTransform(point, H)[0, 0]
    return float(x), float(y)


def load_calibration(path=CALIBRATION_FILE):
    """Return the 3x3 pixel -> mm homography saved by this script."""
    with open(path, encoding="utf-8") as f:
        return np.array(json.load(f)["H"], dtype=np.float64)


# ---------- step 1: robot points ----------

def parse_point(text):
    """Accept '55, 350', '(55, 350)', '55 350' or '-63.4,334.2'. Return (x, y) or None."""
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
    if len(numbers) != 2:
        return None
    return float(numbers[0]), float(numbers[1])


def ask_robot_points():
    print(f"Enter the robot X, Y (mm) of the points, in order. Example: 55, 350")
    points = []
    while len(points) < N_MAX:
        n = len(points) + 1
        if n <= N_REQUIRED:
            text = input(f"  Point {n}: ")
        else:
            text = input(f"  Point {n} (check point, press Enter to skip): ")
            if not text.strip():
                break
        p = parse_point(text)
        if p is None:
            print("    Could not read that. Type two numbers, for example: -140, 425")
            continue
        points.append(p)
    return np.array(points, dtype=np.float32)


# ---------- step 2: image ----------

def find_cameras(max_index=5):
    """Return the camera indices that can deliver a frame."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened() and cap.read()[0]:
            found.append(i)
        cap.release()
    return found


def choose_camera(requested):
    """Use the requested camera if it works, otherwise let the user pick one."""
    if requested is not None:
        cap = cv2.VideoCapture(requested, cv2.CAP_DSHOW)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            return requested
        print(f"Camera {requested} is not available.")
    print("Looking for cameras...")
    cameras = find_cameras()
    if not cameras:
        sys.exit("No camera found. Is the camera plugged in?")
    if len(cameras) == 1:
        print(f"Using camera {cameras[0]} (the only one found).")
        return cameras[0]
    while True:
        text = input(f"Cameras found: {cameras}. Which one? ")
        if text.strip().isdigit() and int(text) in cameras:
            return int(text)
        print("    Type one of the numbers listed.")


def capture_image(camera, warmup=10):
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {camera}")
    for _ in range(warmup):               # let auto-exposure settle
        cap.read()
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Failed to capture image")
    write_image(IMAGE_FILE, frame)
    print(f"Image saved to {IMAGE_FILE}")
    return frame


# ---------- step 3: clicking ----------

def draw_points(image, points, message):
    view = image.copy()
    for i, (u, v) in enumerate(points):
        u, v = int(round(u)), int(round(v))
        color = (0, 0, 255) if i < N_REQUIRED else (255, 0, 255)
        cv2.drawMarker(view, (u, v), color, cv2.MARKER_CROSS, 20, 2)
        cv2.putText(view, str(i + 1), (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2)
    cv2.rectangle(view, (0, 0), (view.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(view, message, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return view


def click_points(image, n):
    """Let the user click n points. Return an nx2 array, or None if cancelled."""
    points = []

    def on_mouse(event, u, v, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < n:
            points.append((u, v))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        if len(points) < n:
            msg = f"Click point {len(points) + 1} of {n}   (right-click/Backspace: undo, Esc: cancel)"
        else:
            msg = "All points set. Enter: accept   Backspace: undo   Esc: cancel"
        cv2.imshow(WINDOW, draw_points(image, points, msg))
        key = cv2.waitKey(30) & 0xFF
        if key == 27:                                     # Esc
            cv2.destroyWindow(WINDOW)
            return None
        if key == 8 and points:                           # Backspace
            points.pop()
        if key in (13, 10) and len(points) == n:          # Enter
            return np.array(points, dtype=np.float32)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return None                                   # window closed


# ---------- step 4: homography and errors ----------

def well_spread(points, min_area):
    """True if no three of the points lie (almost) on one line."""
    for a, b, c in itertools.combinations(np.asarray(points, float), 3):
        if abs(np.cross(b - a, c - a)) / 2 < min_area:
            return False
    return True


def compute_homography(pixels, robot):
    """Fit pixels -> mm. Uses all points (least squares when there are more than 4)."""
    if not well_spread(pixels[:N_REQUIRED], 100):
        raise RuntimeError("Three of clicked points 1-4 lie almost on one line: spread them out")
    if not well_spread(robot[:N_REQUIRED], 100):
        raise RuntimeError("Three of robot points 1-4 lie almost on one line: check the numbers")
    H, _ = cv2.findHomography(pixels, robot, 0)
    if H is None:
        raise RuntimeError("Calibration failed: check the points")
    return H


def errors_mm(H, pixels, robot):
    """Distance in mm between the predicted and the measured robot position of each point."""
    predicted = cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), H).reshape(-1, 2)
    return np.linalg.norm(predicted - robot, axis=1), predicted


def report(H, pixels, robot):
    fit_err, predicted = errors_mm(H, pixels, robot)
    print("\n  #   pixel (u, v)     measured (x, y) mm    calibrated (x, y) mm   error")
    for i in range(len(pixels)):
        print(f"  {i + 1}   ({pixels[i, 0]:4.0f}, {pixels[i, 1]:4.0f})    "
              f"({robot[i, 0]:7.1f}, {robot[i, 1]:7.1f})    "
              f"({predicted[i, 0]:7.1f}, {predicted[i, 1]:7.1f})    {fit_err[i]:5.2f} mm")
    result = {"fit_error_mm": fit_err.tolist()}

    if len(pixels) == N_REQUIRED:
        print("\nOnly four points: they always fit exactly, so the errors above say nothing.")
        print("Add a fifth check point next time, or use the test clicks below.")
        return result

    print(f"\nFit with all {len(pixels)} points: mean error {fit_err.mean():.2f} mm, "
          f"max {fit_err.max():.2f} mm")

    # The honest test: fit on points 1-4 only and predict the check point
    H4, _ = cv2.findHomography(pixels[:N_REQUIRED], robot[:N_REQUIRED], 0)
    check_err, check_pred = errors_mm(H4, pixels[N_REQUIRED:], robot[N_REQUIRED:])
    dx, dy = check_pred[0] - robot[N_REQUIRED]
    print(f"Check point 5, predicted from points 1-4 only: error {check_err[0]:.2f} mm "
          f"(dx = {dx:+.1f}, dy = {dy:+.1f} mm)")
    print("  -> expect errors of about this size inside the area of points 1-4.")
    result["check_point_error_mm"] = float(check_err[0])
    return result


def save_calibration(H, pixels, robot, source, errors):
    data = {
        "H": H.tolist(),
        "pixel_points": pixels.tolist(),
        "robot_points_mm": robot.tolist(),
        "image": source,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        **errors,
    }
    with open(CALIBRATION_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\nCalibration saved to {CALIBRATION_FILE}")


def test_clicks(image, pixels, H):
    """Click anywhere to see the robot coordinates of that pixel. Esc to finish."""
    clicked = []

    def on_mouse(event, u, v, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((u, v, *pixel_to_robot(H, u, v)))
            print(f"  pixel ({u}, {v}) -> X = {clicked[-1][2]:.1f} mm, Y = {clicked[-1][3]:.1f} mm")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print("Test: click points to see their robot coordinates. Esc to finish.")
    while True:
        view = draw_points(image, pixels, "Test: click to see robot X, Y.   Esc: finish")
        for u, v, x, y in clicked[-5:]:
            cv2.circle(view, (u, v), 4, (0, 255, 0), -1)
            cv2.putText(view, f"({x:.0f}, {y:.0f})", (u + 6, v + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Calibrate camera pixels to robot mm.")
    parser.add_argument("--camera", type=int, default=None, help="camera index")
    parser.add_argument("--image", help="use this image file instead of the camera")
    args = parser.parse_args()

    robot = ask_robot_points()

    if args.image:
        image = read_image(args.image)
        if image is None:
            sys.exit(f"Could not read {args.image}")
        source = args.image
    else:
        camera = choose_camera(args.camera)
        input("Move the robot out of the camera view, then press Enter to take the image...")
        image = capture_image(camera)
        source = IMAGE_FILE

    pixels = click_points(image, len(robot))
    if pixels is None:
        sys.exit("Cancelled, nothing saved.")

    try:
        H = compute_homography(pixels, robot)
    except RuntimeError as e:
        sys.exit(str(e))
    errors = report(H, pixels, robot)
    save_calibration(H, pixels, robot, source, errors)

    test_clicks(image, pixels, H)


if __name__ == "__main__":
    main()
