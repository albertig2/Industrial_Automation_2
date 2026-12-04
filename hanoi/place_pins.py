"""Set the three pins of the Tower of Hanoi by clicking them on a camera picture.

How to use it:
  1. Put the robot at rest, out of the camera's view, and run uv run python place_pins.py
     (or add --image file.jpg to click on a saved picture instead).
  2. Click pin 1, where the tower starts, then pin 2, then pin 3, where it ends. Backspace or
     right-click undoes, Enter accepts and Esc cancels.
  3. The pins are checked: the cup must reach every height a plate can be at, and the pins must
     be far enough apart that the largest plates can't touch. Then they are saved to pins.json,
     which main.py reads.
"""
import argparse
import itertools
import json
import math
import os
import sys

import hanoi_settings

sys.path.insert(0, str(hanoi_settings.HANOI_FOLDER.parent / "calibration"))
import camera                          # noqa: E402
import coordinates                     # noqa: E402
import robot_model                     # noqa: E402
import settings                        # noqa: E402
from calibrate_camera import click_points  # noqa: E402

NUMBER_OF_PINS = 3


def heights_the_cup_goes_to():
    plates = hanoi_settings.NUMBER_OF_PLATES
    picks = [hanoi_settings.pick_height(on_pin) for on_pin in range(1, plates + 1)]
    places = [hanoi_settings.place_height(on_pin) for on_pin in range(plates)]
    return picks + places + [settings.TRAVEL_Z]


def problems_with_pins(pins):
    problems = []
    for number, (x, y) in enumerate(pins, start=1):
        for z in heights_the_cup_goes_to():
            q, reasons = robot_model.find_safe_joint_angles(x, y, z)
            if q is None:
                problems.append(f"pin {number} at ({x:.0f}, {y:.0f}) mm: the cup can't go to {z:.0f} mm, "
                                + ", ".join(reasons))
                break
    for (number_a, pin_a), (number_b, pin_b) in itertools.combinations(enumerate(pins, start=1), 2):
        distance = math.dist(pin_a, pin_b)
        if distance < hanoi_settings.MIN_PIN_SPACING:
            problems.append(f"pins {number_a} and {number_b} are {distance:.0f} mm apart, "
                            f"less than {hanoi_settings.MIN_PIN_SPACING:.0f} mm")
    return problems


def save_pins(pins, pixels, picture_file):
    with open(hanoi_settings.PINS_FILE, "w", encoding="utf-8") as file:
        json.dump({"pins_xy_mm": [[round(x, 1), round(y, 1)] for x, y in pins],
                   "pixels": [[round(float(u), 1), round(float(v), 1)] for u, v in pixels],
                   # Relative, so the file still works on another computer
                   "picture": os.path.relpath(picture_file, hanoi_settings.HANOI_FOLDER)}, file, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Click the three Hanoi pins on a camera picture.")
    parser.add_argument("--image", help="click on this picture instead of taking a new one")
    arguments = parser.parse_args()

    if arguments.image:
        image = camera.read_image(arguments.image)
        if image is None:
            sys.exit(f"Could not read {arguments.image}")
        picture_file = arguments.image
    else:
        image = camera.take_picture()
        camera.save_image(hanoi_settings.PINS_IMAGE_FILE, image)
        picture_file = hanoi_settings.PINS_IMAGE_FILE

    H = coordinates.load_calibration()
    pixels = click_points(image, NUMBER_OF_PINS)
    if pixels is None:
        sys.exit("Cancelled, nothing saved.")
    pins = [coordinates.pixel_to_robot(H, u, v) for u, v in pixels]
    for number, (x, y) in enumerate(pins, start=1):
        print(f"  pin {number}: X = {x:7.1f} mm, Y = {y:7.1f} mm")

    problems = problems_with_pins(pins)
    if problems:
        sys.exit("Not saved, click the pins again:\n  " + "\n  ".join(problems))
    save_pins(pins, pixels, picture_file)
    print(f"Saved to {hanoi_settings.PINS_FILE}")


if __name__ == "__main__":
    main()
