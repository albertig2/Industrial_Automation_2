"""The Tower of Hanoi's own values: the plates from parameters.json and the pins from pins.json.

The robot, table and safety values are shared with the pick-and-place task, in pick_and_place/settings.py.
Plate 0 is the smallest. Heights are flange heights with the cup pointing down, in mm.
"""
import json
import math
import sys
from pathlib import Path

HANOI_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(HANOI_FOLDER.parent / "pick_and_place"))
import settings  # noqa: E402

PARAMETERS_FILE = HANOI_FOLDER / "parameters.json"
PINS_FILE = HANOI_FOLDER / "pins.json"
PINS_IMAGE_FILE = HANOI_FOLDER / "pins_image.jpg"
LAST_IMAGE_FILE = HANOI_FOLDER / "last_image.jpg"
LAST_VIRTUAL_IMAGE_FILE = HANOI_FOLDER / "last_virtual_image.jpg"

with open(PARAMETERS_FILE, encoding="utf-8") as file:
    _parameters = json.load(file)

PLATE_WIDTHS = _parameters["plate_widths_mm"]
PLATE_HEIGHT = _parameters["plate_height_mm"]
NUMBER_OF_PLATES = len(PLATE_WIDTHS)
# Far enough apart that two of the largest plates can't touch, whatever their angle
MIN_PIN_SPACING = max(PLATE_WIDTHS) * math.sqrt(2) + 10
# The pick-and-place travel height grows with number_of_blocks, but the Hanoi tower is only a few
# plates tall, and lower down the arm reaches further. trajectory.py reads settings.TRAVEL_Z, so
# it is set here for this task.
settings.TRAVEL_Z = max(_parameters["min_travel_height_mm"], settings.TABLE_Z + NUMBER_OF_PLATES * PLATE_HEIGHT
                        + settings.TOOL_LENGTH + settings.CLEARANCE_ABOVE_STACK)
# A square the vision finds counts as a plate if its side is this close to the plate's width
PLATE_SIZE_TOLERANCE = 0.15

VIRTUAL_PLATES = _parameters["virtual_table"]["plates"]  # x, y, angle of the edges, smallest plate first
VIRTUAL_OBSTACLES = _parameters["virtual_table"]["obstacles"]  # x, y, radius


def plate_reach(plate):
    """How far a plate reaches from its centre, around a corner."""
    return PLATE_WIDTHS[plate] * math.sqrt(2) / 2


def pick_height(plates_on_pin):
    """The cup presses into the top plate of a pin that holds plates_on_pin plates."""
    return settings.TABLE_Z + plates_on_pin * PLATE_HEIGHT + settings.TOOL_LENGTH - settings.PRESS_DEPTH


def place_height(plates_on_pin):
    """Where to let go of a plate onto a pin that holds plates_on_pin plates, like settings.place_height."""
    return settings.TABLE_Z + (plates_on_pin + 1) * PLATE_HEIGHT + settings.TOOL_LENGTH + settings.RELEASE_GAP


def load_pins():
    if not PINS_FILE.exists():
        sys.exit(f"{PINS_FILE} is missing: run place_pins.py first")
    with open(PINS_FILE, encoding="utf-8") as file:
        return [tuple(pin) for pin in json.load(file)["pins_xy_mm"]]
