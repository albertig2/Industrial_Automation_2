"""All settings of the pick-and-place program.

The task parameters you change often are in parameters.json, next to this file:
    blocks   number_of_blocks, block_height_mm and block_width_mm (MEASURE), how deep the cup presses,
             how long to wait for the vacuum to grip and to release
    stack    position_xy_mm (where the stack is built, MEASURE), release_gap_mm,
             square_the_stack + orientation_deg: if square_the_stack is true, every block
             is turned while it is carried so its edges end up at orientation_deg from the
             robot X axis; if false, blocks keep the rotation they had on the table
    motion   rest_joint_angles_deg (MEASURE: out of the camera view), min_travel_height_mm,
             robot_speed_percent
    vision   camera_index and the TUNE values of vision.py
The fixed values of the robot, the table and the safety rules are below.
Units: mm, degrees and seconds. Robot poses are the FLANGE (tool 0 in DobotStudio).
"""
import json
from pathlib import Path

# ---------- files ----------
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
PARAMETERS_FILE = Path(__file__).resolve().parent / "parameters.json"
CALIBRATION_FILE = PROJECT_FOLDER / "calibration" / "calibration.json"
LAST_IMAGE_FILE = Path(__file__).resolve().parent / "last_image.jpg"

# ---------- connections ----------
ROBOT_IP = "192.168.5.1"
DASHBOARD_PORT = 29999
FEEDBACK_PORT = 30004            # only used by tools/read_robot_state.py
VACUUM_TOOL_OUTPUT = 1           # tool digital output that switches the suction cup

# ---------- robot, tool and table ----------
TOOL_LENGTH = 70                 # flange face to the end of the suction cup
TABLE_Z = 6                      # top of the mat in the robot base frame
CUP_POINTING_DOWN = (180, 0, 0)  # Rx, Ry, Rz of the flange when the cup points straight down

# ---------- safety limits (checked for every planned pose) ----------
# hardware (user manual): J1 ±360, J2 ±135, J3 ±154, J4 ±160, J5 ±173, J6 ±360
SAFE_JOINT_LIMITS = [(-350, 350), (-90, 90), (-150, 150), (-150, 150), (-150, 150), (-180, 180)]
ARM_CLEARANCE = 20               # joints and links must stay this far above the mat
CUP_CLEARANCE = 0                # the cup tip may touch the mat, never go into it
STACK_CLEARANCE = 20             # a carried block passes this far above the stack
MAX_CUP_HEIGHT = 350             # highest cup position needed for the task
MIN_RADIUS = 100                 # keep the wrist this far from the base axis
# closest the flange got to the base axis when jogging the real robot with the cup pointing down
# (2026-12-03: X 53.9, Y 193.0, Z 97.5 -> 200 mm). J1 turns the whole arm, so it holds in every direction.
MEASURED_MIN_CUP_RADIUS = 200
MIN_CUP_RADIUS = MEASURED_MIN_CUP_RADIUS + 10   # keep the flange and the cup this far from the base axis
MAX_REACH = 480                  # largest cup distance from the shoulder
MAX_ARRIVAL_ERROR = 2.0          # stop the task if the robot ends a move further than this from its waypoint

# ---------- task parameters, from parameters.json ----------
with open(PARAMETERS_FILE, encoding="utf-8") as file:
    _parameters = json.load(file)
_blocks, _stack = _parameters["blocks"], _parameters["stack"]
_motion, _vision = _parameters["motion"], _parameters["vision"]

NUMBER_OF_BLOCKS = _blocks["number_of_blocks"]
BLOCK_HEIGHT = _blocks["block_height_mm"]
BLOCK_WIDTH = _blocks["block_width_mm"]          # side of the square block, seen from above
PRESS_DEPTH = _blocks["press_depth_mm"]          # push the cup into the block top so it seals
GRIP_TIME = _blocks["grip_time_s"]               # wait with the vacuum on before lifting
RELEASE_TIME = _blocks["release_time_s"]         # wait with the vacuum off before lifting

STACK_POSITION_XY = tuple(_stack["position_xy_mm"])
SQUARE_THE_STACK = _stack["square_the_stack"]
STACK_ORIENTATION = _stack["orientation_deg"]
RELEASE_GAP = _stack["release_gap_mm"]           # release a block this far above the one below it

REST_JOINT_ANGLES = _motion["rest_joint_angles_deg"]
ROBOT_SPEED_PERCENT = _motion["robot_speed_percent"]   # speed of every move (MovJ and MovL)
# flange height for moving sideways: at least the minimum, and high enough that a carried
# block passes STACK_CLEARANCE above a full stack
TRAVEL_Z = max(_motion["min_travel_height_mm"],
               TABLE_Z + NUMBER_OF_BLOCKS * BLOCK_HEIGHT + TOOL_LENGTH + STACK_CLEARANCE)

CAMERA_INDEX = _vision["camera_index"]           # 0 = laptop webcam, 1 = camera above the table
BLOCK_AREA_PIXELS = tuple(_vision["block_area_pixels"])
MAT_HUE_RANGE = tuple(_vision["mat_hue_range"])  # hue of the green mat (OpenCV scale 0-180)
MAT_MIN_SATURATION = _vision["mat_min_saturation"]
CLEANUP_SIZE = _vision["cleanup_size_pixels"]    # opening/closing square: removes grid lines, fills pips


def pick_height():
    """Flange Z when the cup presses on top of a block lying on the mat."""
    return TABLE_Z + BLOCK_HEIGHT + TOOL_LENGTH - PRESS_DEPTH


def place_height(level):
    """Flange Z for putting a block on the stack. Level 0 is directly on the mat."""
    return TABLE_Z + (level + 1) * BLOCK_HEIGHT + TOOL_LENGTH + RELEASE_GAP
