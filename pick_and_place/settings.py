"""Fixed settings of the robot, table and safety limits, plus the task parameters from parameters.json.

Units are mm, degrees and seconds. Robot poses are flange poses (tool 0 in DobotStudio).
"""
import json
from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
PARAMETERS_FILE = Path(__file__).resolve().parent / "parameters.json"
CALIBRATION_FILE = PROJECT_FOLDER / "calibration" / "calibration.json"
LAST_IMAGE_FILE = Path(__file__).resolve().parent / "last_image.jpg"

ROBOT_IP = "192.168.5.1"
DASHBOARD_PORT = 29999
FEEDBACK_PORT = 30004
VACUUM_TOOL_OUTPUT = 1
VACUUM_SENSOR_TOOL_INPUT = 1

TOOL_LENGTH = 70
TABLE_Z = 6
CUP_POINTING_DOWN = (180, 0, 0)

# The hardware limits from the manual are J1 ±360, J2 ±135, J3 ±154, J4 ±160, J5 ±173, J6 ±360.
SAFE_JOINT_LIMITS = [(-350, 350), (-90, 90), (-150, 150), (-150, 150), (-150, 150), (-180, 180)]
ARM_CLEARANCE_ABOVE_MAT = 20
CUP_CLEARANCE_ABOVE_MAT = 0
CLEARANCE_ABOVE_STACK = 20
MAX_CUP_HEIGHT = 350
MIN_WRIST_RADIUS = 100
# Measured by jogging the robot with the cup pointing down (X 53.9, Y 193.0, Z 97.5 on 2026-12-03).
# J1 turns the whole arm, so the same radius holds in every direction.
MEASURED_MIN_CUP_RADIUS = 200
MIN_CUP_RADIUS = MEASURED_MIN_CUP_RADIUS + 10
MAX_REACH_FROM_SHOULDER = 480
MAX_ARRIVAL_ERROR = 2.0
MAX_FAILED_PICKS = 3

with open(PARAMETERS_FILE, encoding="utf-8") as file:
    _parameters = json.load(file)
_blocks, _stack = _parameters["blocks"], _parameters["stack"]
_motion, _vision = _parameters["motion"], _parameters["vision"]

NUMBER_OF_BLOCKS = _blocks["number_of_blocks"]
BLOCK_HEIGHT = _blocks["block_height_mm"]
BLOCK_WIDTH = _blocks["block_width_mm"]
PRESS_DEPTH = _blocks["press_depth_mm"]
GRIP_TIME = _blocks["grip_time_s"]
RELEASE_TIME = _blocks["release_time_s"]

STACK_POSITION_XY = tuple(_stack["position_xy_mm"])
SQUARE_THE_STACK = _stack["square_the_stack"]
STACK_ORIENTATION = _stack["orientation_deg"]
RELEASE_GAP = _stack["release_gap_mm"]

REST_JOINT_ANGLES = _motion["rest_joint_angles_deg"]
ROBOT_SPEED_PERCENT = _motion["robot_speed_percent"]
TRAVEL_Z = max(_motion["min_travel_height_mm"],
               TABLE_Z + NUMBER_OF_BLOCKS * BLOCK_HEIGHT + TOOL_LENGTH + CLEARANCE_ABOVE_STACK)

CAMERA_INDEX = _vision["camera_index"]  # 0 is the laptop webcam, 1 the camera above the table
BLOCK_AREA_PIXELS = tuple(_vision["block_area_pixels"])
MAT_HUE_RANGE = tuple(_vision["mat_hue_range"])  # OpenCV hue scale, 0-180
MAT_MIN_SATURATION = _vision["mat_min_saturation"]
CLEANUP_SIZE = _vision["cleanup_size_pixels"]


def pick_height():
    return TABLE_Z + BLOCK_HEIGHT + TOOL_LENGTH - PRESS_DEPTH


def place_height(level):
    """Level 0 is directly on the mat."""
    return TABLE_Z + (level + 1) * BLOCK_HEIGHT + TOOL_LENGTH + RELEASE_GAP
