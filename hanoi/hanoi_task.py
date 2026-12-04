"""The Tower of Hanoi task: first the plates spread on the mat are stacked on pin 1, then the tower
is moved to pin 3. Every move is planned and checked before the robot moves, then run.

Once the tower is built, the robot knows how many plates are on each pin from the moves it makes.
"""
import math
import sys
import time
from typing import NamedTuple

import numpy as np

import hanoi_settings
import robot_model
import settings
import trajectory


class Move(NamedTuple):
    plate: int
    description: str
    pick: np.ndarray
    place: np.ndarray


class PlannedMove(NamedTuple):
    move: Move
    to_pick: np.ndarray  # from where the last move ended, down onto the plate
    carry: np.ndarray  # from the plate, up, across and down to where it goes


def stop_if_plates_are_in_the_way(plates, first_pin):
    """The largest plate goes on pin 1 first, so no other plate may lie where it will be."""
    largest = plates[0]
    for plate in plates[1:]:
        distance = math.dist((plate.x, plate.y), first_pin)
        too_close = hanoi_settings.plate_reach(largest.plate) + hanoi_settings.plate_reach(plate.plate)
        if distance < too_close:
            sys.exit(f"The {hanoi_settings.PLATE_WIDTHS[plate.plate]} mm plate is {distance:.0f} mm from pin 1, "
                     f"where the tower is built: move it at least {too_close:.0f} mm away")


def building_moves(plates, first_pin):
    """Largest first, each turned so the tower ends up square."""
    moves = []
    for level, plate in enumerate(plates):
        pick = trajectory.cup_down_pose(plate.x, plate.y, hanoi_settings.pick_height(1))
        place = trajectory.cup_down_pose(*first_pin, hanoi_settings.place_height(level), rz=plate.turn)
        description = f"plate {hanoi_settings.PLATE_WIDTHS[plate.plate]} mm from the mat to pin 1"
        moves.append(Move(plate.plate, description, pick, place))
    return moves


def hanoi_moves(plates, from_pin, to_pin, spare_pin):
    """The (from_pin, to_pin) moves that take a tower of this many plates from one pin to another."""
    if plates == 0:
        return []
    return (hanoi_moves(plates - 1, from_pin, spare_pin, to_pin)
            + [(from_pin, to_pin)]
            + hanoi_moves(plates - 1, spare_pin, to_pin, from_pin))


def solving_moves(pins, pin_moves):
    """The tower starts on the first pin. The plates keep their turn, so the cup doesn't turn."""
    plates_on_pins = [list(reversed(range(hanoi_settings.NUMBER_OF_PLATES))), [], []]
    moves = []
    for from_pin, to_pin in pin_moves:
        plate = plates_on_pins[from_pin][-1]
        if plates_on_pins[to_pin] and plates_on_pins[to_pin][-1] < plate:
            sys.exit(f"Moving from pin {from_pin + 1} to pin {to_pin + 1} would put a bigger plate on a smaller one")
        pick = trajectory.cup_down_pose(*pins[from_pin], hanoi_settings.pick_height(len(plates_on_pins[from_pin])))
        place = trajectory.cup_down_pose(*pins[to_pin], hanoi_settings.place_height(len(plates_on_pins[to_pin])))
        plates_on_pins[to_pin].append(plates_on_pins[from_pin].pop())
        description = f"plate {hanoi_settings.PLATE_WIDTHS[plate]} mm from pin {from_pin + 1} to pin {to_pin + 1}"
        moves.append(Move(plate, description, pick, place))
    return moves


def plan_moves(moves, obstacles):
    """Returns the planned moves and the path up from the last plate. Stops before anything moves
    if any of it is unsafe."""
    above_first_plate = trajectory.cup_down_pose(*moves[0].pick[:2], settings.TRAVEL_Z)
    q, reasons = robot_model.find_safe_joint_angles(*above_first_plate[:3])
    if q is None:
        sys.exit("The pose above the first plate is not safe: " + ", ".join(reasons))

    planned_moves = []
    try:
        trajectory.check_joint_move_is_safe(trajectory.plan_joint_move(settings.REST_JOINT_ANGLES, q), obstacles)
        pose = above_first_plate
        for move in moves:
            to_pick = trajectory.plan_path(pose, move.pick, obstacles)
            q = trajectory.check_path_is_safe(to_pick, q, obstacles)
            carry = trajectory.plan_path(move.pick, move.place, obstacles)
            # If the plate isn't lifted after the last try, the robot goes to rest from above it
            q_above_plate = trajectory.check_path_is_safe(carry[:2], q, obstacles)
            trajectory.check_joint_move_is_safe(
                trajectory.plan_joint_move(q_above_plate, settings.REST_JOINT_ANGLES), obstacles)
            q = trajectory.check_path_is_safe(carry[1:], q_above_plate, obstacles)
            planned_moves.append(PlannedMove(move, to_pick, carry))
            pose = move.place

        up_from_last_plate = trajectory.plan_path(pose, trajectory.cup_down_pose(*pose[:2], settings.TRAVEL_Z))
        q = trajectory.check_path_is_safe(up_from_last_plate, q, obstacles)
        trajectory.check_joint_move_is_safe(trajectory.plan_joint_move(q, settings.REST_JOINT_ANGLES), obstacles)
    except trajectory.UnsafePathError as problem:
        sys.exit(f"Unsafe plan, nothing moved: {problem}")
    return planned_moves, up_from_last_plate


def lift_plate(robot, straight_up):
    """Grips and lifts the plate along straight_up. If it isn't held, goes back down the same line
    and tries again. Returns False if it still isn't held after the last try."""
    for attempt in range(1, settings.MAX_FAILED_PICKS + 1):
        robot.set_vacuum(True)
        time.sleep(settings.GRIP_TIME)
        trajectory.follow_path(straight_up, robot)
        if robot.is_holding_block():
            return True
        robot.set_vacuum(False)
        if attempt < settings.MAX_FAILED_PICKS:
            print("  the plate was not lifted: trying again")
            trajectory.follow_path(straight_up[::-1], robot)
    return False


def run_moves(robot, planned_moves, up_from_last_plate):
    robot.move_to_pose(planned_moves[0].to_pick[0])
    try:
        for number, (move, to_pick, carry) in enumerate(planned_moves, start=1):
            print(f"Move {number} of {len(planned_moves)}: {move.description}")
            trajectory.follow_path(to_pick, robot)
            if not lift_plate(robot, carry[:2]):
                robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)
                sys.exit(f"The {hanoi_settings.PLATE_WIDTHS[move.plate]} mm plate was not lifted after "
                         f"{settings.MAX_FAILED_PICKS} tries: stopped at move {number}")
            trajectory.follow_path(carry[1:], robot)
            robot.set_vacuum(False)
            time.sleep(settings.RELEASE_TIME)
        trajectory.follow_path(up_from_last_plate, robot)
    finally:
        robot.set_vacuum(False)
    robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)
