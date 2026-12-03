"""The pick-and-place task as a list of (action, value) steps: planned and checked first, then run."""
import math
import sys
import time

import robot_model
import settings
import trajectory


def above_stack_pose():
    return trajectory.cup_down_pose(*settings.STACK_POSITION_XY, settings.TRAVEL_Z)


def leave_out_the_stack(blocks, block_positions):
    """Blocks already on the stack are seen by the camera too, after a failed pick."""
    kept = [(block, (x, y)) for block, (x, y) in zip(blocks, block_positions)
            # two squares can only touch when their centres are closer than their diagonal
            if math.dist((x, y), settings.STACK_POSITION_XY) >= math.sqrt(2) * settings.BLOCK_WIDTH]
    return [block for block, _ in kept], [position for _, position in kept]


def stop_if_blocks_are_wrong(block_positions, expected):
    if len(block_positions) != expected:
        sys.exit(f"Expected {expected} blocks away from the stack, found {len(block_positions)}: check the "
                 "picture (a block lying on the stack spot is not counted), and the vision values and "
                 "number_of_blocks in parameters.json")


def plan_task(block_positions, place_turns, first_level=0):
    above_stack = above_stack_pose()
    q_above_stack, reasons = robot_model.find_safe_joint_angles(*above_stack[:3])
    if q_above_stack is None:
        sys.exit("The pose above the stack is not safe: " + ", ".join(reasons))

    try:
        trajectory.check_joint_move_is_safe(
            trajectory.plan_joint_move(settings.REST_JOINT_ANGLES, q_above_stack))
        steps = [("joint move to pose", above_stack)]
        pose, q = above_stack, q_above_stack

        for level, ((x, y), turn) in enumerate(zip(block_positions, place_turns), start=first_level):
            pick = trajectory.cup_down_pose(x, y, settings.pick_height())
            place = trajectory.cup_down_pose(*settings.STACK_POSITION_XY, settings.place_height(level), rz=turn)

            to_pick = trajectory.plan_path(pose, pick)
            q = trajectory.check_path_is_safe(to_pick, q)
            steps += [("follow path", to_pick), ("vacuum on", None)]

            # Split at the lift, where a block that isn't held is noticed. From there the way back
            # is the checked line to above the stack and the checked joint move to rest.
            carry = trajectory.plan_path(pick, place)
            q = trajectory.check_path_is_safe(carry, q)
            steps += [("follow path", carry[:2]), ("check block is held", above_stack),
                      ("follow path", carry[1:]), ("vacuum off", None)]
            pose = place

        path = trajectory.plan_path(pose, above_stack)
        q = trajectory.check_path_is_safe(path, q)
        trajectory.check_joint_move_is_safe(trajectory.plan_joint_move(q, settings.REST_JOINT_ANGLES))
        steps += [("follow path", path), ("joint move to angles", settings.REST_JOINT_ANGLES)]
    except trajectory.UnsafePathError as problem:
        sys.exit(f"Unsafe plan, nothing moved: {problem}")
    return steps


def run_task(robot, steps):
    """Returns how many blocks were placed. Stops early, back at rest, if a block isn't lifted."""
    placed = 0
    try:
        for action, value in steps:
            print(f"- {action}")
            if action == "joint move to pose":
                robot.move_to_pose(value)
            elif action == "joint move to angles":
                robot.move_to_joint_angles(value)
            elif action == "follow path":
                trajectory.follow_path(value, robot)
            elif action == "vacuum on":
                robot.set_vacuum(True)
                time.sleep(settings.GRIP_TIME)
            elif action == "check block is held" and not robot.is_holding_block():
                print("The block was not lifted: back to rest for a new picture")
                robot.set_vacuum(False)
                robot.move_in_straight_line(value)
                robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)
                return placed
            elif action == "vacuum off":
                robot.set_vacuum(False)
                time.sleep(settings.RELEASE_TIME)
                placed += 1
    finally:
        robot.set_vacuum(False)
    return placed
