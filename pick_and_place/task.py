"""The pick-and-place task as a list of (action, value) steps: planned and checked first, then run."""
import math
import sys
import time

import numpy as np

import robot_model
import settings
import trajectory


def above_stack_pose():
    return trajectory.cup_down_pose(*settings.STACK_POSITION_XY, settings.TRAVEL_Z)


def is_on_the_stack(x, y):
    # two squares can only touch when their centres are closer than their diagonal
    return math.dist((x, y), settings.STACK_POSITION_XY) < math.sqrt(2) * settings.BLOCK_WIDTH


def leave_out_the_stack(blocks, block_positions, obstacles):
    """The camera sees the stack too once blocks are on it. A tall stack can look bigger than a
    block, so it may also be found as an obstacle."""
    kept = [(block, (x, y)) for block, (x, y) in zip(blocks, block_positions) if not is_on_the_stack(x, y)]
    obstacles = [(x, y, radius) for x, y, radius in obstacles if not is_on_the_stack(x, y)]
    return [block for block, _ in kept], [position for _, position in kept], obstacles


def stop_if_blocks_are_wrong(block_positions, blocks_left):
    # Fewer squares than blocks is fine: a tower of blocks is seen as one square
    if not 1 <= len(block_positions) <= blocks_left:
        sys.exit(f"Expected between 1 and {blocks_left} blocks away from the stack, found {len(block_positions)}: "
                 "check the picture (a block lying on the stack spot is not counted), and the vision values "
                 "and number_of_blocks in parameters.json")


def plan_task(block_positions, place_turns, obstacles, first_level, tallest_possible_tower):
    """Returns the steps and the positions of the blocks left out. A block the robot can't reach
    safely is left where it is, and the rest are still stacked. tallest_possible_tower is how many
    blocks may lie under the top block of a square."""
    above_stack = above_stack_pose()
    q_above_stack, reasons = robot_model.find_safe_joint_angles(*above_stack[:3])
    if q_above_stack is None:
        sys.exit("The pose above the stack is not safe: " + ", ".join(reasons))
    try:
        trajectory.check_joint_move_is_safe(
            trajectory.plan_joint_move(settings.REST_JOINT_ANGLES, q_above_stack), obstacles)
    except trajectory.UnsafePathError as problem:
        sys.exit(f"Unsafe plan, nothing moved: {problem}")

    steps = [("joint move to pose", above_stack)]
    pose, q = above_stack, q_above_stack
    level = first_level
    left_out = []
    for (x, y), turn in zip(block_positions, place_turns):
        pick = trajectory.cup_down_pose(x, y, settings.PICK_HEIGHT)
        place = trajectory.cup_down_pose(*settings.STACK_POSITION_XY, settings.place_height(level), rz=turn)
        try:
            block_steps, q = plan_one_block(pose, q, pick, place, obstacles, tallest_possible_tower)
        except trajectory.UnsafePathError as problem:
            print(f"Leaving the block at ({x:.0f}, {y:.0f}) mm where it is: {problem}")
            left_out.append((x, y))
            continue
        steps += block_steps
        pose = place
        level += 1

    try:
        path = trajectory.plan_path(pose, above_stack, obstacles)
        q = trajectory.check_path_is_safe(path, q, obstacles)
        trajectory.check_joint_move_is_safe(trajectory.plan_joint_move(q, settings.REST_JOINT_ANGLES), obstacles)
    except trajectory.UnsafePathError as problem:
        sys.exit(f"Unsafe plan, nothing moved: {problem}")
    steps += [("follow path", path), ("joint move to angles", settings.REST_JOINT_ANGLES)]
    return steps, left_out


def plan_one_block(pose, q, pick, place, obstacles, tallest_possible_tower):
    """The steps from pose to the block and on to the stack, and the joint angles at the end."""
    # The path is checked all the way down to a single block, so feeling for the top of a
    # taller tower only uses points on its last, vertical line
    to_pick = trajectory.plan_path(pose, pick, obstacles)
    q = trajectory.check_path_is_safe(to_pick, q, obstacles)
    steps = [("follow path", to_pick[:-1]), ("feel for the top", (pick, tallest_possible_tower))]

    # If the block isn't held after the lift, the way back is the carry path to above the
    # stack, all of it checked, and then the checked joint move to rest
    carry = trajectory.plan_path(pick, place, obstacles)
    q = trajectory.check_path_is_safe(carry, q, obstacles)
    back_to_above_stack = np.vstack([carry[1:-1], above_stack_pose()])
    steps += [("follow path", carry[:2]), ("check block is held", back_to_above_stack),
              ("follow path", carry[1:]), ("vacuum off", None)]
    return steps, q


def feel_for_the_top(robot, pick, tallest_possible_tower):
    """Step down one block height at a time from the tallest possible tower, until the cup seals."""
    robot.set_vacuum(True)
    for level in range(tallest_possible_tower, -1, -1):
        robot.move_in_straight_line(pick + [0, 0, level * settings.BLOCK_HEIGHT, 0, 0, 0])
        time.sleep(settings.GRIP_TIME)
        if robot.is_holding_block():
            print(f"  felt the top at level {level}: a tower of {level + 1} block(s)")
            return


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
            elif action == "feel for the top":
                feel_for_the_top(robot, *value)
            elif action == "check block is held" and not robot.is_holding_block():
                print("The block was not lifted: back to rest for a new picture")
                robot.set_vacuum(False)
                trajectory.follow_path(value, robot)
                robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)
                return placed
            elif action == "vacuum off":
                robot.set_vacuum(False)
                time.sleep(settings.RELEASE_TIME)
                placed += 1
    finally:
        robot.set_vacuum(False)
    return placed
