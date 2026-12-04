"""The pick-and-place task as a list of (action, value) steps: planned and checked first, then run."""
import math
import time

import numpy as np

import robot_model
import settings
import trajectory


class TaskStopped(Exception):
    """The task can't go on; the message says why."""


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
        raise TaskStopped(f"expected between 1 and {blocks_left} blocks away from the stack, found "
                          f"{len(block_positions)}: check the picture (a block lying on the stack spot is not "
                          "counted), and the vision values and number_of_blocks in parameters.json")


def plan_task(block_positions, place_turns, obstacles, first_level, tallest_possible_tower):
    """Returns the steps, and the blocks left out as {block number: reason}, numbered from 1 as in
    the printout. A block the robot can't reach safely is left where it is, and the rest are still
    stacked. tallest_possible_tower is how many blocks may lie under the top block of a square.
    Raises TaskStopped if the moves between rest and the stack themselves are unsafe."""
    above_stack = above_stack_pose()
    q_above_stack = joint_angles_above_stack(obstacles)

    # Joint angles rather than a pose, so the robot turns the way that was checked
    steps = [("joint move to angles", q_above_stack)]
    pose, q = above_stack, q_above_stack
    level = first_level
    left_out = {}
    for number, ((x, y), turn) in enumerate(zip(block_positions, place_turns), start=1):
        pick = trajectory.cup_down_pose(x, y, settings.PICK_HEIGHT)
        place = trajectory.cup_down_pose(*settings.STACK_POSITION_XY, settings.place_height(level), rz=turn)
        try:
            block_steps, q = plan_one_block(number, pose, q, pick, place, obstacles, tallest_possible_tower)
        except trajectory.UnsafePathError as problem:
            print(f"Leaving block {number} at ({x:.0f}, {y:.0f}) mm where it is: {problem}")
            left_out[number] = str(problem)
            continue
        steps += block_steps
        pose = place
        level += 1

    try:
        path = trajectory.plan_path(pose, above_stack, obstacles)
        q = trajectory.check_path_is_safe(path, q, obstacles)
        trajectory.check_joint_move_is_safe(trajectory.plan_joint_move(q, settings.REST_JOINT_ANGLES), obstacles)
    except trajectory.UnsafePathError as problem:
        raise TaskStopped(f"the way back from the stack to rest is not safe: {problem}")
    steps += [("follow path", path), ("joint move to angles", settings.REST_JOINT_ANGLES)]
    return steps, left_out


def both_ways_round(q):
    """q, and q with the base turned a full turn the other way round to the same place, the
    smaller turn from rest first."""
    rest_base_angle = settings.REST_JOINT_ANGLES[0]
    other_way = np.array(q, dtype=float)
    other_way[0] += 360 if q[0] < rest_base_angle else -360
    return sorted([np.array(q, dtype=float), other_way], key=lambda option: abs(option[0] - rest_base_angle))


def joint_angles_above_stack(obstacles):
    """The joint angles above the stack, reached from rest by a safe joint move. The base can turn
    either way round to get there (joint 1 turns ±350 degrees), so if the shorter turn crosses an
    obstacle the other one is tried."""
    q, reasons = robot_model.find_safe_joint_angles(*above_stack_pose()[:3])
    if q is None:
        raise TaskStopped("the pose above the stack is not safe: " + ", ".join(reasons))
    # Then no way round helps, so this is the clearer reason to give
    if not trajectory.arm_is_clear_of_obstacles(trajectory.arm_points_from_above(q), obstacles):
        raise TaskStopped("the arm reaching over the stack would cross an obstacle: move the stack or the obstacle")
    problems = []
    for q_option in both_ways_round(q):
        try:
            trajectory.check_joint_move_is_safe(
                trajectory.plan_joint_move(settings.REST_JOINT_ANGLES, q_option), obstacles)
        except trajectory.UnsafePathError as problem:
            problems.append(str(problem))
            continue
        if problems:
            # Seen from above, a growing joint 1 angle turns the arm anticlockwise
            way = "clockwise" if q_option[0] < settings.REST_JOINT_ANGLES[0] else "anticlockwise"
            print(f"The shorter turn to the stack is blocked, so the base turns {way} instead "
                  f"(joint 1 from {settings.REST_JOINT_ANGLES[0]:.0f} to {q_option[0]:.0f} degrees)")
        return q_option
    raise TaskStopped("the move from rest to above the stack is not safe either way round: " + "; ".join(problems))


def stop_because_no_block_can_be_reached(left_out):
    reasons = "".join(f"\n  block {number}: {reason}" for number, reason in left_out.items())
    raise TaskStopped("none of the blocks left can be reached safely:" + reasons)


def plan_one_block(number, pose, q, pick, place, obstacles, tallest_possible_tower):
    """The steps from pose to block number and on to the stack, and the joint angles at the end."""
    # Checked first, as otherwise the planner only finds that it has no way to get there
    distance_from_base = math.hypot(*pick[:2])
    if distance_from_base < settings.MIN_CUP_RADIUS:
        raise trajectory.UnsafePathError(f"it is {distance_from_base:.0f} mm from the robot's base axis, and the "
                                         f"cup must stay {settings.MIN_CUP_RADIUS} mm away")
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
              ("follow path", carry[1:]), ("vacuum off", number)]
    return steps, q


def planned_cup_paths(steps):
    """Where the cup tip goes through the planned steps, as (label, points) parts: from rest to
    above the stack, one part per block, and back to rest. The way back after a failed pick is left out."""
    joint_move_to_stack = trajectory.plan_joint_move(settings.REST_JOINT_ANGLES, steps[0][1])
    rest_to_stack = np.array([robot_model.arm_points(q)[-1] for q in joint_move_to_stack])
    parts = [("rest to above the stack", rest_to_stack)]
    points = [rest_to_stack[-1]]
    for action, value in steps[1:]:
        if action == "follow path":
            points += list(value[:, :3] - [0, 0, settings.TOOL_LENGTH])
        elif action == "feel for the top":
            pick, _ = value
            points.append(pick[:3] - [0, 0, settings.TOOL_LENGTH])
        elif action == "vacuum off":
            parts.append((f"block {value}", np.array(points)))
            points = [points[-1]]
    # Above the stack the arm has the same joint angles as when it came, so it goes back the same way
    parts.append(("back to rest", np.vstack([points, rest_to_stack[::-1]])))
    return parts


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
            if action == "joint move to angles":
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
