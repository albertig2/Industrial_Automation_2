"""Pick and place: find the blocks on the mat with the camera and stack them in a corner.

Run from this folder:
    py main.py                     simulation: picture from the camera, fake robot
    py main.py --image photo.jpg   simulation with a saved picture
    py main.py --robot             the real robot (asks before every movement starts)

Flow:
    1. robot to the rest pose (out of the camera view)
    2. picture -> blocks in pixels -> blocks in robot mm (calibration)
    3. plan every move of the task and check every point of every path for collisions
    4. run the plan: for each block, path to it, vacuum on, path to the stack, vacuum off
    5. back to the rest pose
"""
import argparse
import math
import sys
import time

import matplotlib.pyplot as plt

import block_alignment
import camera
import coordinates
import robot_interface
import robot_model
import settings
import trajectory
import vision


def main():
    arguments = read_command_line()

    robot = connect_to_robot(arguments.robot)
    robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)

    image = get_picture(arguments)
    H = coordinates.load_calibration()
    blocks = vision.find_blocks(image)
    block_positions = [coordinates.pixel_to_robot(H, block.u, block.v) for block in blocks]
    print_found_blocks(block_positions)
    vision.show_found_blocks(image, blocks, block_positions)
    plt.show()
    stop_if_blocks_are_wrong(block_positions)

    if settings.SQUARE_THE_STACK:
        place_turns = [block_alignment.rotation_to_square_the_stack(block, H, settings.STACK_ORIENTATION)
                       for block in blocks]
    else:
        place_turns = [0] * len(blocks)

    steps = plan_task(block_positions, place_turns)
    paths = [value for action, value in steps if action == "follow path"]
    straight_moves = sum(len(waypoints) - 1 for waypoints in paths)
    print(f"Plan: {len(paths)} paths, {straight_moves} straight moves, every point checked safe")
    trajectory.plot_planned_paths(paths, block_positions)
    plt.show()

    if arguments.robot and not ask_yes_no("Clear the table, emergency stop at hand. Start the task?"):
        sys.exit("Nothing moved.")
    run_task(robot, steps)
    print("Done: the blocks are stacked and the robot is back at rest.")


def read_command_line():
    parser = argparse.ArgumentParser(description="Find the blocks and stack them in a corner.")
    parser.add_argument("--robot", action="store_true", help="use the real robot (default: simulation)")
    parser.add_argument("--image", help="use this picture instead of the camera")
    parser.add_argument("--camera", type=int, default=settings.CAMERA_INDEX, help="camera index")
    return parser.parse_args()


def connect_to_robot(use_real_robot):
    if not use_real_robot:
        print("Simulation: no robot is used.")
        return robot_interface.FakeRobot()
    if not ask_yes_no("The robot will move to its rest pose. Is the area clear?"):
        sys.exit("Nothing moved.")
    return robot_interface.RealRobot()


def get_picture(arguments):
    if arguments.image:
        image = camera.read_image(arguments.image)
        if image is None:
            sys.exit(f"Could not read {arguments.image}")
        return image
    image = camera.take_picture(arguments.camera)
    camera.save_image(settings.LAST_IMAGE_FILE, image)
    print(f"Picture saved to {settings.LAST_IMAGE_FILE}")
    return image


def print_found_blocks(block_positions):
    print(f"Found {len(block_positions)} block(s):")
    for number, (x, y) in enumerate(block_positions, start=1):
        print(f"  {number}: X = {x:7.1f} mm, Y = {y:7.1f} mm")


def stop_if_blocks_are_wrong(block_positions):
    if len(block_positions) != settings.NUMBER_OF_BLOCKS:
        sys.exit(f"Expected {settings.NUMBER_OF_BLOCKS} blocks: check the picture, and the vision values "
                 "and number_of_blocks in parameters.json")
    for number, (x, y) in enumerate(block_positions, start=1):
        if not robot_model.is_in_task_area(x, y):
            sys.exit(f"Block {number} at ({x:.0f}, {y:.0f}) is outside the task area "
                     f"X {settings.TASK_AREA_X}, Y {settings.TASK_AREA_Y}: move it closer")
        # two squares can only touch when their centres are closer than their diagonal
        if math.dist((x, y), settings.STACK_POSITION_XY) < math.sqrt(2) * settings.BLOCK_WIDTH:
            sys.exit(f"Block {number} at ({x:.0f}, {y:.0f}) lies where the stack is built "
                     f"{settings.STACK_POSITION_XY}: move the block, or the stack in parameters.json")


def plan_task(block_positions, place_turns):
    """Every move of the task in order, as a list of (action, value) steps.

    Every pose of every move is checked with the robot model here, before the
    robot moves at all. An unsafe move stops the program with the reason.
    """
    above_stack = trajectory.cup_down_pose(*settings.STACK_POSITION_XY, settings.TRAVEL_Z)
    q_above_stack, reasons = robot_model.find_safe_joint_angles(*above_stack[:3])
    if q_above_stack is None:
        sys.exit("The pose above the stack is not safe: " + ", ".join(reasons))

    try:
        trajectory.check_joint_move_is_safe(
            trajectory.plan_joint_move(settings.REST_JOINT_ANGLES, q_above_stack))
        steps = [("joint move to pose", above_stack)]
        pose, q = above_stack, q_above_stack

        for level, ((x, y), turn) in enumerate(zip(block_positions, place_turns)):
            pick = trajectory.cup_down_pose(x, y, settings.pick_height())
            place = trajectory.cup_down_pose(*settings.STACK_POSITION_XY, settings.place_height(level), rz=turn)
            for goal, vacuum in [(pick, "vacuum on"), (place, "vacuum off")]:
                path = trajectory.plan_path(pose, goal)
                q = trajectory.check_path_is_safe(path, q)
                steps += [("follow path", path), (vacuum, None)]
                pose = goal

        path = trajectory.plan_path(pose, above_stack)
        q = trajectory.check_path_is_safe(path, q)
        trajectory.check_joint_move_is_safe(trajectory.plan_joint_move(q, settings.REST_JOINT_ANGLES))
        steps += [("follow path", path), ("joint move to angles", settings.REST_JOINT_ANGLES)]
    except trajectory.UnsafePathError as problem:
        sys.exit(f"Unsafe plan, nothing moved: {problem}")
    return steps


def run_task(robot, steps):
    """Carry out the planned steps. The vacuum is always switched off at the end, also after an error."""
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
            elif action == "vacuum off":
                robot.set_vacuum(False)
                time.sleep(settings.RELEASE_TIME)
    finally:
        robot.set_vacuum(False)


def ask_yes_no(question):
    return input(f"{question} [y/N] ").strip().lower() == "y"


if __name__ == "__main__":
    main()
