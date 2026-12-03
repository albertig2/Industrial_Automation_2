import argparse
import sys

import matplotlib.pyplot as plt

import block_alignment
import camera
import coordinates
import robot_interface
import settings
import task
import trajectory
import vision

parser = argparse.ArgumentParser(description="Find the blocks and stack them in a corner.")
parser.add_argument("--image", help="use this picture instead of the camera")
parser.add_argument("--camera", type=int, default=settings.CAMERA_INDEX, help="camera index")
arguments = parser.parse_args()

robot = robot_interface.connect_to_robot()

H = coordinates.load_calibration()

stacked = 0
failed_picks = 0
first_round = True

while stacked < settings.NUMBER_OF_BLOCKS:
    # Out of the camera's view before the picture
    robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)

    # A retry needs a fresh picture, so the --image file is only used the first time
    image = camera.get_picture(arguments.image if first_round else None, arguments.camera)

    blocks = vision.find_blocks(image)

    block_positions = [coordinates.pixel_to_robot(H, block.u, block.v) for block in blocks]

    blocks, block_positions = task.leave_out_the_stack(blocks, block_positions)

    vision.print_found_blocks(block_positions)

    if first_round:
        vision.show_found_blocks(image, blocks, block_positions)
        plt.show()

    task.stop_if_blocks_are_wrong(block_positions, settings.NUMBER_OF_BLOCKS - stacked)

    if settings.SQUARE_THE_STACK:
        place_turns = [block_alignment.rotation_to_square_the_stack(block, H, settings.STACK_ORIENTATION)
                       for block in blocks]
    else:
        place_turns = [0] * len(blocks)

    steps = task.plan_task(block_positions, place_turns, first_level=stacked)

    paths = [value for action, value in steps if action == "follow path"]
    straight_moves = sum(len(waypoints) - 1 for waypoints in paths)
    print(f"Plan: {straight_moves} straight moves, every point checked safe")

    if first_round:
        trajectory.plot_planned_paths(paths, block_positions)
        plt.show()
        if not robot_interface.ask_yes_no("Clear the table, emergency stop at hand. Start the task?"):
            sys.exit("Nothing moved.")

    stacked += task.run_task(robot, steps)

    if stacked < settings.NUMBER_OF_BLOCKS:
        failed_picks += 1
        if failed_picks == settings.MAX_FAILED_PICKS:
            sys.exit(f"{failed_picks} blocks were not lifted: check the suction cup and the vacuum sensor.")

    first_round = False

print("Done: the blocks are stacked and the robot is back at rest.")
