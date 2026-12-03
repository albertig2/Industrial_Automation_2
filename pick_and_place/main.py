import sys

import block_alignment
import camera
import coordinates
import robot_interface
import settings
import task
import vision

robot = robot_interface.RealRobot()

H = coordinates.load_calibration()

stacked = 0
failed_picks = 0

while stacked < settings.NUMBER_OF_BLOCKS:
    # Out of the camera's view before the picture
    robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)

    image = camera.take_picture()

    camera.save_image(settings.LAST_IMAGE_FILE, image)

    blocks = vision.find_blocks(image)

    block_positions = [coordinates.pixel_to_robot(H, block.u, block.v) for block in blocks]

    blocks, block_positions = task.leave_out_the_stack(blocks, block_positions)

    vision.print_found_blocks(block_positions)

    task.stop_if_blocks_are_wrong(block_positions, settings.NUMBER_OF_BLOCKS - stacked)

    place_turns = [block_alignment.rotation_to_square_the_stack(block, H) for block in blocks]

    steps = task.plan_task(block_positions, place_turns, first_level=stacked)

    stacked += task.run_task(robot, steps)

    if stacked < settings.NUMBER_OF_BLOCKS:
        failed_picks += 1
        if failed_picks == settings.MAX_FAILED_PICKS:
            sys.exit(f"{failed_picks} blocks were not lifted")

print("Done")
