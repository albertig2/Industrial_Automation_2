import sys

import block_alignment
import camera
import coordinates
import robot_interface
import settings
import task
import virtual_table
import vision

if settings.USE_VIRTUAL_ROBOT:
    table = virtual_table.VirtualTable()
    robot = virtual_table.VirtualRobot(table)
    take_picture = table.take_picture
    picture_file = settings.LAST_VIRTUAL_IMAGE_FILE
else:
    robot = robot_interface.RealRobot()
    take_picture = camera.take_picture
    picture_file = settings.LAST_IMAGE_FILE

H = coordinates.load_calibration()

stacked = 0
failed_picks = 0

while stacked < settings.NUMBER_OF_BLOCKS:
    # Out of the camera's view before the picture
    robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)

    image = take_picture()

    camera.save_image(picture_file, image)

    blocks, obstacles_in_image = vision.find_blocks_and_obstacles(image)

    block_positions = [coordinates.pixel_to_robot(H, block.u, block.v) for block in blocks]

    obstacles = [coordinates.obstacle_on_table(obstacle, H) for obstacle in obstacles_in_image]

    blocks, block_positions, obstacles = task.leave_out_the_stack(blocks, block_positions, obstacles)

    vision.print_found_blocks_and_obstacles(block_positions, obstacles)

    if settings.USE_VIRTUAL_ROBOT:
        table.show_found(image, block_positions, obstacles)

    blocks_left = settings.NUMBER_OF_BLOCKS - stacked

    task.stop_if_blocks_are_wrong(block_positions, blocks_left)

    place_turns = [block_alignment.rotation_to_square_the_stack(block, H) for block in blocks]

    # Each square holds at least one block, so the rest could all be under one of them
    tallest_possible_tower = blocks_left - len(block_positions)

    steps, left_out = task.plan_task(block_positions, place_turns, obstacles, stacked, tallest_possible_tower)

    blocks_to_pick = len(block_positions) - len(left_out)

    # The blocks left are all ones the robot can't reach safely, so they stay where they are
    if blocks_to_pick == 0:
        break

    placed = task.run_task(robot, steps)

    stacked += placed

    # Placing fewer blocks than planned means a pick failed; towers only need another round
    if placed < blocks_to_pick:
        failed_picks += 1
        if failed_picks == settings.MAX_FAILED_PICKS:
            sys.exit(f"{failed_picks} blocks were not lifted")

print(f"Stacked {stacked} of {settings.NUMBER_OF_BLOCKS} blocks")

if settings.USE_VIRTUAL_ROBOT:
    table.show_final_table()

print("Done")
