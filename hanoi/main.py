# First, because it puts the pick_and_place folder on the import path
import hanoi_settings  # noqa: I001

import camera
import coordinates
import hanoi_task
import hanoi_vision
import robot_interface
import settings
import virtual_hanoi

pins = hanoi_settings.load_pins()

H = coordinates.load_calibration()

# use_virtual_robot is in pick_and_place/parameters.json, shared with the pick-and-place task
if settings.USE_VIRTUAL_ROBOT:
    table = virtual_hanoi.HanoiTable(pins)
    robot = virtual_hanoi.HanoiVirtualRobot(table)
    take_picture = table.take_picture
    picture_file = hanoi_settings.LAST_VIRTUAL_IMAGE_FILE
else:
    robot = robot_interface.RealRobot()
    take_picture = camera.take_picture
    picture_file = hanoi_settings.LAST_IMAGE_FILE

# Out of the camera's view before the picture
robot.move_to_joint_angles(settings.REST_JOINT_ANGLES)

image = take_picture()

camera.save_image(picture_file, image)

plates, obstacles = hanoi_vision.find_plates_and_obstacles(image, H)

hanoi_vision.print_found_plates_and_obstacles(plates, obstacles)

if settings.USE_VIRTUAL_ROBOT:
    table.show_found(image, plates, obstacles)

hanoi_task.stop_if_plates_are_in_the_way(plates, pins[0])

# First stack the plates on pin 1, then move the tower to pin 3
pin_moves = hanoi_task.hanoi_moves(hanoi_settings.NUMBER_OF_PLATES, from_pin=0, to_pin=2, spare_pin=1)
moves = hanoi_task.building_moves(plates, pins[0]) + hanoi_task.solving_moves(pins, pin_moves)

# Every path is checked before the robot moves
planned_moves, up_from_last_plate = hanoi_task.plan_moves(moves, obstacles)

hanoi_task.run_moves(robot, planned_moves, up_from_last_plate)

if settings.USE_VIRTUAL_ROBOT:
    table.show_final_table()

print("Done")
