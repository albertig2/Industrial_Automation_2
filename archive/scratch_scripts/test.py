import pixles_to_coordinate
import calibrate
from DobotTCP import Dobot
import time

ROBOT_IP = "192.168.5.1"
PORT = 29999  # Dashboard port

# Pairs of points, [pixels: (u,v), and coords [mm]: (x,y)]
pair_0 = ((548, 200),(55,350))
pair_1 = ((415,148),(-140, 425))
pair_2 = ((444,242),(-90, 284))
pair_3 = ((508, 274),(-1,243))

CALIBRATION_POINTS = [pair_0, pair_1, pair_2, pair_3]

#T_matrix = pixles_to_coordinate.apply_transform(CALIBRATION_POINTS)

#robot_coords = pixles_to_coordinate.pixel_to_robot(T_matrix, 380, 260)

#robot_coords = (round(robot_coords[0]), round(robot_coords[1]))

robot_coords = (calibrate.pixel_to_robot(calibrate.H, 380, 260))

def check(result, label=""):
    """Library calls return (error_code, response, command)."""
    err, rsp, cmd = result
    print(f"[{label or cmd}] err={err} rsp={rsp}")
    return err


robot = Dobot(ip=ROBOT_IP, port=PORT)
robot.Connect()

try:
    # Clear old alarms, then power up the arm
    check(robot.ClearError(), "ClearError")
    check(robot.EnableRobot(), "EnableRobot")
    time.sleep(2)

    # Keep speed low for first tests
    check(robot.SpeedFactor(20), "SpeedFactor")

    # Joint-space move (angles in degrees: J1..J6)
    # check(robot.MovJ("joint={0,0,90,0,90,0}"), "MovJ joint")
    
    # Pickup Point: (55, 350, 80, -180, 0, 0)

    # Cartesian move (x, y, z in mm; rx, ry, rz in degrees)
    target = f"pose={{{robot_coords[0]},{robot_coords[1]},170,180,0,0}}"
    print(target)
    check(robot.MovJ(target), "MovJ pose")

    # Linear Cartesian move
    # check(robot.MovL("pose={250,100,200,180,0,0}"), "MovL")
    # check(robot.MovL("pose={250,-100,200,180,0,0}"), "MovL")

    # Digital output example (e.g. suction/gripper)
    # check(robot.DO(1, 1), "DO on")
    # time.sleep(1)
    # check(robot.DO(1, 0), "DO off")

    # Return to a safe pose
    time.sleep(1)
    check(robot.MovJ("joint={0,0,0,0,0,0}"), "Back to start")    

finally:
    robot.DisableRobot()
    robot.Disconnect()