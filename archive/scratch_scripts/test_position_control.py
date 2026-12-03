from DobotTCP import Dobot
import roboticstoolbox
import numpy as np
import time

import safety 
import calibrate
import position_control
import robot_model
import matplotlib.pyplot as plt

ROBOT_IP = "192.168.5.1"
PORT = 29999  # Dashboard port

# Pairs of points, [pixels: (u,v), and coords [mm]: (x,y)]
pair_0 = ((548, 200),(55,350))
pair_1 = ((415,148),(-140, 425))
pair_2 = ((444,242),(-90, 284))
pair_3 = ((508, 274),(-1,243))

CALIBRATION_POINTS = [pair_0, pair_1, pair_2, pair_3]

robot_coords = (calibrate.pixel_to_robot(calibrate.H, 380, 260))

def check(result, label=""):
    """Library calls return (error_code, response, command)."""
    err, rsp, cmd = result
    print(f"[{label or cmd}] err={err} rsp={rsp}")
    return err


robot = Dobot(ip=ROBOT_IP, port=PORT)
robot.Connect()

model = robot_model.model()

try:
    # Clear old alarms, then power up the arm
    check(robot.ClearError(), "ClearError")
    check(robot.EnableRobot(), "EnableRobot")
    time.sleep(2)

    # Initialize PID controller
    q0 = [0, 0, 0, 0, 0, 0]
    q1 = [np.pi, np.pi/2, np.pi/2, 0, 0, 0]
    T0 = model.fkine(q0)
    T1 = model.fkine(q1)
    x0 = T0.t
    x1 = T1.t
    
    safety.check_pose(q0)
    setpoint = roboticstoolbox.ctraj(T0, T1, 50)
    
    controller = position_control.Controller(Kp=1.0, Kv=0.1, setpoint=setpoint)

    # Simulation parameters
    time_sim = np.linspace(0, 10, 100)  # 10 seconds, 100 steps
    dt = time_sim[1] - time_sim[0]
    process_variable = [x0, (0, 0), (0, 0)]
    # Simulate the process
    q = q0
    q_prev = q
    x = x0
    x_prev = x
    for t in time_sim:
        # PID control output
        x = robot.GetPose()
        x_dot = (x - x_prev) / dt
        q = robot.GetAngle()
        dq = (q - q_prev) / dt
        
        process_variable = [x, x_dot]
        control_output = controller.compute(process_variable)
        
        target_values += process_variable + (control_output*Mx + Vx + Gx)*J.T
        
        check(robot.MovJ(target_values), "MovJ pose")
        
        # Store the process variable
        process_values.append(process_variable)
        q_prev = q
    # Plot results
    plt.figure(figsize=(10, 6))
    plt.plot(time, process_values, label='Process Variable (Temperature)')
    plt.axhline(y=setpoint, color='r', linestyle='--', label='Setpoint')
    plt.xlabel('Time (s)')
    plt.ylabel('Temperature')
    plt.title('PID Controller Simulation')
    plt.legend()
    plt.grid()
    plt.show()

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

        