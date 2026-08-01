from controller import Robot
from controller import Motor
from controller import InertialUnit
from controller import GPS
from controller import Gyro
from controller import Keyboard
from controller import Camera
from controller import DistanceSensor

from math import cos, sin

import sys
sys.path.append('../../../../controllers_shared/python_based')

FLYING_ATTITUDE = 1

if __name__ == '__main__':

    robot = Robot()
    timestep = int(robot.getBasicTimeStep())

    ## Initialize motors
    m1_motor = robot.getDevice("m1_motor");
    m1_motor.setPosition(float('inf'))
    m1_motor.setVelocity(-1)
    m2_motor = robot.getDevice("m2_motor");
    m2_motor.setPosition(float('inf'))
    m2_motor.setVelocity(1)
    m3_motor = robot.getDevice("m3_motor");
    m3_motor.setPosition(float('inf'))
    m3_motor.setVelocity(-1)
    m4_motor = robot.getDevice("m4_motor");
    m4_motor.setPosition(float('inf'))
    m4_motor.setVelocity(1)

    ## Initialize Sensors
    imu = robot.getDevice("inertial_unit")
    imu.enable(timestep)
    gps = robot.getDevice("gps")
    gps.enable(timestep)
    gyro = robot.getDevice("gyro")
    gyro.enable(timestep)
    camera = robot.getDevice("camera")
    camera.enable(timestep)
    range_front = robot.getDevice("range_front")
    range_front.enable(timestep)
    range_left = robot.getDevice("range_left")
    range_left.enable(timestep)
    range_back = robot.getDevice("range_back")
    range_back.enable(timestep)
    range_right = robot.getDevice("range_right")
    range_right.enable(timestep)

    ## Get keyboard
    keyboard = Keyboard()
    keyboard.enable(timestep)

    ## Initialize variables

    past_x_global = 0
    past_y_global = 0
    past_time = robot.getTime()

    # Crazyflie velocity PID controller
    PID_update_last_time = robot.getTime()
    sensor_read_last_time = robot.getTime()

    # TODO: add print statements here to give instructions to/inform user


    firstLoop = True
    x_des = 0
    y_des = 0
    z_des = 0
    yaw_des = 0

    # Main loop:
    while robot.step(timestep) != -1:

        dt = robot.getTime() - past_time
        actual_state = {}

        ## Get sensor data
        roll = imu.getRollPitchYaw()[0]
        pitch = imu.getRollPitchYaw()[1]
        yaw = imu.getRollPitchYaw()[2]
        yaw_rate = gyro.getValues()[2]
        altitude = gps.getValues()[2]
        x_global = gps.getValues()[0]
        v_x_global = (x_global - past_x_global)/dt
        y_global = gps.getValues()[1]
        v_y_global = (y_global - past_y_global)/dt

        ## Set desired values to whatever the drone spwans at
        if firstLoop:
            x_des = x_global
            y_des = y_global
            z_des = FLYING_ATTITUDE
            yaw_des = yaw

            firstLoop = False

        ## calculate position/velocity errors (desired velocity is 0 for now)
        e_z = altitude - z_des
        e_x_world = x_global - x_des
        e_y_world = y_global - y_des
        vx_error = v_x_global - 0
        vy_error = v_y_global - 0
        yaw_err = yaw - yaw_des
        
        ## Get body fixed velocities and position errors
        cosyaw = cos(yaw)
        sinyaw = sin(yaw)
        vx_err = vx_error * cosyaw + vy_error * sinyaw
        vy_err = - vx_error * sinyaw + vy_error * cosyaw
        ex_err = e_x_world * cosyaw + e_y_world * sinyaw
        ey_err = - e_x_world * sinyaw + e_y_world * cosyaw

        ## Example how to get sensor data
        ## range_front_value = range_front.getValue();
        ## cameraData = camera.getImage()