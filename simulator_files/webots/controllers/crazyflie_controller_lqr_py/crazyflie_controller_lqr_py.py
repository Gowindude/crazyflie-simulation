from controller import Supervisor
from controller import Motor
from controller import InertialUnit
from controller import GPS
from controller import Gyro
from controller import Keyboard
from controller import Camera
from controller import DistanceSensor
import numpy as np

from math import cos, sin, pi

import os
import sys
sys.path.append('../../../../control_design')
from design_lqr import K, DT, m, g, NX, Ad, Bd, TAU, lag_rows
from allocation import allocate
from trajectories import reference, duration
from mismatch import MismatchMonitor
from gusts import parse, force_at
from plant import MotorLag
from hardware import PROFILE, hover_speed
from sensors import Sensors
from estimator import Estimator

FLYING_ATTITUDE = 1
timestep_count = 1

## Test selection, set by control_design/run_tests.py. With no CF_LOG it just hovers forever.
TEST = os.environ.get("CF_TEST", "hover")
SPEED = float(os.environ.get("CF_SPEED", 1.0))
LOG_PATH = os.environ.get("CF_LOG")
GUST = parse(os.environ.get("CF_GUST"))
SEED = int(os.environ.get("CF_SEED", 0))
SENSING = PROFILE["sensing"]

if __name__ == '__main__':

    robot = Supervisor()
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

    assert abs(timestep/1000.0 - DT) < 1e-9

    monitor = MismatchMonitor()
    body = robot.getSelf()

    # Sensing (step R, RH4): plant-side sensor models, controller-side estimator. The controller only
    # sees the estimate; the true state is logged for analysis. None (ideal profile) = perfect state.
    if SENSING:
        accelerometer = robot.getDevice("accelerometer")
        accelerometer.enable(timestep)
        sensors = Sensors(SENSING, DT, seed=SEED)
        estimator = Estimator(SENSING, DT)

    # Plant side (not controller logic): rotor speeds lag their commands (profile motor_tau, step R).
    # The drone starts at trim, rotors already at hover speed (step RR, DR1), like the ideal sim.
    motor_lag = MotorLag(TAU, DT, w0=hover_speed(PROFILE))
    # Controller side: with a 16-state model the lag states are not measured, so they are estimated by
    # running the model's own lag rows forward from the commands. Starts at trim, so the deviation is zero.
    if NX == 16:
        A_lag, B_lag = lag_rows(Ad, Bd)
    ua_hat = np.zeros(4)

    log = open(LOG_PATH, "w") if LOG_PATH else None
    if log:
        log.write("t,x,y,z,x_ref,y_ref,z_ref,roll,pitch,yaw,yaw_ref,w_max,w_min,"
                  "eta2,den,x_norm,anchored,"
                  "ex,ey,ez,evx,evy,evz,eroll,epitch,eyaw,p,q,r,du_F,du_tx,du_ty,du_tz,"
                  "gust_fx,gust_fy,gust_fz,ua_F,ua_tx,ua_ty,ua_tz,w1,w2,w3,w4,wa1,wa2,wa3,wa4,"
                  "tex,tey,tez,tevx,tevy,tevz,teroll,tepitch,teyaw,tp,tq,tr\n")

    # Main loop:
    while robot.step(timestep) != -1:

        dt = robot.getTime() - past_time
        actual_state = {}

        ## Get sensor data
        roll = imu.getRollPitchYaw()[0]
        pitch = imu.getRollPitchYaw()[1]
        yaw = imu.getRollPitchYaw()[2]
        p = gyro.getValues()[0] #roll_rate
        q = gyro.getValues()[1] #pitch_rate
        r = gyro.getValues()[2] #yaw_rate
        altitude = gps.getValues()[2]
        x_global = gps.getValues()[0]
        y_global = gps.getValues()[1]
        z_global = gps.getValues()[2]

        ## Set desired values to whatever the drone spwans at
        if firstLoop:
            x_des = x_global
            y_des = y_global
            z_des = FLYING_ATTITUDE
            yaw_des = yaw
            past_x_global = x_global
            past_y_global = y_global
            past_z_global = z_global
            past_vz_error = 0

            firstLoop = False

        # true state, for logging only
        true_pos = np.array([x_global, y_global, z_global])
        true_att = np.array([roll, pitch, yaw])
        true_rates = np.array([p, q, r])
        true_vel = np.array(body.getVelocity()[:3])

        if SENSING:
            meas = sensors.measure(robot.getTime(), true_pos, true_att, true_rates, accelerometer.getValues())
            est = estimator.update(meas)
            roll, pitch, yaw = est["att"]
            p, q, r = est["rates"]
            x_global, y_global, z_global = est["pos"]
            altitude = z_global
            v_x_global, v_y_global, v_z_global = est["vel"]
        else:
            v_x_global = (x_global - past_x_global)/dt
            v_y_global = (y_global - past_y_global)/dt
            v_z_global = (z_global - past_z_global)/dt

        ## calculate position/velocity errors (desired velocity is 0 for now)
        t = robot.getTime()
        p_ref, v_ref, a_ref, yaw_ref = reference(TEST, t, SPEED)
        yaw_target = yaw_des + yaw_ref

        e_z = altitude - (z_des + p_ref[2])
        e_x_world = x_global - (x_des + p_ref[0])
        e_y_world = y_global - (y_des + p_ref[1])
        vx_error = v_x_global - v_ref[0]
        vy_error = v_y_global - v_ref[1]
        vz_error = v_z_global - v_ref[2]
        yaw_err = (yaw - yaw_target + pi) % (2*pi) - pi
        
        ## Get body fixed velocities and position errors
        cosyaw = cos(yaw)
        sinyaw = sin(yaw)
        vx_err = vx_error * cosyaw + vy_error * sinyaw
        vy_err = - vx_error * sinyaw + vy_error * cosyaw
        ex_err = e_x_world * cosyaw + e_y_world * sinyaw
        ey_err = - e_x_world * sinyaw + e_y_world * cosyaw

        ## Feedforward: the tilt and thrust that produce the reference acceleration
        ax_ref = a_ref[0] * cosyaw + a_ref[1] * sinyaw
        ay_ref = - a_ref[0] * sinyaw + a_ref[1] * cosyaw
        roll_ref = -ay_ref / g
        pitch_ref = ax_ref / g

        ## Example how to get sensor data
        ## range_front_value = range_front.getValue();
        ## cameraData = camera.getImage()

        x12 = np.array([ex_err, ey_err, e_z, vx_err, vy_err, vz_error,
                        roll - roll_ref, pitch - pitch_ref, yaw_err, p, q, r])

        # the same error state from the true state (logged only, never used for control)
        t_e = true_pos - np.array([x_des, y_des, z_des]) - p_ref
        t_v = true_vel - v_ref
        tcy, tsy = cos(true_att[2]), sin(true_att[2])
        x12_true = np.array([t_e[0] * tcy + t_e[1] * tsy, -t_e[0] * tsy + t_e[1] * tcy, t_e[2],
                             t_v[0] * tcy + t_v[1] * tsy, -t_v[0] * tsy + t_v[1] * tcy, t_v[2],
                             true_att[0] - roll_ref, true_att[1] - pitch_ref,
                             (true_att[2] - yaw_target + pi) % (2*pi) - pi, *true_rates])
        x = np.concatenate([x12, ua_hat]) if NX == 16 else x12
        du = -(K @ x)
        u = np.array([m*(g + a_ref[2]), 0, 0, 0]) + du
        eta2, den, x_norm, anchored = monitor.update(x, du)
        ua_logged = ua_hat.copy()
        if NX == 16:
            ua_hat = A_lag @ ua_hat + B_lag @ du
        w, F_i = allocate(*u)
        w_act = motor_lag.step(w)
        F_real = m * ((vz_error - past_vz_error)/dt + g)

        # debugging block, printing logs at specific timesteps
        if timestep_count <= 40:
            print(f"timestep: {timestep_count} x: {x}, u[0]: {u[0]}, F_real: {F_real}, w: {w}, F_i: {F_i}")
        # elif timestep_count < 300:
        #     print(f"timestep: {timestep_count} x: {x}, u: {u}, w: {w}, 1st motor: {m1_motor.getVelocity()}, F_i: {F_i}")

        # if 600 in w:
        #     print(f"timestep: {timestep_count} x: {x}, u: {u}, w: {w}, F_i: {F_i}")
        # if max(w) > 90:
        #     print(f"timestep: {timestep_count} x: {x}, u: {u}, w: {w}, F_i: {F_i}")
        
        m1_motor.setVelocity(-w_act[0])
        m2_motor.setVelocity(w_act[1])
        m3_motor.setVelocity(-w_act[2])
        m4_motor.setVelocity(w_act[3])

        # world-frame gust, applied over the next step only, so it is re-added every step it is active
        gust = force_at(GUST, t)
        if gust.any():
            body.addForce(gust.tolist(), False)
        
        past_time = robot.getTime()
        past_x_global = x_global
        past_y_global = y_global
        past_z_global = z_global
        past_vz_error = vz_error
        timestep_count += 1

        if log:
            values = [t, true_pos[0] - x_des, true_pos[1] - y_des, true_pos[2] - z_des, *p_ref,
                      true_att[0], true_att[1], true_att[2] - yaw_des, yaw_ref, max(w), min(w),
                      eta2, den, x_norm, anchored, *x12, *du, *gust, *ua_logged, *w, *w_act, *x12_true]
            log.write(",".join(f"{v:.6f}" for v in values) + "\n")
            if t >= duration(TEST, SPEED):
                log.close()
                robot.simulationQuit(0)
                break
