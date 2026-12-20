"""The paper's lab pipeline in Webots (step L, claude/REQUIREMENTS.md, profile cf21_vicon).

Plant side, every 2 ms Webots step: Vicon model records the true pose; the radio delivers packets whose
delay has elapsed to the simulated stock firmware; the firmware's 500 Hz attitude/rate loop turns the
active setpoint and the onboard attitude/gyro into four motor thrusts; rotor speeds go through the 70 ms
motor lag into Webots.
Controller side (the "ground PC"), every outer_dt: reads the latest Vicon frame, filters velocity, runs the
LQR on the 6-state hover model plus attitude response (lab_lqr), and sends [roll, pitch, 0, thrust] over the
radio exactly as cflib would. It never reads the true state, the firmware or the motors.

CF_TEST: hover | step_x | step_y | step_z | circle (outer LQR); att_roll | att_pitch (open loop attitude
setpoint step of CF_ATT_STEP deg at 1 s for CF_ATT_HOLD s, hover thrust, for L1.3 / L3.1);
hover_open (hover thrust, zero angles, no outer loop, L1.5).
"""
import json
import os
import sys
from math import cos, sin, pi, sqrt, degrees, radians

import numpy as np
from controller import Supervisor

sys.path.append('../../../../control_design')
import hardware
from firmware import StockFirmware, scaled_gains
from lab_link import Radio, Safety, ThrustPath, VelocityFilter, VelocityKF, pack, sent_command, to_cflib
from lab_lqr import design
from plant import MotorLag
from trajectories import reference, duration

P = hardware.PROFILE
assert hardware.PROFILE_NAME == "cf21_vicon", "the lab controller runs only on CF_PROFILE=cf21_vicon"
LAB = P["lab"]
DT = P["dt"]
G = 9.81
M_TRUE = P["mass"]

TEST = os.environ.get("CF_TEST", "hover")
SPEED = float(os.environ.get("CF_SPEED", 1.0))
LOG_PATH = os.environ.get("CF_LOG")
SEED = int(os.environ.get("CF_SEED", 0))
ATT_STEP = float(os.environ.get("CF_ATT_STEP", 5.0))
ATT_HOLD = float(os.environ.get("CF_ATT_HOLD", 1.0))
ATT_STEP2 = float(os.environ.get("CF_ATT_STEP2", 0.0))     # att_both: pitch step (CF_ATT_STEP is roll)
ONBOARD_NOISE = float(os.environ.get("CF_LAB_ONBOARD_NOISE", 1.0))   # 0 switches gyro noise off (diagnosis)
# Step L addendum (L5, DL12 to DL14). Unset = nominal, and the nominal run is unchanged bit for bit.
DELAY_SCALE = float(os.environ.get("CF_LAB_DELAY_SCALE", 1.0))
JITTER = float(os.environ.get("CF_LAB_JITTER", 0.0))          # s, extra uniform delay per packet
LOSS = float(os.environ.get("CF_LAB_LOSS", 0.0))              # fraction of packets dropped
OUTAGE = os.environ.get("CF_LAB_OUTAGE")                      # "start,duration" s
MASS_SCALE = float(os.environ.get("CF_LAB_MASS_SCALE", 1.0))  # model mass / true mass
# Step M. CF_LAB_VEL: kf (default, DM1) or diff (step L records, DM2). CF_LAB_ATT_GAIN: the mismatch (DM3),
# firmware roll/pitch attitude kp, ki scaled by s; plant side, the controller is not told.
VEL_SOURCE = os.environ.get("CF_LAB_VEL", "kf")
ATT_GAIN = float(os.environ.get("CF_LAB_ATT_GAIN", 1.0))
assert VEL_SOURCE in ("kf", "diff")
# Step M addendum (M5.2): off (default, the model LQR only, flight unchanged), always (learn at the first anchored
# excursion, DM12) or switch (the paper: learn when Eq. 40 fires, xi from claude/runs/stepM_xi.json).
LEARN = os.environ.get("CF_LEARN", "off")
assert LEARN in ("off", "always", "switch")
# Step M addendum 2: the KF's thrust input through the radio delay and motor lag (DM16) and the noise-corrected
# learner (DM14), both on by default; "0" reproduces the step M addendum behavior.
KF_THRUST_PATH = os.environ.get("CF_KF_THRUST_PATH", "1") == "1"
LEARN_CORR = os.environ.get("CF_LEARN_CORR", "1") == "1"
OPEN_LOOP = TEST in ("att_roll", "att_pitch", "att_both", "hover_open")
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "claude", "runs")


def attitude_tau():
    """The identified attitude-loop time constant (L3.1 writes claude/runs/lab_att_id.json); CF_ATT_TAU
    overrides; 0.15 s is the pre-identification placeholder from the offline check."""
    if os.environ.get("CF_ATT_TAU"):
        return float(os.environ["CF_ATT_TAU"])
    path = os.path.join(RUNS, "lab_att_id.json")
    if os.path.exists(path):
        with open(path) as f:
            return float(json.load(f)["tau"])
    return 0.15


def run_duration():
    if TEST in ("att_roll", "att_pitch", "att_both"):
        return 1.0 + ATT_HOLD + 1.5
    if TEST == "hover":
        return 10.0
    return duration(TEST, SPEED)


robot = Supervisor()
timestep = int(robot.getBasicTimeStep())
assert abs(timestep / 1000.0 - DT) < 1e-9
OUTER_EVERY = int(round(LAB["outer_dt"] / DT))

motors = [robot.getDevice(f"m{i}_motor") for i in range(1, 5)]
for i, mo in enumerate(motors):
    mo.setPosition(float('inf'))
    mo.setVelocity(-1 if i % 2 == 0 else 1)
imu = robot.getDevice("inertial_unit"); imu.enable(timestep)
gps = robot.getDevice("gps"); gps.enable(timestep)
gyro = robot.getDevice("gyro"); gyro.enable(timestep)
body = robot.getSelf()

# ---- plant side ----
from vicon import Vicon
vicon = Vicon(LAB, DT, seed=SEED)
onboard_rng = np.random.default_rng(SEED + 1000)
fw = StockFirmware(P, gains=scaled_gains(ATT_GAIN), unlocked_hover=True)
motor_lag = MotorLag(P["motor_tau"], DT, w0=hardware.hover_speed(P))
outages = [tuple(float(v) for v in OUTAGE.split(","))] if OUTAGE else []
radio = Radio(LAB["radio_delay"] * DELAY_SCALE, jitter=JITTER, loss=LOSS, outages=outages, seed=SEED + 2000)
from gusts import parse, force_at
GUST = parse(os.environ.get("CF_GUST"))

# ---- controller side ----
TAU_ATT = attitude_tau()
M = M_TRUE * MASS_SCALE          # what the controller believes the mass is (DL13)
ctrl = design(P, TAU_ATT, mass=M)
K = ctrl["K"]
NXO = K.shape[1]
velf = VelocityFilter(LAB["vel_lpf"]) if VEL_SOURCE == "diff" else VelocityKF(
    M, thrust_path=ThrustPath(LAB["radio_delay"], P["motor_tau"], 1.0 / LAB["vicon_rate"]) if KF_THRUST_PATH else None)
thrust_cmd = M * G               # N, latest thrust command, the KF's known input
safety = Safety(LAB["workspace"])
# eta-tracking (M2.1) on the 8-state model at the outer rate, fed the model input du_m (Remark 8); passive
import lab_learning
LEARN_TPE = float(os.environ.get("CF_LEARN_TPE", lab_learning.T_PE))   # probing length (s), DM21
from mismatch import MismatchMonitor
monitor = MismatchMonitor(x_min=lab_learning.X_MIN, Ad=ctrl["Ad"], Bd=ctrl["Bd"], qh=np.sqrt(np.diag(ctrl["Q"])),
                          rh=np.sqrt(np.diag(ctrl["R"])), yaw_index=None) if NXO == 8 else None
mon = (0.0, 0.0, 0.0, False)
learner = None
if LEARN != "off":
    assert NXO == 8, "learning needs the 8-state model"
    xi = None
    if LEARN == "switch":
        with open(os.path.join(RUNS, "stepM_xi.json")) as f:
            xi = float(json.load(f)["xi"])
    learner = lab_learning.make_learner(LEARN, xi, ctrl, seed=SEED, profile=P if LEARN_CORR else None,
                                       t_pe=LEARN_TPE)
    rec = {k: [] for k in ("t", "x", "x_true", "du_m", "du", "u_sent", "eta2", "den", "x_norm", "anchored",
                           "phase")}
frame = None
vel = np.zeros(3)
cmd = (0.0, 0.0, 0.0, 0, False)
x_o = np.zeros(NXO)
du = np.zeros(3)
origin = None
last_delay = float("nan")

log = open(LOG_PATH, "w") if LOG_PATH else None
if log:
    log.write("t,x,y,z,x_ref,y_ref,z_ref,roll,pitch,yaw,tvx,tvy,tvz,"
              "vic_x,vic_y,vic_z,vic_roll,vic_pitch,vic_yaw,evx,evy,evz,"
              "cmd_roll,cmd_pitch,cmd_thrust,clamped,sp_roll,sp_pitch,sp_thrust,delay,"
              "m1,m2,m3,m4,w_max,w_min,safety," + ",".join(f"xo{i}" for i in range(NXO)) +
              ",du_phi,du_theta,du_T,tau_att,eta2,den,x_norm,anchored,phase\n")

step = 0
while robot.step(timestep) != -1:
    t = robot.getTime()
    rpy = imu.getRollPitchYaw()
    att = np.array(rpy)
    rates = np.array(gyro.getValues())
    pos = np.array(gps.getValues())
    tvel = np.array(body.getVelocity()[:3])
    if origin is None:
        origin = pos.copy()
        yaw0 = att[2]

    # ---- plant: Vicon capture ----
    vicon.record(t, pos, att)
    f = vicon.read(t)
    if f is not None:
        frame = f
        if VEL_SOURCE == "diff":
            vel = velf.update(frame["pos"], frame["t"])
        else:
            vel = velf.update(frame["pos"], frame["att"], thrust_cmd, frame["t"])

    # ---- controller (ground PC), every outer_dt ----
    p_ref, v_ref, a_ref = np.zeros(3), np.zeros(3), np.zeros(3)
    if step % OUTER_EVERY == 0 and frame is not None:
        if OPEN_LOOP:
            on = 1.0 <= t < 1.0 + ATT_HOLD
            phi_c = radians(ATT_STEP) * on if TEST in ("att_roll", "att_both") else 0.0
            theta_c = radians(ATT_STEP if TEST == "att_pitch" else ATT_STEP2) * on if TEST != "att_roll" else 0.0
            thrust_cmd = M * G
            cmd = to_cflib(phi_c, theta_c, thrust_cmd, P)
        else:
            p_ref, v_ref, a_ref, _ = reference(TEST, t, SPEED)
            if safety.check(frame["pos"]):
                p_ref, v_ref, a_ref = np.zeros(3), np.zeros(3), np.zeros(3)
            vpos = frame["pos"] - origin
            yaw = frame["att"][2]
            cy, sy = cos(yaw), sin(yaw)
            rot = lambda v: np.array([v[0] * cy + v[1] * sy, -v[0] * sy + v[1] * cy, v[2]])
            e = rot(vpos - p_ref)
            ev = rot(vel - v_ref)
            a_b = rot(a_ref)
            phi_ref, theta_ref = -a_b[1] / G, a_b[0] / G
            x_o = np.concatenate([e, ev])
            if NXO == 8:
                x_o = np.concatenate([x_o, [frame["att"][0] - phi_ref, frame["att"][1] - theta_ref]])
            du_m = -(K @ x_o)
            if monitor is not None:
                mon = monitor.update(x_o, du_m)
            du = du_m if learner is None else learner.step(t, x_o, du_m, *mon, frame["att"])
            thrust_cmd = M * (G + a_ref[2]) + du[2]
            cmd = to_cflib(phi_ref + du[0], theta_ref + du[1], thrust_cmd, P)
            if learner is not None:
                ph_s, th_s, T_s = sent_command(cmd, P)
                u_sent = np.array([ph_s - phi_ref, th_s - theta_ref, T_s - M * (G + a_ref[2])])
                learner.applied(u_sent)
                cyt, syt = cos(att[2]), sin(att[2])
                rot_t = lambda v: np.array([v[0] * cyt + v[1] * syt, -v[0] * syt + v[1] * cyt, v[2]])
                x_true = np.concatenate([rot_t(pos - origin - p_ref), rot_t(tvel - v_ref),
                                         [att[0] - phi_ref, att[1] - theta_ref]])
                for k_, v_ in (("t", t), ("x", x_o), ("x_true", x_true), ("du_m", du_m), ("du", du),
                               ("u_sent", u_sent), ("eta2", mon[0]), ("den", mon[1]), ("x_norm", mon[2]),
                               ("anchored", mon[3]), ("phase", learner.phase)):
                    rec[k_].append(np.array(v_, float))
        radio.send(t, pack(*cmd[:4]))

    # ---- plant: radio, firmware, motors ----
    for ts, pkt in radio.deliver(t):
        fw.receive(*pkt, t=t)
        last_delay = t - ts
    att_ob = att + radians(LAB["att_onboard_std"]) * onboard_rng.standard_normal(3) * ONBOARD_NOISE
    rates_ob = rates + radians(LAB["gyro_std"]) * onboard_rng.standard_normal(3) * ONBOARD_NOISE
    F = fw.step(t, att_ob, rates_ob)
    w = np.minimum(np.sqrt(F / P["k_f"]), P["w_max"])
    w_act = motor_lag.step(w)
    for i, mo in enumerate(motors):
        mo.setVelocity((-1 if i % 2 == 0 else 1) * w_act[i])
    gust = force_at(GUST, t)
    if gust.any():
        body.addForce(gust.tolist(), False)

    if log:
        sp = fw.active_setpoint(t) or (0.0, 0.0, 0.0, 0)
        if not OPEN_LOOP:
            p_ref = reference(TEST, t, SPEED)[0] if not safety.tripped else np.zeros(3)
        vp = (frame["pos"] - origin) if frame is not None else np.zeros(3)
        va = frame["att"] if frame is not None else np.zeros(3)
        values = [t, *(pos - origin), *p_ref, att[0], att[1], att[2] - yaw0, *tvel, *vp, va[0], va[1], va[2] - yaw0,
                  *vel, cmd[0], cmd[1], cmd[3], float(cmd[4]), sp[0], sp[1], sp[3], last_delay,
                  *fw.last_out, w.max(), w.min(), float(safety.tripped), *x_o, *du, TAU_ATT,
                  mon[0], mon[1], mon[2], float(mon[3]), (0 if learner is None else learner.phase)]
        log.write(",".join(f"{v:.6f}" for v in values) + "\n")
        if t >= run_duration():
            log.close()
            if learner is not None:
                np.savez(LOG_PATH + ".learn.npz", **{k_: np.array(v_) for k_, v_ in rec.items()},
                         U_rec=np.array(learner._U), X_rec=np.array(learner._X))
                with open(LOG_PATH + ".learn.json", "w") as f:
                    json.dump({"mode": LEARN, "xi": learner.xi, "seed": SEED, "t_switch": learner.t_switch,
                               "K_tilde": None if learner.K_tilde is None else learner.K_tilde.tolist(),
                               "data_spent": learner.data_spent, "fell_back": learner.fell_back,
                               "info": learner.info, "att_gain": ATT_GAIN, "tau_att": TAU_ATT,
                               "pos_tol": float(np.sqrt(1 / ctrl["Q"][0, 0])), "noise_corrected": LEARN_CORR,
                               "kf_thrust_path": KF_THRUST_PATH, "t_pe": LEARN_TPE}, f, default=float)
            robot.simulationQuit(0)
            break
    step += 1
