"""Offline requirements for step L, the paper's lab setup (claude/REQUIREMENTS.md step L).

Plant side: firmware.StockFirmware (stock PID attitude/rate loop, legacy RPYT setpoint, thrust lock,
watchdog, legacy mixing, compensated thrust) and vicon.Vicon (rate, noise, latency).
Controller side: lab_link (cflib packing, radio delay, velocity filter, safety) and lab_lqr (the 6-state
hover model plus the attitude-loop response, discrete LQR at the outer rate).
Firmware facts and their source lines: claude/LAB_SETUP_NOTES.md.
"""
from math import degrees, radians

import numpy as np
import pytest

import hardware
from firmware import (INT16_MAX, PID, StockFirmware, legacy_mix, thrust_newtons, CF2_GAINS,
                      MIN_THRUST_U16)
import lab_link as ll
import lab_lqr

STEP_L_POS_TOL = 0.1   # step L was designed and recorded at 0.1 m (step M DM8 retunes the default to 0.2)
from trajectories import duration, position, reference
from vicon import Vicon

P = hardware.PROFILES["cf21_vicon"]
LAB = P["lab"]
DT = P["dt"]
RNG = np.random.default_rng(0)


# ---------- L1.1: firmware port semantics ----------

def test_L1_1_pid_derivative_on_measurement_and_integral_clamp():
    pid = PID(kp=2.0, ki=10.0, kd=0.5, dt=0.002, i_limit=0.01)
    pid.desired = 1.0
    out1 = pid.update(0.0)                 # error 1, delta = -(0 - 0) = 0, integ = 0.002
    assert out1 == pytest.approx(2.0 * 1.0 + 10.0 * 0.002 + 0.0)
    pid.desired = 5.0                      # a setpoint jump must not kick the D term (D on measurement)
    out2 = pid.update(0.1)                 # error 4.9, delta = -0.1, integ clamps at 0.01
    assert out2 == pytest.approx(2.0 * 4.9 + 10.0 * 0.01 + 0.5 * (-0.1 / 0.002))


@pytest.mark.parametrize("e", [190.0, -190.0, 359.0])
def test_L1_1_yaw_pid_wraps_error(e):
    pid = PID(kp=1.0, ki=0.0, kd=0.0, dt=0.002, i_limit=0)
    pid.desired = e
    out = pid.update(0.0, yaw=True)
    assert abs(out) <= 180.0 and out == pytest.approx((e + 180) % 360 - 180)


def test_L1_1_cf2_gains_are_the_source_values():
    g = CF2_GAINS
    assert (g["roll"], g["pitch"]) == ((6.0, 3.0, 0.0, 20.0), (6.0, 3.0, 0.0, 20.0))
    assert g["yaw"] == (6.0, 1.0, 0.35, 360.0)
    assert (g["roll_rate"], g["pitch_rate"]) == ((250.0, 500.0, 2.5, 33.3), (250.0, 500.0, 2.5, 33.3))
    assert g["yaw_rate"] == (120.0, 16.7, 0.0, 166.7)


def test_L1_1_legacy_mix_equations_and_cap():
    m = legacy_mix(30000, 2000, -1000, 300)        # r = 1000, p = -500
    assert list(m) == [30000 - 1000 - 500 + 300, 30000 - 1000 + 500 - 300,
                       30000 + 1000 + 500 + 300, 30000 + 1000 - 500 - 300]
    m = legacy_mix(65000, 4000, 0, 0)              # m3, m4 exceed 65535: excess removed from all
    assert max(m) == 65535 and m[2] - m[0] == 4000
    assert min(legacy_mix(100, -4000, 0, 0)) == 0  # floor at idle (0)


def test_L1_1_int16_saturation():
    fw = StockFirmware(P)
    out = fw._rate(1e6, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert out[0] == INT16_MAX


@pytest.mark.parametrize("u", [0, 5000, 36000, 65535])
def test_L1_1_thrust_u16_to_newtons(u):
    f = thrust_newtons(np.array([u]), P["thrust_cap"])[0]
    exp = u / 65535 * 0.12
    assert f == pytest.approx(0.0 if exp < 0.012817578393224994 else exp)


def test_L1_1_yaw_rate_setpoint_is_integrated_and_negated():
    fw = StockFirmware(P, unlocked_hover=True)
    fw.receive(*ll.pack(0.0, 0.0, 10.0, 36000), t=0.0)     # cflib yaw rate +10 deg/s
    for k in range(50):
        fw.step(k * DT, np.zeros(3), np.zeros(3))
    # firmware: attitudeRate.yaw = -values->yaw, integrated over 50 steps of 2 ms
    assert fw.yaw_desired == pytest.approx(-10.0 * 50 * DT)


# ---------- L1.2: thrust lock and watchdog ----------

def test_L1_2_thrust_locked_until_a_zero_thrust_setpoint():
    fw = StockFirmware(P)
    fw.receive(*ll.pack(0, 0, 0, 36000), t=0.0)
    assert fw.step(0.0, np.zeros(3), np.zeros(3)).sum() == 0
    fw.receive(*ll.pack(0, 0, 0, 0), t=0.002)
    fw.receive(*ll.pack(0, 0, 0, 36000), t=0.004)
    assert fw.step(0.004, np.zeros(3), np.zeros(3)).sum() > 0


def test_L1_2_thrust_below_min_is_zero():
    fw = StockFirmware(P, unlocked_hover=True)
    fw.receive(*ll.pack(0, 0, 0, MIN_THRUST_U16 - 1), t=0.0)
    assert fw.step(0.0, np.zeros(3), np.zeros(3)).sum() == 0


def test_L1_2_watchdog_levels_then_cuts():
    fw = StockFirmware(P, unlocked_hover=True)
    fw.receive(*ll.pack(5.0, 3.0, 0, 36000), t=0.0)
    fw.step(0.4, np.zeros(3), np.zeros(3))
    assert fw.active_setpoint(0.4)[:2] == (5.0, -3.0)          # cflib negates pitch
    sp = fw.active_setpoint(0.6)                                # > 500 ms: level out, thrust kept
    assert sp[:3] == (0.0, 0.0, 0.0) and sp[3] == 36000
    assert fw.step(2.1, np.zeros(3), np.zeros(3)).sum() == 0   # > 2000 ms: motors cut


# ---------- L1.4 (offline half): signs through the whole chain ----------

def test_L1_4_signs_positive_roll_and_pitch_commands():
    """Firmware legacy pitch is nose-up positive (= -theta in Webots ENU); cflib negates pitch on send.
    A positive roll command must push the left motors (m3, m4) up, a positive cflib pitch (ENU theta > 0,
    nose down, +x acceleration) must push the back motors (m2, m3) up."""
    fw = StockFirmware(P, unlocked_hover=True)
    fw.receive(*ll.pack(*ll.to_cflib(radians(2), 0.0, P['mass'] * 9.81, P)[:4]), t=0.0)
    f = fw.step(0.0, np.zeros(3), np.zeros(3))
    assert f[2] + f[3] > f[0] + f[1]
    fw = StockFirmware(P, unlocked_hover=True)
    fw.receive(*ll.pack(*ll.to_cflib(0.0, radians(2), P['mass'] * 9.81, P)[:4]), t=0.0)
    f = fw.step(0.0, np.zeros(3), np.zeros(3))
    assert f[1] + f[2] > f[0] + f[3]


# ---------- L2.1 (offline half): Vicon model ----------

def test_L2_1_vicon_noise_rate_and_latency():
    v = Vicon(LAB, DT, seed=3)
    pos, att = [], []
    for k in range(20000):
        t = k * DT
        v.record(t, np.array([t, 0, 0]), np.zeros(3))
        f = v.read(t)
        if f is not None and f["t"] > 1.0:
            pos.append(f["pos"] - np.array([f["t"], 0, 0])), att.append(f["att"])
    pos, att = np.array(pos), np.array(att)
    # each new frame is the true state LAB vicon_latency ago, sampled at vicon_rate
    assert np.std(pos[:, 1]) == pytest.approx(LAB["vicon_pos_std"], rel=0.1)
    assert degrees(np.std(att[:, 0])) == pytest.approx(LAB["vicon_att_std"], rel=0.1)
    assert abs(np.mean(pos[:, 0])) < 1e-4
    assert len(pos) == pytest.approx((20000 * DT - 1.0) * LAB["vicon_rate"], abs=2)


def test_L2_1_vicon_seeded():
    a, b = Vicon(LAB, DT, seed=1), Vicon(LAB, DT, seed=1)
    for k in range(100):
        for v in (a, b):
            v.record(k * DT, np.ones(3), np.zeros(3))
        fa, fb = a.read(k * DT), b.read(k * DT)
        assert (fa is None and fb is None) or np.array_equal(fa["pos"], fb["pos"])


# ---------- L2.3 (offline half): radio delay ----------

def test_L2_3_radio_delivers_after_delay():
    r = ll.Radio(LAB["radio_delay"])
    r.send(0.0, ("a",))
    assert r.deliver(0.008) == []
    got = r.deliver(0.010)
    assert got == [(0.0, ("a",))]
    assert r.deliver(0.012) == []


def test_velocity_filter_tracks_a_ramp():
    f = ll.VelocityFilter(LAB["vel_lpf"])
    for k in range(200):
        v = f.update(np.array([0.3 * k * 0.01, 0, 0]), k * 0.01)
    assert v[0] == pytest.approx(0.3, rel=1e-3)


# ---------- L3.3: model and LQR ----------

@pytest.mark.parametrize("tau", [0.0, 0.1, 0.2])
def test_L3_3_lqr_stable_with_pipeline_delay(tau):
    m = lab_lqr.design(P, tau_att=tau, pos_tol=STEP_L_POS_TOL)
    for mult in (0, 1, 2):
        assert lab_lqr.delayed_rho(m, P, mult) < 1, f"tau {tau} delay x{mult}"


def test_L3_2_model_structure():
    """Placeholder until Taran's derivation is in: the 8-state model's continuous A, B (first-order
    attitude response). Taran checks these entries against his own."""
    m = lab_lqr.design(P, tau_att=0.15)
    A, B, g = m["Ac"], m["Bc"], 9.81
    assert A[0, 3] == A[1, 4] == A[2, 5] == 1
    assert A[3, 7] == g and A[4, 6] == -g
    assert A[6, 6] == A[7, 7] == pytest.approx(-1 / 0.15)
    assert B[6, 0] == B[7, 1] == pytest.approx(1 / 0.15)
    assert B[5, 2] == pytest.approx(1 / P["mass"])


# ---------- L4.4: safety ----------

def test_L4_4_angle_clamp():
    roll, pitch, _, thrust = ll.to_cflib(radians(25), radians(-25), 0.0, P)[:4]
    assert (roll, pitch) == (LAB["angle_clamp"], -LAB["angle_clamp"])


@pytest.mark.parametrize("pos,trip", [((0, 0, 1.0), False), ((2.1, 0, 1.0), True), ((0, 0, 0.05), True),
                                      ((0, -1.49, 1.49), False)])
def test_L4_4_workspace_box(pos, trip):
    s = ll.Safety(LAB["workspace"])
    assert s.check(np.array(pos)) == trip
    assert s.tripped == trip


def test_L4_4_safety_latches():
    s = ll.Safety(LAB["workspace"])
    s.check(np.array([2.5, 0, 1]))
    assert s.check(np.array([0.0, 0, 1])) is True


# ---------- DL10: the paper's circle ----------

def test_circle_reference():
    t = np.linspace(0, duration("circle"), 4000)
    p = np.array([position("circle", ti, 1.0) for ti in t])
    assert np.allclose(p[0], 0)
    r = np.linalg.norm(p[:, :2] - np.array([-0.8, 0]), axis=1)
    assert np.allclose(r[t > 3], 0.8, atol=1e-9)
    v = np.array([np.linalg.norm(reference("circle", ti)[1]) for ti in t[t > 3]])
    assert np.allclose(v, 0.5, atol=1e-3)


# ---------- L5.1: radio delay scale, jitter, loss, outages ----------

def test_L5_1_radio_jitter_in_order_and_bounded():
    r = ll.Radio(0.02, jitter=0.01, seed=4)
    sent = [k * 0.01 for k in range(2000)]
    for t in sent:
        r.send(t, (t,))
    got = r.deliver(1e9)
    ts = [g[0] for g in got]
    assert ts == sorted(ts) and len(got) == len(sent)
    lat = np.array([a - s for s, _, a in r.log])
    assert lat.min() >= 0.02 - 1e-12 and lat.max() <= 0.03 + 0.01 + 1e-12   # in-order can add at most one gap
    assert np.mean(lat) == pytest.approx(0.025, abs=0.002)


def test_L5_1_radio_loss_rate():
    r = ll.Radio(0.01, loss=0.05, seed=5)
    n = 100000
    for k in range(n):
        r.send(k * 0.01, (k,))
    assert len(r.deliver(1e9)) / n == pytest.approx(0.95, abs=0.01 * 0.95)


def test_L5_1_radio_outage_drops_everything_in_the_gap():
    r = ll.Radio(0.01, outages=[(1.0, 0.3)])
    for k in range(300):
        r.send(k * 0.01, (k,))
    got = [g[0] for g in r.deliver(1e9)]
    assert not any(1.0 - 1e-9 <= t < 1.3 - 1e-9 for t in got)
    assert len(got) == 300 - 30


def test_L5_1_radio_seeded():
    a, b = ll.Radio(0.01, jitter=0.01, loss=0.05, seed=9), ll.Radio(0.01, jitter=0.01, loss=0.05, seed=9)
    for k in range(500):
        a.send(k * 0.01, (k,)), b.send(k * 0.01, (k,))
    assert a.deliver(1e9) == b.deliver(1e9)


# ---------- L5.5 (offline half): trim error offset prediction ----------

@pytest.mark.parametrize("e", [-0.10, -0.05, 0.05, 0.10])
def test_L5_5_offset_prediction(e):
    """Model mass m (1 + e): the hover command m (1 + e) g is off by e m g, and the LQR's z gain closes it
    at a steady offset z = e m g / K_zz (designed with the model mass). Checked on the linear true plant."""
    m_true = P["mass"]
    mod = lab_lqr.design(P, tau_att=0.108, mass=m_true * (1 + e), pos_tol=STEP_L_POS_TOL)
    tru = lab_lqr.design(P, tau_att=0.108, pos_tol=STEP_L_POS_TOL)
    K = mod["K"]
    x = np.zeros(8)
    for _ in range(3000):
        dT = (m_true * (1 + e) - m_true) * 9.81 - K[2] @ x     # thrust deviation the plant sees from trim
        u = -K @ x
        u[2] = dT
        x = tru["Ad"] @ x + tru["Bd"] @ u
    pred = lab_lqr.trim_offset(P, 0.108, e, pos_tol=STEP_L_POS_TOL)
    assert x[2] == pytest.approx(pred, rel=1e-3)
    assert np.sign(pred) == np.sign(e)
