"""Offline requirements for step R part 3, sensing (claude/REQUIREMENTS.md RH4).

Plant side (sensors.Sensors): BMI088 gyro and accelerometer with datasheet noise density and the
firmware's 2nd-order low-pass filters, Lighthouse position at a fixed rate with noise and latency, and an
attitude reference (stand-in for accelerometer tilt + Lighthouse yaw) with noise.
Controller side (estimator.Estimator): per-axis Kalman filter on [position, velocity] driven by the
accelerometer rotated to the world frame and corrected by the position fixes; attitude integrates the
gyro through the Euler kinematics with a complementary correction toward the reference.
"""
from math import cos, pi, sin, sqrt

import numpy as np
import pytest

import hardware
from estimator import Estimator, rotation
from sensors import LowPass2, Sensors, acc_sigma, gyro_sigma

P = hardware.PROFILES["cf21_lighthouse"]
CFG, DT = P["sensing"], P["dt"]
G = 9.81


def quiet(**over):
    """The profile's sensing with some noise or latency switched off."""
    c = dict(CFG)
    c.update(over)
    return c


def test_profiles_carry_sensing():
    assert hardware.PROFILES["ideal"]["sensing"] is None
    assert CFG["pos_rate"] == 50 and CFG["pos_std"] == pytest.approx(0.0007)
    assert CFG["pos_latency"] == pytest.approx(0.010)
    assert CFG["gyro_nd"] == pytest.approx(0.014) and CFG["gyro_lpf"] == 80
    assert CFG["acc_nd"] == pytest.approx(175e-6) and CFG["acc_lpf"] == 30


# ---------- RH4.1: noise is seeded and has the right size ----------

def run_sensors(cfg, seed, steps=200):
    s = Sensors(cfg, DT, seed=seed)
    out = []
    for k in range(steps):
        m = s.measure(k * DT, np.array([0.1 * k * DT, 0, 1]), np.zeros(3), np.zeros(3), np.array([0, 0, G]))
        out.append(np.concatenate([m["gyro"], m["acc"], m["att_ref"], m["pos"] if m["pos"] is not None else np.full(3, np.nan)]))
    return np.array(out)


def test_RH4_1_same_seed_same_noise_different_seed_different():
    a, b, c = run_sensors(CFG, 7), run_sensors(CFG, 7), run_sensors(CFG, 8)
    assert np.array_equal(a, b, equal_nan=True)
    assert not np.array_equal(a, c, equal_nan=True)


def test_RH4_1_noise_statistics_match_the_profile():
    n = 100_000
    s = Sensors(quiet(gyro_lpf=None, acc_lpf=None), DT, seed=1)
    gy, ac, pos, att = [], [], [], []
    for k in range(n):
        m = s.measure(k * DT, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))
        gy.append(m["gyro"]), ac.append(m["acc"]), att.append(m["att_ref"])
        if m["pos"] is not None:
            pos.append(m["pos"])
    assert np.std(gy) == pytest.approx(gyro_sigma(CFG, DT), rel=0.05)
    assert np.std(ac) == pytest.approx(acc_sigma(CFG, DT), rel=0.05)
    assert np.std(pos) == pytest.approx(CFG["pos_std"], rel=0.05)
    assert np.std(att) == pytest.approx(CFG["att_ref_std"], rel=0.05)
    # datasheet conversion: density * sqrt(Nyquist bandwidth)
    assert gyro_sigma(CFG, DT) == pytest.approx(0.014 * pi / 180 * sqrt(1 / (2 * DT)))
    assert acc_sigma(CFG, DT) == pytest.approx(175e-6 * G * sqrt(1 / (2 * DT)))


@pytest.mark.parametrize("cutoff", [30.0, 80.0])
def test_RH4_1_lowpass_is_2nd_order_butterworth(cutoff):
    f = LowPass2(cutoff, 1 / DT)
    # unity DC gain
    for _ in range(2000):
        y = f.apply(1.0)
    assert y == pytest.approx(1.0, rel=1e-9)
    # -3 dB at the cutoff
    f = LowPass2(cutoff, 1 / DT)
    t = np.arange(20000) * DT
    y = np.array([f.apply(v) for v in np.sin(2 * pi * cutoff * t)])
    assert np.abs(y[-5000:]).max() == pytest.approx(1 / sqrt(2), rel=0.03)


# ---------- RH4.2: position timing and latency ----------

def test_RH4_2_position_rate_latency_and_hold():
    s = Sensors(quiet(pos_std=0.0), DT, seed=0)
    period, lag = round(1 / (CFG["pos_rate"] * DT)), round(CFG["pos_latency"] / DT)
    truth = lambda k: np.array([k * 1e-3, -k * 2e-3, 1 + k * 1e-4])
    for k in range(300):
        m = s.measure(k * DT, truth(k), np.zeros(3), np.zeros(3), np.zeros(3))
        if k % period == 0:
            assert m["pos"] is not None
            assert np.allclose(m["pos"], truth(max(k - lag, 0)), atol=1e-15)
        else:
            assert m["pos"] is None


# ---------- RH4.3: estimator ----------

def trajectory(k):
    """Smooth 3D motion with roll/pitch/yaw oscillation: true pos, vel, world acc, att, body rates."""
    t = k * DT
    w = 2 * pi * 0.5
    pos = np.array([0.2 * sin(w * t), 0.1 * cos(w * t), 1 + 0.05 * sin(2 * w * t)])
    vel = np.array([0.2 * w * cos(w * t), -0.1 * w * sin(w * t), 0.1 * w * cos(2 * w * t)])
    acc = np.array([-0.2 * w ** 2 * sin(w * t), -0.1 * w ** 2 * cos(w * t), -0.2 * w ** 2 * sin(2 * w * t)])
    att = np.array([0.1 * sin(w * t), 0.08 * cos(w * t), 0.3 * sin(0.5 * w * t)])
    datt = np.array([0.1 * w * cos(w * t), -0.08 * w * sin(w * t), 0.15 * w * cos(0.5 * w * t)])
    phi, th = att[0], att[1]
    # body rates from Euler rates (inverse kinematics, ZYX)
    rates = np.array([datt[0] - sin(th) * datt[2],
                      cos(phi) * datt[1] + sin(phi) * cos(th) * datt[2],
                      -sin(phi) * datt[1] + cos(phi) * cos(th) * datt[2]])
    return pos, vel, acc, att, rates


def fly_estimator(cfg, steps=5000, seed=0):
    s, e = Sensors(cfg, DT, seed=seed), Estimator(cfg, DT)
    err = []
    for k in range(steps):
        pos, vel, acc, att, rates = trajectory(k)
        f_body = rotation(att).T @ (acc + np.array([0, 0, G]))   # what an accelerometer reads
        est = e.update(s.measure(k * DT, pos, att, rates, f_body))
        da = (est["att"] - att + pi) % (2 * pi) - pi
        err.append(np.concatenate([est["pos"] - pos, est["vel"] - vel, da, est["rates"] - rates]))
    return np.array(err)


def test_RH4_3_noise_free_estimator_tracks_truth():
    err = fly_estimator(quiet(gyro_nd=0.0, acc_nd=0.0, pos_std=0.0, att_ref_std=0.0, pos_latency=0.0,
                              gyro_lpf=None, acc_lpf=None))
    settled = err[1000:]
    assert np.abs(settled[:, 0:3]).max() < 1e-3     # m
    assert np.abs(settled[:, 3:6]).max() < 1e-2     # m/s
    assert np.abs(settled[:, 6:9]).max() < 1e-3     # rad
    assert np.abs(settled[:, 9:12]).max() < 1e-12   # rad/s, rates are the gyro


@pytest.mark.parametrize("seed", range(3))
def test_RH4_3_noisy_estimator_error_bounds(seed):
    err = fly_estimator(CFG, seed=seed)[1000:]
    rms = np.sqrt((err ** 2).mean(0))
    print(f"\n  seed {seed}: RMS pos {1000 * rms[0:3].max():.2f} mm, vel {1000 * rms[3:6].max():.1f} mm/s, "
          f"att {np.degrees(rms[6:9].max()):.2f} deg, rates {np.degrees(rms[9:12].max()):.2f} deg/s")
    assert rms[0:3].max() < 0.01       # 1 cm: 10 ms latency at up to 0.63 m/s alone is about 6 mm peak
    assert rms[3:6].max() < 0.05       # 5 cm/s
    assert rms[6:9].max() < 0.02       # about 1.1 deg
    assert rms[9:12].max() < 0.05      # about 3 deg/s


def test_rotation_is_zyx():
    phi, th, psi = 0.1, -0.2, 0.7
    Rx = np.array([[1, 0, 0], [0, cos(phi), -sin(phi)], [0, sin(phi), cos(phi)]])
    Ry = np.array([[cos(th), 0, sin(th)], [0, 1, 0], [-sin(th), 0, cos(th)]])
    Rz = np.array([[cos(psi), -sin(psi), 0], [sin(psi), cos(psi), 0], [0, 0, 1]])
    assert np.allclose(rotation(np.array([phi, th, psi])), Rz @ Ry @ Rx)
