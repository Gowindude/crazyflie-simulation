"""Sensor models (step R, RH4). Plant side: turns the true state into what the Crazyflie would measure.
The controller never reads true state; it gets these measurements through estimator.Estimator.

- gyro, accelerometer: white noise from the BMI088 noise density (sigma = density * sqrt(Nyquist bandwidth)),
  then the firmware's 2nd-order Butterworth low-pass (lpf2p).
- position (Lighthouse): a fix every 1/pos_rate s, of the true position pos_latency s ago, plus noise.
- attitude reference: stand-in for the slow tilt (accelerometer) and yaw (Lighthouse) corrections the
  firmware estimator gets; true attitude plus noise. Low confidence, see hardware.py.
Noise comes from one seeded generator (CF_SEED), drawn in a fixed order, so runs are reproducible.
"""
from math import cos, pi, sqrt, tan

import numpy as np

G = 9.81


def gyro_sigma(cfg, dt):
    return cfg["gyro_nd"] * pi / 180 * sqrt(1 / (2 * dt))


def acc_sigma(cfg, dt):
    return cfg["acc_nd"] * G * sqrt(1 / (2 * dt))


class LowPass2:
    """2nd-order Butterworth low-pass, bilinear transform, same form as the firmware's lpf2p.
    The first sample initialises the filter at steady state."""

    def __init__(self, cutoff, fs):
        ohm = tan(pi * cutoff / fs)
        c = 1 + 2 * cos(pi / 4) * ohm + ohm ** 2
        self.b0 = ohm ** 2 / c
        self.b1, self.b2 = 2 * self.b0, self.b0
        self.a1 = 2 * (ohm ** 2 - 1) / c
        self.a2 = (1 - 2 * cos(pi / 4) * ohm + ohm ** 2) / c
        self.d1 = self.d2 = None

    def apply(self, x):
        if self.d1 is None:
            self.d1 = self.d2 = x / (self.b0 + self.b1 + self.b2)
        d0 = x - self.d1 * self.a1 - self.d2 * self.a2
        y = d0 * self.b0 + self.d1 * self.b1 + self.d2 * self.b2
        self.d2, self.d1 = self.d1, d0
        return y


class Sensors:
    def __init__(self, cfg, dt, seed=0):
        self.cfg, self.dt = cfg, dt
        self.rng = np.random.default_rng(seed)
        self.s_gyro, self.s_acc = gyro_sigma(cfg, dt), acc_sigma(cfg, dt)
        fs = 1 / dt
        self.f_gyro = [LowPass2(cfg["gyro_lpf"], fs) for _ in range(3)] if cfg["gyro_lpf"] else None
        self.f_acc = [LowPass2(cfg["acc_lpf"], fs) for _ in range(3)] if cfg["acc_lpf"] else None
        self.period = max(1, round(1 / (cfg["pos_rate"] * dt)))
        self.lag = round(cfg["pos_latency"] / dt)
        self.buffer = []
        self.k = 0

    def _filter(self, filters, v):
        return v if filters is None else np.array([f.apply(x) for f, x in zip(filters, v)])

    def measure(self, t, pos, att, rates, acc_body):
        gyro = self._filter(self.f_gyro, np.asarray(rates, float) + self.rng.normal(0, self.s_gyro, 3))
        acc = self._filter(self.f_acc, np.asarray(acc_body, float) + self.rng.normal(0, self.s_acc, 3))
        att_ref = np.asarray(att, float) + self.rng.normal(0, self.cfg["att_ref_std"], 3)
        self.buffer.append(np.array(pos, float))
        self.buffer = self.buffer[-(self.lag + 1):]
        fix = None
        if self.k % self.period == 0:
            fix = self.buffer[0] + self.rng.normal(0, self.cfg["pos_std"], 3)
        self.k += 1
        return {"gyro": gyro, "acc": acc, "att_ref": att_ref, "pos": fix}
