"""The off-board side of the lab pipeline (step L, controller side), plus the radio between PC and drone.

- to_cflib: physical command (phi, theta in rad, Webots ENU; total thrust T in N) to cflib send_setpoint
  arguments (roll deg, pitch deg, yaw rate deg/s, thrust uint16), with the DL11 angle clamp. cflib's pitch
  is positive nose down (ENU theta), because cflib negates it on send and the firmware's legacy pitch is
  nose up. Yaw rate is always 0 (DL8).
- pack: what cflib's commander.send_setpoint puts on the radio: (roll, -pitch, yawrate, thrust), with its
  range check on thrust.
- Radio: delivers each packet a fixed delay after it is sent (DL4).
- VelocityFilter: finite difference of Vicon position through a first-order low-pass (DL5).
- VelocityKF, ThrustPath: step M velocity Kalman filter and its known thrust input (DM1, DM16).
- Safety: workspace box (DL11), latches once tripped.
"""
from math import cos, degrees, exp, pi, radians, sin

from collections import deque

import numpy as np

UINT16_MAX = 65535


def to_cflib(phi, theta, T, profile):
    lab = profile["lab"]
    c = lab["angle_clamp"]
    roll, pitch = degrees(phi), degrees(theta)
    clamped = abs(roll) > c or abs(pitch) > c
    roll, pitch = max(-c, min(c, roll)), max(-c, min(c, pitch))
    thrust = int(round(T / 4 / profile["thrust_cap"] * UINT16_MAX))
    return roll, pitch, 0.0, max(0, min(UINT16_MAX, thrust)), clamped


def sent_command(cmd, profile):
    """Inverse of to_cflib: the (phi, theta, T) in rad, rad, N that a to_cflib result actually commands, after
    its angle clamp and uint16 thrust rounding (step M DM10, the learner's clamp-aware bookkeeping)."""
    roll, pitch, _, thrust = cmd[:4]
    return radians(roll), radians(pitch), thrust / UINT16_MAX * 4 * profile["thrust_cap"]


def pack(roll, pitch, yawrate, thrust):
    if thrust > 0xFFFF or thrust < 0:
        raise ValueError("Thrust must be between 0 and 0xFFFF")
    return (float(roll), -float(pitch), float(yawrate), int(thrust))


class Radio:
    """Delivers each packet `delay` (+ uniform 0..jitter) after it is sent, in order (a packet never
    overtakes an earlier one); drops a fraction `loss` at random and everything sent inside an outage
    window (start, duration). Seeded (L5.1, DL12)."""

    def __init__(self, delay, jitter=0.0, loss=0.0, outages=(), seed=0):
        self.delay, self.jitter, self.loss, self.outages = delay, jitter, loss, list(outages)
        self.rng = np.random.default_rng(seed)
        self.queue = []          # (arrival time, time sent, packet)
        self.last_arrival = -np.inf
        self.log = []            # (time sent, packet, arrival) of every packet that was not dropped

    def send(self, t, packet):
        if any(s - 1e-9 <= t < s + d - 1e-9 for s, d in self.outages):
            return
        if self.loss and self.rng.random() < self.loss:
            return
        arrival = t + self.delay + (self.rng.uniform(0, self.jitter) if self.jitter else 0.0)
        arrival = max(arrival, self.last_arrival)
        self.last_arrival = arrival
        self.queue.append((arrival, t, packet))
        self.log.append((t, packet, arrival))

    def deliver(self, t):
        """Packets that have arrived by time t, oldest first, as (time sent, packet)."""
        out = [(s, p) for a, s, p in self.queue if t + 1e-9 >= a]
        self.queue = [q for q in self.queue if t + 1e-9 < q[0]]
        return out


class VelocityFilter:
    def __init__(self, cutoff_hz):
        self.wc = 2 * pi * cutoff_hz
        self.prev = None
        self.v = np.zeros(3)

    def update(self, pos, t):
        if self.prev is None:
            self.prev = (t, np.array(pos, float))
            return self.v.copy()
        t0, p0 = self.prev
        dt = t - t0
        if dt <= 0:
            return self.v.copy()
        raw = (pos - p0) / dt
        a = exp(-self.wc * dt)
        self.v = a * self.v + (1 - a) * raw
        self.prev = (t, np.array(pos, float))
        return self.v.copy()


class ThrustPath:
    """Step M addendum 2 (DM16): the thrust the drone actually produces, as the KF's known input. The command
    reaches the drone `delay` later (radio) and the rotors follow it with a first-order lag `tau`, stepped once per
    KF predict (`period`): y_k = a y_{k-1} + (1 - a) u_{k-d}, a = exp(-period / tau), d = round(delay / period).
    Before d commands exist, and as the initial y, the first command is used (the drone starts at hover)."""

    def __init__(self, delay, tau, period):
        self.d = int(round(delay / period))
        self.a = exp(-period / tau) if tau > 0 else 0.0
        self.buf = []
        self.y = None

    def step(self, u):
        if self.y is None:
            self.y = float(u)
            self.buf = [float(u)] * self.d
        self.buf.append(float(u))
        u_d = self.buf.pop(0)
        self.y = self.a * self.y + (1.0 - self.a) * u_d
        return self.y


class VelocityKF:
    """Step M velocity estimate (DM1, deviation #23). One linear Kalman filter per world axis on [p, v],
    run at each Vicon frame. Predict: v' = a with a = R(phi, theta, psi) [0, 0, T] / m - [0, 0, g], where the
    attitude is the Vicon-measured one and T the latest thrust command (N), so a is a known input and the
    filter stays linear in its state. Correct: Vicon position. It never uses the commanded tilt or the
    attitude time constant, so it does not carry the step M mismatch (C1).
    sigma_a: unmodeled acceleration (m/s^2, white, per axis); sigma_p: Vicon position noise (m)."""
    G = 9.81

    def __init__(self, mass, sigma_a=0.1, sigma_p=0.0003, p0_var=1e-4, v0_var=1e-2, thrust_path=None):
        self.mass, self.sa, self.sp = mass, sigma_a, sigma_p
        self.thrust_path = thrust_path                 # ThrustPath or None (the step M KF: raw command)
        self.x = None                                  # 3 x 2: rows are axes, columns [p, v]
        self.P = None                                  # 3 x 2 x 2
        self.t = None
        self.p0_var, self.v0_var = p0_var, v0_var

    @classmethod
    def accel(cls, att, thrust, mass):
        ph, th, ps = att
        z_b = np.array([cos(ph) * sin(th) * cos(ps) + sin(ph) * sin(ps),
                        cos(ph) * sin(th) * sin(ps) - sin(ph) * cos(ps),
                        cos(ph) * cos(th)])
        return z_b * thrust / mass - np.array([0.0, 0.0, cls.G])

    def update(self, pos, att, thrust, t):
        pos = np.asarray(pos, float)
        if self.x is None:
            self.x = np.column_stack([pos, np.zeros(3)])
            self.P = np.tile(np.diag([self.p0_var, self.v0_var]), (3, 1, 1))
            self.t = t
            return self.x[:, 1].copy()
        dt = t - self.t
        if dt > 0:
            F = np.array([[1.0, dt], [0.0, 1.0]])
            Gv = np.array([dt * dt / 2, dt])
            Qn = np.outer(Gv, Gv) * self.sa ** 2
            if self.thrust_path is not None:
                thrust = self.thrust_path.step(thrust)
            a = self.accel(att, thrust, self.mass)
            for i in range(3):
                self.x[i] = F @ self.x[i] + Gv * a[i]
                self.P[i] = F @ self.P[i] @ F.T + Qn
            self.t = t
        r = self.sp ** 2
        for i in range(3):
            S = self.P[i][0, 0] + r
            Kg = self.P[i][:, 0] / S
            self.x[i] = self.x[i] + Kg * (pos[i] - self.x[i][0])
            self.P[i] = self.P[i] - np.outer(Kg, self.P[i][0, :])
        return self.x[:, 1].copy()


class GyroLog:
    """Step M addendum 4 (DM26): the firmware's gyro samples streamed to the PC over the radio log. record() takes
    each onboard sample (the one the rate loop uses); read(t) returns the newest sample taken at or before
    t - delay (zeros before the first one arrives)."""

    def __init__(self, delay, keep=0.05):
        self.delay, self.keep = delay, keep
        self.buf = deque()
        self.last = np.zeros(3)

    def record(self, t, rates):
        self.buf.append((t, np.array(rates, float)))

    def read(self, t):
        cut = t - self.delay + 1e-12
        while self.buf and self.buf[0][0] <= cut:
            self.last = self.buf.popleft()[1]
        return self.last.copy()


class AttitudeFilter:
    """Step M addendum 4 (DM27): complementary attitude filter on the PC, run at each Vicon frame:
    att <- (1 - a) (att + gyro / f) + a vicon, a = wc / f. Integrates the gyro log at high frequency, follows
    Vicon below wc (rad/s). Starts at the first Vicon attitude. Body rates are used as Euler rates (small angles)."""

    def __init__(self, wc, rate_hz):
        self.a, self.f = wc / rate_hz, rate_hz
        self.att = None

    def update(self, vicon_att, gyro):
        v = np.asarray(vicon_att, float)
        if self.att is None:
            self.att = v.copy()
        else:
            self.att = (1 - self.a) * (self.att + np.asarray(gyro, float) / self.f) + self.a * v
        return self.att.copy()


class Safety:
    def __init__(self, box):
        self.box = box
        self.tripped = False

    def check(self, pos):
        inside = all(lo <= v <= hi for v, (lo, hi) in zip(pos, self.box))
        if not inside:
            self.tripped = True
        return self.tripped
