"""The off-board side of the lab pipeline (step L, controller side), plus the radio between PC and drone.

- to_cflib: physical command (phi, theta in rad, Webots ENU; total thrust T in N) to cflib send_setpoint
  arguments (roll deg, pitch deg, yaw rate deg/s, thrust uint16), with the DL11 angle clamp. cflib's pitch
  is positive nose down (ENU theta), because cflib negates it on send and the firmware's legacy pitch is
  nose up. Yaw rate is always 0 (DL8).
- pack: what cflib's commander.send_setpoint puts on the radio: (roll, -pitch, yawrate, thrust), with its
  range check on thrust.
- Radio: delivers each packet a fixed delay after it is sent (DL4).
- VelocityFilter: finite difference of Vicon position through a first-order low-pass (DL5).
- Safety: workspace box (DL11), latches once tripped.
"""
from math import degrees, exp, pi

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


def pack(roll, pitch, yawrate, thrust):
    if thrust > 0xFFFF or thrust < 0:
        raise ValueError("Thrust must be between 0 and 0xFFFF")
    return (float(roll), -float(pitch), float(yawrate), int(thrust))


class Radio:
    def __init__(self, delay):
        self.delay = delay
        self.queue = []

    def send(self, t, packet):
        self.queue.append((t, packet))

    def deliver(self, t):
        """Packets whose delay has elapsed by time t, oldest first, as (time sent, packet)."""
        out = [q for q in self.queue if t + 1e-9 >= q[0] + self.delay]
        self.queue = [q for q in self.queue if t + 1e-9 < q[0] + self.delay]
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


class Safety:
    def __init__(self, box):
        self.box = box
        self.tripped = False

    def check(self, pos):
        inside = all(lo <= v <= hi for v, (lo, hi) in zip(pos, self.box))
        if not inside:
            self.tripped = True
        return self.tripped
