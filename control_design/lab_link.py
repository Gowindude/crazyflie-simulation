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


class Safety:
    def __init__(self, box):
        self.box = box
        self.tripped = False

    def check(self, pos):
        inside = all(lo <= v <= hi for v, (lo, hi) in zip(pos, self.box))
        if not inside:
            self.tripped = True
        return self.tripped
