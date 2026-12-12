"""Vicon motion capture model (step L, plant side, DL4): position and attitude frames at a fixed rate, each
the true state `latency` seconds earlier plus white noise. Seeded, so the same seed gives the same frames.
"""
from math import radians

import numpy as np


class Vicon:
    def __init__(self, cfg, dt, seed=0):
        self.dt = dt
        self.period = 1.0 / cfg["vicon_rate"]
        self.lat_steps = int(round(cfg["vicon_latency"] / dt))
        self.pos_std = cfg["vicon_pos_std"]
        self.att_std = radians(cfg["vicon_att_std"])
        self.rng = np.random.default_rng(seed)
        self.hist = []            # (t, pos, att) of the true state, newest last
        self.next_frame = 0.0

    def record(self, t, pos, att):
        self.hist.append((t, np.array(pos, float), np.array(att, float)))
        if len(self.hist) > self.lat_steps + 2:
            self.hist.pop(0)

    def read(self, t):
        """A new frame when one is due at time t, else None. The frame is stamped with its capture time."""
        if t + 1e-9 < self.next_frame or len(self.hist) <= self.lat_steps:
            return None
        self.next_frame += self.period
        tc, pos, att = self.hist[-1 - self.lat_steps]
        return {"t": tc, "t_avail": t,
                "pos": pos + self.pos_std * self.rng.standard_normal(3),
                "att": att + self.att_std * self.rng.standard_normal(3)}
