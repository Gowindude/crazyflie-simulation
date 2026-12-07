"""State estimator (step R, RH4). Controller side: what runs on the drone, from measurements only.

- body rates: the filtered gyro.
- attitude: integrate the gyro through the ZYX Euler kinematics, with a complementary correction toward
  the attitude reference at att_crossover Hz.
- position, velocity: one Kalman filter per world axis on [p, v], predicted with the accelerometer rotated
  to the world frame minus gravity, corrected by each position fix. Process noise covers accelerometer
  noise plus the acceleration error from an attitude error of att_ref_std (g * angle).
"""
from math import cos, exp, pi, sin, tan

import numpy as np

from sensors import acc_sigma

G = 9.81


def rotation(att):
    """Body to world, ZYX: Rz(psi) Ry(theta) Rx(phi)."""
    phi, th, psi = att
    cf, sf, ct, st, cp, sp = cos(phi), sin(phi), cos(th), sin(th), cos(psi), sin(psi)
    return np.array([[cp * ct, cp * st * sf - sp * cf, cp * st * cf + sp * sf],
                     [sp * ct, sp * st * sf + cp * cf, sp * st * cf - cp * sf],
                     [-st, ct * sf, ct * cf]])


def euler_rates(att, rates):
    phi, th = att[0], att[1]
    p, q, r = rates
    return np.array([p + sin(phi) * tan(th) * q + cos(phi) * tan(th) * r,
                     cos(phi) * q - sin(phi) * r,
                     (sin(phi) * q + cos(phi) * r) / cos(th)])


def wrap(a):
    return (a + pi) % (2 * pi) - pi


class Estimator:
    def __init__(self, cfg, dt):
        self.dt = dt
        self.alpha = 1 - exp(-2 * pi * cfg["att_crossover"] * dt)
        self.F = np.array([[1, dt], [0, 1]])
        self.B = np.array([dt ** 2 / 2, dt])
        s_a2 = acc_sigma(cfg, dt) ** 2 + (G * cfg["att_ref_std"]) ** 2
        self.Qk = max(s_a2, 1e-12) * np.outer(self.B, self.B)
        self.Rk = max(cfg["pos_std"] ** 2, 1e-12)
        self.att = None
        self.X = None                      # 3 axes x [p, v]
        self.P = None

    def update(self, m):
        rates = np.array(m["gyro"], float)
        if self.att is None:
            self.att = np.array(m["att_ref"], float)
        else:
            self.att = self.att + self.dt * euler_rates(self.att, rates)
            self.att = self.att + self.alpha * wrap(np.asarray(m["att_ref"]) - self.att)
            self.att[2] = wrap(self.att[2])
        if self.X is None:
            if m["pos"] is None:
                raise ValueError("estimator needs a position fix on its first update")
            self.X = np.stack([m["pos"], np.zeros(3)], 1).astype(float)
            self.P = [np.diag([1e-2, 1.0]) for _ in range(3)]
        else:
            a = rotation(self.att) @ np.asarray(m["acc"], float) - np.array([0, 0, G])
            for i in range(3):
                self.X[i] = self.F @ self.X[i] + self.B * a[i]
                self.P[i] = self.F @ self.P[i] @ self.F.T + self.Qk
        if m["pos"] is not None:
            for i in range(3):
                S = self.P[i][0, 0] + self.Rk
                Kg = self.P[i][:, 0] / S
                self.X[i] = self.X[i] + Kg * (m["pos"][i] - self.X[i][0])
                self.P[i] = self.P[i] - np.outer(Kg, self.P[i][0, :])
        return {"pos": self.X[:, 0].copy(), "vel": self.X[:, 1].copy(), "att": self.att.copy(), "rates": rates}
