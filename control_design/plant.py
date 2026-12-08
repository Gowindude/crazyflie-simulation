"""Plant-side effects the Webots model does not have on its own (step R). This is part of the simulated
drone, not the controller: the controller never reads anything from here.

MotorLag: each rotor speed follows its command through a first-order lag, exact ZOH discretisation
w[k+1] = a w[k] + (1 - a) w_cmd[k], a = exp(-dt / tau). tau = 0 passes commands straight through.
"""
from math import exp

import numpy as np


class MotorLag:
    def __init__(self, tau, dt, n=4, w0=0.0):
        """w0: initial rotor speed (scalar or per rotor). 0 = rotors at rest."""
        self.a = exp(-dt / tau) if tau > 0 else 0.0
        self.w = np.zeros(n) + w0

    def step(self, w_cmd):
        if self.a == 0.0:
            self.w = np.array(w_cmd, dtype=float)
            return w_cmd
        self.w = self.a * self.w + (1 - self.a) * np.asarray(w_cmd, dtype=float)
        return self.w.copy()
