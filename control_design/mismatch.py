"""Model-mismatch monitor, Step 2 of the switching framework. Passive only, it never switches.

eta = x - x_m, where x_m is the hover model (Ad, Bd from design_lqr) driven by the same LQR
deviation input -Kx as the plant. This is Eq. 13 discretised exactly by ZOH.

Departures from the paper, tracked as #2 and #3 in claude/PAPER_DEVIATIONS.md:
- x_m is anchored to the measured state when ||x|| first exceeds x_min, not at t0, and released
  once the excursion has been regulated (below x_min/2). Each disturbance is its own regulation
  problem, so x_m cannot drift open-loop through a whole flight.
- Norms are Q/R weighted. Eq. 17 then reads ||eta||_Q^2 <= (||x||_Q^2 + ||u_m||_R^2) / xi^2.

update() returns the pieces without xi. The switch condition is eta2 > den / xi^2, so
xi_crit = sqrt(den / eta2) is the smallest xi that would trip at that instant.
"""
import os
from math import pi

import numpy as np

from design_lqr import Ad, Bd, Q, R

QH = np.sqrt(np.diag(Q))
RH = np.sqrt(np.diag(R))

# In weighted units, 1.0 is one Bryson tolerance, e.g. 3 cm of position error on its own
X_MIN = float(os.environ.get("CF_XMIN", 1.0))


class MismatchMonitor:
    def __init__(self, x_min=X_MIN, Ad=Ad, Bd=Bd, qh=None, rh=None, yaw_index=8):
        """Ad, Bd: the model x_m is propagated with. Defaults to the controller's model (design_lqr).
        qh: sqrt of the state weight diagonal, defaults to the controller's (zeros on lag states).
        rh: sqrt of the input weight diagonal, defaults to the controller's. yaw_index: the wrapped yaw
        error entry, None when the model has no yaw state (the lab model, step M)."""
        self.x_min = x_min
        self.Ad, self.Bd = Ad, Bd
        self.qh = QH if qh is None else qh
        self.rh = RH if rh is None else rh
        self.yaw_index = yaw_index
        self.x_m = None

    def update(self, x, du):
        """Call once per control step with the 12-state error x and the deviation input du = -K x
        about to be applied. Returns (eta2, den, x_norm, anchored), all in weighted norms."""
        x_norm = float(np.linalg.norm(self.qh * x))

        if self.x_m is None and x_norm > self.x_min:
            self.x_m = x.copy()
        elif self.x_m is not None and x_norm < self.x_min / 2:
            self.x_m = None

        anchored = self.x_m is not None
        eta2 = 0.0
        if anchored:
            eta = x - self.x_m
            if self.yaw_index is not None:
                i = self.yaw_index
                eta[i] = (eta[i] + pi) % (2 * pi) - pi  # yaw error is wrapped, x_m is not
            eta2 = float(np.sum((self.qh * eta) ** 2))
            self.x_m = self.Ad @ self.x_m + self.Bd @ du

        den = x_norm ** 2 + float(np.sum((self.rh * du) ** 2))
        return eta2, den, x_norm, anchored
