"""Build step 5: the in-flight sequence around Algorithm 1 (claude/REQUIREMENTS.md S5.5 to S5.10).

The Webots controller calls Learner.step once per control step with the model input du_m = -K x and the
monitor's outputs, and applies whatever deviation input it returns.

    MODEL      du = du_m. Leaves for PROBE when Eq. 40 fires (mode "switch": anchored, ||x||_Q > x_min and
               xi^2 eta2 > den, the same condition as switching.switch_index), or at the first anchored step
               whatever eta says (mode "always", the always-learn baseline of S5.9). Mode "off" never leaves,
               and returns du_m itself, so flight is bit-identical to the controller without this module.
    PROBE      du = du_m + u_b for T_PE seconds, recording (x, u_b). Then Algorithm 1 per chain (algorithm1).
    COMPOSITE  du = du_m - K~ x.
    FALLBACK   du = du_m, for good: the safety check tripped (deviation #18), or the data were not exciting.
"""
import numpy as np

import algorithm1 as a1
from mismatch import X_MIN

MODEL, PROBE, COMPOSITE, FALLBACK = 0, 1, 2, 3
MODES = ("off", "switch", "always")


class Learner:
    def __init__(self, mode, xi, K, t_pe=a1.T_PE, x_min=X_MIN, seed=0, amp=a1.PROBE_AMP, window=a1.WINDOW,
                 dt=a1.DT, probe=None, safety=None, learn=None):
        """dt: control period (data_spent). probe, safety, learn: override the realistic-profile defaults
        (lab profile, step M: lab_learning.make_learner). learn(X, U) returns (K_tilde, info) and raises
        algorithm1.NotExcited on rank-deficient data."""
        if mode not in MODES:
            raise ValueError(f"learning mode must be one of {MODES}, got {mode!r}")
        self.mode, self.xi, self.K, self.t_pe, self.x_min, self.window = mode, xi, K, t_pe, x_min, window
        self.probe = a1.Probe(seed=seed, amp=amp) if probe is None else probe
        self.safety = a1.SafetyFallback() if safety is None else safety
        self.dt = dt
        self._learn = learn
        self._recorded = None    # du_m of the step whose input was just recorded (for applied())
        self.phase = MODEL
        self.t_switch = None
        self.K_tilde = None
        self.fell_back = None
        self.data_spent = 0.0
        self.info = None
        self._X, self._U = [], []

    def _triggered(self, eta2, den, x_norm, anchored):
        if self.mode == "switch":
            return anchored and x_norm > self.x_min and eta2 > 0 and self.xi ** 2 * eta2 > den
        return self.mode == "always" and anchored

    def applied(self, u_sent):
        """Clamp-aware bookkeeping (step M DM10): u_sent is the deviation input actually sent (after any
        clamp or quantisation) on the step just taken. If that step recorded probe data, the recorded
        behavior input becomes u_sent - du_m, the augmentation the plant really received."""
        if self._recorded is not None:
            self._U[-1] = np.asarray(u_sent, float) - self._recorded
            self._recorded = None

    def step(self, t, x, du_m, eta2, den, x_norm, anchored, att):
        self._recorded = None
        if self.phase == MODEL:
            if not self._triggered(eta2, den, x_norm, anchored):
                return du_m
            self.phase, self.t_switch = PROBE, t
        if self.phase == FALLBACK:
            return du_m
        if self.safety.check(att, x_norm):
            self.phase, self.fell_back = FALLBACK, "safety"
            return du_m
        if self.phase == PROBE:
            if t - self.t_switch < self.t_pe - 1e-9:
                u_b = self.probe(t - self.t_switch)
                self._X.append(np.array(x, float))
                self._U.append(u_b)
                self._recorded = np.array(du_m, float)
                return du_m + u_b
            self.data_spent = len(self._X) * self.dt   # seconds of probing
            try:
                if self._learn is None:
                    res = a1.learn_chains(np.array(self._X), np.array(self._U), W=self.window)
                    self.K_tilde = a1.assemble(res)
                    self.info = {name: r["info"] for name, r in res.items()}
                else:
                    self.K_tilde, self.info = self._learn(np.array(self._X), np.array(self._U))
            except a1.NotExcited as e:
                self.phase, self.fell_back, self.info = FALLBACK, "not excited", str(e)
                return du_m
            self.phase = COMPOSITE
        return du_m - self.K_tilde @ x
