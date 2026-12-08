"""Build step 4: switching condition, cost and Definition 2 ratio, computed offline from a log.

Control does not change in step 4, so the Eq. 40 switch for any xi can be read from the logged
eta2, den, x_norm and anchored columns (W2 shows they match an independent recompute). A log is the
dict that run_tests.load returns, or any dict with the same columns.

Switch: first step that is anchored, has ||x||_Q > x_min and xi > xi_crit = sqrt(den / eta2),
i.e. xi^2 eta2 > den (Eq. 40 in weighted norms, PAPER_DEVIATIONS #2). Equality does not switch.
"""
import numpy as np

from design_lqr import NX, R, DT, Q_STATE, state_weight
from mismatch import X_MIN

STATE_COLS = ["ex", "ey", "ez", "evx", "evy", "evz", "eroll", "epitch", "eyaw", "p", "q", "r"]
DU_COLS = ["du_F", "du_tx", "du_ty", "du_tz"]
UA_COLS = ["ua_F", "ua_tx", "ua_ty", "ua_tz"]  # controller's lag-state estimate (16-state model)


def guarded(d, x_min=X_MIN):
    return (d["anchored"] > 0) & (d["x_norm"] > x_min) & (d["eta2"] > 0)


def xi_crit_series(d, x_min=X_MIN):
    """xi_crit per step, inf where the Eq. 40 guard is off."""
    out = np.full(len(d["eta2"]), np.inf)
    g = guarded(d, x_min)
    out[g] = np.sqrt(d["den"][g] / d["eta2"][g])
    return out


def switch_index(d, xi, x_min=X_MIN):
    """First step where Eq. 40 fires for this xi, or None."""
    hits = np.flatnonzero(guarded(d, x_min) & (xi ** 2 * d["eta2"] > d["den"]))
    return int(hits[0]) if len(hits) else None


def anchor_index(d, i):
    """First step of the anchored excursion that contains step i."""
    anchored = d["anchored"] > 0
    while i > 0 and anchored[i - 1]:
        i -= 1
    return i


def switch_delay(d, xi, x_min=X_MIN):
    """Seconds from the anchor of the switching excursion to the switch, or None if it never switches."""
    i = switch_index(d, xi, x_min)
    if i is None:
        return None
    return float(d["t"][i] - d["t"][anchor_index(d, i)])


def calibrate_xi(logs, margin, x_min=X_MIN):
    """xi = min xi_crit over healthy logs / margin (deviation #13). Logs that never anchor are skipped."""
    floor = min(xi_crit_series(d, x_min).min() for d in logs)
    if not np.isfinite(floor):
        raise ValueError("no calibration run reached the Eq. 40 guard, cannot pick xi")
    return float(floor / margin)


def states(d, nx=NX):
    """Model state x (12 physical states, plus the 4 lag-state estimates for a 16-state model) and du."""
    cols = STATE_COLS + (UA_COLS if nx == 16 else [])
    return np.stack([d[c] for c in cols], 1), np.stack([d[c] for c in DU_COLS], 1)


def cost(d, t0, window=3.0, nx=NX):
    """J = sum(|x|_Q^2 + |du|_R^2) * DT over t0 <= t < t0 + window (R4.4). Ignores anchoring.
    Lag states have zero Q weight, so J is the same for 12 and 16 states."""
    x, du = states(d, nx)
    Q = Q_STATE if nx == 12 else state_weight(1.0)
    w = (d["t"] >= t0) & (d["t"] < t0 + window)
    return float(np.sum((np.einsum("ti,ij,tj->t", x, Q, x) + np.einsum("ti,ij,tj->t", du, R, du))[w]) * DT)


def definition2_ratio(x, du, eta2, K_star, W):
    """|u* - u_m|_W / |eta|_Q per step, u* = -K_star x (Definition 2 with the discrete weight, deviation #12).
    inf where eta is zero."""
    e = -x @ K_star.T - du
    num = np.sqrt(np.einsum("ti,ij,tj->t", e, W, e))
    eta = np.sqrt(np.asarray(eta2, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(eta > 0, num / np.where(eta > 0, eta, 1), np.inf)
