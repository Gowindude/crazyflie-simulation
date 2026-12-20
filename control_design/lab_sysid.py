"""Second-order attitude identification (step M addendum 4, DM25, claude/REQUIREMENTS.md M9.4, M9.8).

From a probing flight on measured signals only: per axis, the angle is the integrated gyro log anchored to Vicon
by an offset + drift fit (Vicon's white attitude noise as a regressor would shrink the angle coefficient: errors
in variables), then a discrete least-squares fit of [angle, rate]_{k+1} on [angle, rate, u_{k-d}], with d the
gyro downlink delay in samples (each measured sample is the state d samples old), converted to continuous time
with the matrix logarithm. wn and zeta come from the rate row: rate' = -wn^2 angle - 2 zeta wn rate + ...
Uses nothing about the mismatch (C1): the model's parameters come from the healthy drone (s = 1).
"""
import numpy as np
from scipy.linalg import logm


def gyro_angle(vicon_angle, rate, dt):
    """Integrated rate (trapezoid rule: angle_{k+1} = angle_k + (rate_k + rate_{k+1}) dt / 2) anchored to the Vicon angle by a
    least-squares offset + linear drift."""
    ai = np.r_[0.0, np.cumsum(0.5 * (rate[:-1] + rate[1:])) * dt]
    t = np.arange(len(ai)) * dt
    c, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(t), t]), vicon_angle - ai, rcond=None)
    return ai + c[0] + c[1] * t


def identify_axis(angle, rate, u, dt, d=0):
    """(wn, zeta, Ac (2x2), Bc (2,), residual) of one axis from aligned sample arrays. angle, rate: the state
    samples; u: the command sent at each sample; d: the state samples lag the command by d samples."""
    S = np.column_stack([angle, rate])
    k0 = d
    X = np.column_stack([S[k0:-1], u[k0 - d:len(u) - 1 - d]])
    Y = S[k0 + 1:]
    c, *_ = np.linalg.lstsq(X, Y, rcond=None)
    Ad, Bd = c[:2].T, c[2:].T[:, 0]
    Ac = np.real(logm(Ad)) / dt
    # ZOH input matrix inverse: Bd = (int_0^dt e^{A s} ds) Bc
    M = np.real(Ac @ np.linalg.inv(Ad - np.eye(2)))
    Bc = M @ Bd
    wn = float(np.sqrt(-Ac[1, 0]))
    zeta = float(-Ac[1, 1] / (2 * wn))
    resid = float(np.sqrt(np.mean((Y - X @ c) ** 2, axis=0) / np.var(Y, axis=0)).max())
    return wn, zeta, Ac, Bc, resid


def identify(vicon_att, gyro, u_sent, dt, d, measured=True):
    """Roll and pitch (axes 0, 1). vicon_att (N, 2), gyro (N, 2), u_sent (N, 2) [phi_c, theta_c] over the probing
    window. measured=False takes vicon_att as the true angle (diagnosis). Returns dict with the mean wn, zeta and
    per-axis results."""
    axes = []
    for ax in (0, 1):
        ang = gyro_angle(vicon_att[:, ax], gyro[:, ax], dt) if measured else vicon_att[:, ax]
        wn, zeta, Ac, Bc, resid = identify_axis(ang, gyro[:, ax], u_sent[:, ax], dt, d if measured else 0)
        axes.append({"wn": wn, "zeta": zeta, "a00": float(Ac[0, 0]), "a01": float(Ac[0, 1]),
                     "b1": float(Bc[1]), "resid": resid})
    return {"wn": float(np.mean([a["wn"] for a in axes])), "zeta": float(np.mean([a["zeta"] for a in axes])),
            "axes": axes}
