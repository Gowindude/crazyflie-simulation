"""Algorithm 1 on the lab profile (step M, claude/REQUIREMENTS.md M5.2 and the 2026-12-19 addendum).

The learner is the same per-chain off-policy policy iteration as build step 5 (algorithm1.policy_iteration),
on the lab model's three decoupled chains (DM7):
    x: [x, vx, theta] -> theta_c      y: [y, vy, phi] -> phi_c      z: [z, vz] -> T - m g
States and inputs are scaled by the lab LQR's Bryson tolerances before the least squares (DS7, Equivalent).

Settings (DM9, DM10, measured offline on a replica of the Webots loop, claude/m5_offline/): probe amplitude
0.08 of each input tolerance, 16 s of probing, 0.1 s Bellman windows, guard x_min 0.5 (the same 10 cm as 1.0
at the old 0.1 m tuning), safety fallback at 15 deg tilt or ||x||_Q > 5 (deviation #18).
"""
from math import radians

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

import algorithm1 as a1
import lab_lqr
from learning import Learner

CHAINS = {"x": ([0, 3, 7], 1), "y": ([1, 4, 6], 0), "z": ([2, 5], 2)}
# step M addendum 4 (DM29): the 10-state model's chains, with the attitude rate (scaled by RATE_TOL in the regression)
CHAINS2 = {"x": ([0, 3, 7, 9], 1), "y": ([1, 4, 6, 8], 0), "z": ([2, 5], 2)}
RATE_TOL = 1.7
AMP = 0.08
T_PE = 16.0
WINDOW = 10
X_MIN = 0.5
TILT_MAX = np.radians(15.0)
XQ_MAX = 5.0
MAX_COND = 1e6
G = 9.81
# step M addendum 2 (DM15): the sensor-side noise model. Vicon frames at 100 Hz with white Gaussian noise of the lab
# spec (hardware profile, deviation #21); the KF's own parameters are lab_link.VelocityKF's defaults.
CHAIN_ACCEL_SIGN = {"x": 1.0, "y": -1.0, "z": 0.0}   # KF acceleration error per unit attitude noise, times g


def tolerances(mass, pos_tol=None, n=8):
    """(state tolerances (n,), input tolerances (3,)): the lab LQR's Bryson scales; n = 10 appends RATE_TOL for
    p, q (regression scaling only, their Q weight is 0)."""
    pos_tol = lab_lqr.POS_TOL if pos_tol is None else pos_tol
    s_tol = np.array([pos_tol] * 3 + [lab_lqr.VEL_TOL] * 3 + [lab_lqr.ATT_TOL] * 2 + [RATE_TOL] * (n - 8))
    u_tol = np.array([lab_lqr.CMD_TOL, lab_lqr.CMD_TOL, 0.5 * mass * lab_lqr.G])
    return s_tol, u_tol


def kf_steady_state(period, sigma_a=0.1, sigma_p=0.0003):
    """Steady-state gain L (2,) of the per-axis [p, v] VelocityKF at a constant frame period, by iterating its
    own predict/correct covariance recursion to the fixed point. Returns (L, F, Gv)."""
    F = np.array([[1.0, period], [0.0, 1.0]])
    Gv = np.array([period ** 2 / 2, period])
    Qn = np.outer(Gv, Gv) * sigma_a ** 2
    P = np.diag([1e-4, 1e-2])
    for _ in range(100000):
        Pm = F @ P @ F.T + Qn
        L = Pm[:, 0] / (Pm[0, 0] + sigma_p ** 2)
        Pn = Pm - np.outer(L, Pm[0, :])
        if np.abs(Pn - P).max() <= 1e-15 * np.abs(P).max():
            P = Pn
            break
        P = Pn
    Pm = F @ P @ F.T + Qn
    return Pm[:, 0] / (Pm[0, 0] + sigma_p ** 2), F, Gv


def noise_process(chain, period, pos_std, att_std, sigma_a=0.1, sigma_p=0.0003):
    """The chain's measurement noise as a linear process driven by white Vicon noise w_k = [e_pos, e_att]
    (covariance D): KF error eps_k = A eps_{k-1} + E w_k, chain noise n_k = Ce eps_k + Dw w_k, n = [pos, vel(, att)].
    The attitude noise enters the KF's predict step as an acceleration error sign * g * e_att (linearized at hover)."""
    L, F, Gv = kf_steady_state(period, sigma_a, sigma_p)
    ILH = np.eye(2) - np.outer(L, [1.0, 0.0])
    A = ILH @ F
    E = np.column_stack([L, ILH @ Gv * CHAIN_ACCEL_SIGN[chain] * G])
    D = np.diag([pos_std ** 2, att_std ** 2])
    if chain == "z":
        Ce, Dw = np.array([[0.0, 0.0], [0.0, 1.0]]), np.array([[1.0, 0.0], [0.0, 0.0]])
    else:
        Ce = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        Dw = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
    return A, E, D, Ce, Dw


def noise_lags(chain, period, pos_std, att_std, nlags, sigma_a=0.1, sigma_p=0.0003):
    """C (nlags, n, n), C[l] = E[n_{k+l} n_k'] of the chain noise in physical units (closed form, DM15)."""
    A, E, D, Ce, Dw = noise_process(chain, period, pos_std, att_std, sigma_a, sigma_p)
    Se = solve_discrete_lyapunov(A, E @ D @ E.T)
    out = []
    Al = np.eye(2)
    for l in range(nlags):
        Cl = Ce @ Al @ Se @ Ce.T + Ce @ Al @ E @ D @ Dw.T
        if l == 0:
            Cl = Cl + Dw @ D @ E.T @ Ce.T + Dw @ D @ Dw.T
        out.append(Cl)
        Al = A @ Al
    return np.array(out)


def noise_model(profile, K, s_tol, u_tol, W=WINDOW):
    """Per chain (C scaled (W + 1, n, n), Ku scaled (1, n)) for the corrected learner: Vicon spec noise from the
    lab profile, the KF's response to it, and the model gain's feedback of it into the recorded input."""
    lab = profile["lab"]
    period = 1.0 / lab["vicon_rate"]
    out = {}
    for name, (idx, inp) in CHAINS.items():
        C = noise_lags(name, period, lab["vicon_pos_std"], radians(lab["vicon_att_std"]), W + 1)
        s = s_tol[idx]
        out[name] = (C / np.outer(s, s)[None], (K[inp, idx] * s / u_tol[inp])[None, :])
    return out


def learn_chains(X, U, Q, R, dt, s_tol, u_tol, W=WINDOW, max_cond=MAX_COND, noise=None):
    """Per-chain Algorithm 1 on lab data X (N, n), n = 8 (CHAINS) or 10 (CHAINS2, DM29), and behavior
    augmentation U (N, 3). noise: None (ordinary least squares) or noise_model(...) (DM14, corrected, 8 states only).
    Returns (K_tilde (3, n), info per chain); u~ = -K_tilde x."""
    n = X.shape[1]
    chains = CHAINS if n == 8 else CHAINS2
    if noise is not None and n != 8:
        raise ValueError("the noise-corrected learner exists for the 8-state model only")
    Kt = np.zeros((3, n))
    info = {}
    for name, (idx, inp) in chains.items():
        Qs = Q[np.ix_(idx, idx)] * np.outer(s_tol[idx], s_tol[idx])
        Rs = R[np.ix_([inp], [inp])] * u_tol[inp] ** 2
        Xs, Us = X[:, idx] / s_tol[idx], U[:, [inp]] / u_tol[inp]
        if noise is None:
            Kb, _, info[name] = a1.policy_iteration(Xs, Us, Qs, Rs, W, dt, max_cond)
        else:
            C, Ku = noise[name]
            Kb, _, info[name] = a1.policy_iteration_corrected(Xs, Us, Qs, Rs, W, dt, max_cond, C, Ku)
        Kt[inp, idx] = (u_tol[inp] * Kb / s_tol[idx])[0]
    return Kt, info


def make_learner(mode, xi, ctrl, seed=0, pos_tol=None, profile=None, t_pe=T_PE):
    """The step 5 Learner configured for the lab profile. ctrl: lab_lqr.design output (K, Q, R, dt, mass).
    profile given: the noise-corrected learner (DM14); None: ordinary least squares. t_pe: probing length (s),
    16 s by default, 64 s for the addendum 3 runs (DM21)."""
    s_tol, u_tol = tolerances(ctrl["mass"], pos_tol, n=ctrl["K"].shape[1])
    Q, R, dt = ctrl["Q"], ctrl["R"], ctrl["dt"]
    noise = None if profile is None else noise_model(profile, ctrl["K"], s_tol, u_tol)
    return Learner(mode, xi, ctrl["K"], t_pe=t_pe, x_min=X_MIN, window=WINDOW, dt=dt,
                   probe=a1.Probe(seed=seed, amp=AMP, input_tol=u_tol),
                   safety=a1.SafetyFallback(tilt_max=TILT_MAX, x_max=XQ_MAX),
                   learn=lambda X, U: learn_chains(X, U, Q, R, dt, s_tol, u_tol, noise=noise))
