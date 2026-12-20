"""Model-based controller for the lab setup (step L, L3): the paper's 6-state hover model with the stock
attitude loop's response appended (DL6), discrete LQR at the outer rate (DL3).

State, world-aligned (yaw is held by the firmware, DL8):
    x = [x, y, z, vx, vy, vz]            tau_att = 0, the paper's 6-state model, u drives phi, theta directly
    x = [x, y, z, vx, vy, vz, phi, theta] tau_att > 0, first-order attitude response phi' = (phi_c - phi)/tau
Input u = [phi_c, theta_c, T - m g] (rad, rad, N), Webots ENU signs: vx' = g theta, vy' = -g phi, vz' = T/m.

Taran derives A and B himself (L3.2); tests/test_lab.py pins the entries he checks against.

Step M addendum 4 (DM24, CF_LAB_MODEL=att2): second-order attitude with the rate as a state,
    x = [x, y, z, vx, vy, vz, phi, theta, p, q], phi' = p, p' = wn^2 (phi_c - phi) - 2 zeta wn p (same for theta, q),
Q the 8-state Bryson weights and 0 on p, q (continuous_model2, design2).
"""
import os

import numpy as np
from scipy.linalg import expm, solve_discrete_are

G = 9.81
POS_TOL = float(os.environ.get("CF_LAB_POS_TOL", 0.2))       # m (step M DM8; step L records pin 0.1)
VEL_TOL = float(os.environ.get("CF_LAB_VEL_TOL", 0.5))       # m/s
ATT_TOL = float(os.environ.get("CF_LAB_ATT_TOL", 0.17))      # rad, state weight on phi, theta
CMD_TOL = float(os.environ.get("CF_LAB_CMD_TOL", 0.17))      # rad, angle command (10 deg, the DL11 clamp)


def continuous_model(mass, tau_att):
    n = 8 if tau_att > 0 else 6
    A = np.zeros((n, n))
    B = np.zeros((n, 3))
    A[0, 3] = A[1, 4] = A[2, 5] = 1.0
    B[5, 2] = 1.0 / mass
    if tau_att > 0:
        A[3, 7], A[4, 6] = G, -G
        A[6, 6] = A[7, 7] = -1.0 / tau_att
        B[6, 0] = B[7, 1] = 1.0 / tau_att
    else:
        B[3, 1], B[4, 0] = G, -G
    return A, B


def continuous_model2(mass, wn, zeta):
    """10-state model (DM24): the 8-state hover chain with each attitude axis second order, rate as a state."""
    A = np.zeros((10, 10))
    B = np.zeros((10, 3))
    A[0, 3] = A[1, 4] = A[2, 5] = 1.0
    A[3, 7], A[4, 6] = G, -G
    B[5, 2] = 1.0 / mass
    for ang, rate, inp in ((6, 8, 0), (7, 9, 1)):
        A[ang, rate] = 1.0
        A[rate, ang] = -wn ** 2
        A[rate, rate] = -2.0 * zeta * wn
        B[rate, inp] = wn ** 2
    return A, B


def zoh(A, B, dt):
    n, m = B.shape
    M = expm(np.block([[A, B], [np.zeros((m, n + m))]]) * dt)
    return M[:n, :n], M[:n, n:]


def weights(n, mass, pos_tol=None):
    pos_tol = POS_TOL if pos_tol is None else pos_tol
    q = [1 / pos_tol**2] * 3 + [1 / VEL_TOL**2] * 3 + ([1 / ATT_TOL**2] * 2 if n == 8 else [])
    R = np.diag([1 / CMD_TOL**2, 1 / CMD_TOL**2, 1 / (0.5 * mass * G)**2])
    return np.diag(q), R


def design(profile, tau_att, dt=None, mass=None, pos_tol=None):
    dt = profile["lab"]["outer_dt"] if dt is None else dt
    mass = profile["mass"] if mass is None else mass
    Ac, Bc = continuous_model(mass, tau_att)
    Ad, Bd = zoh(Ac, Bc, dt)
    Q, R = weights(Ac.shape[0], mass, pos_tol)
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return {"Ac": Ac, "Bc": Bc, "Ad": Ad, "Bd": Bd, "P": P, "K": K, "Q": Q, "R": R, "dt": dt,
            "tau_att": tau_att, "mass": mass}


def design2(profile, wn, zeta, dt=None, mass=None, pos_tol=None):
    """Discrete LQR on the 10-state model (DM24); Q = the 8-state weights, 0 on the rates."""
    dt = profile["lab"]["outer_dt"] if dt is None else dt
    mass = profile["mass"] if mass is None else mass
    Ac, Bc = continuous_model2(mass, wn, zeta)
    Ad, Bd = zoh(Ac, Bc, dt)
    Q8, R = weights(8, mass, pos_tol)
    Q = np.zeros((10, 10))
    Q[:8, :8] = Q8
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return {"Ac": Ac, "Bc": Bc, "Ad": Ad, "Bd": Bd, "P": P, "K": K, "Q": Q, "R": R, "dt": dt,
            "tau_att": None, "wn": wn, "zeta": zeta, "mass": mass}


def delayed_rho(m, profile, mult):
    """Spectral radius of the closed loop u_k = -K x_k on the model with a loop delay of
    mult * (radio delay + Vicon latency), exact for fractional delays (ZOH split at the delay)."""
    lab = profile["lab"]
    T, A, B, K = m["dt"], m["Ac"], m["Bc"], m["K"]
    D = mult * (lab["radio_delay"] + lab["vicon_latency"])
    nd, f = int(D // T), D - (D // T) * T
    Ad, _ = zoh(A, B, T)
    _, G0 = zoh(A, B, T - f)                       # input applied for the last T - f of the step
    E, G1 = zoh(A, B, f)
    G1 = zoh(A, B, T - f)[0] @ G1                  # input applied for the first f, then propagated
    n, mi = B.shape
    # augmented state [x_k, u_{k-1}, ..., u_{k-nd-1}]
    L = nd + 1
    N = n + L * mi
    Acl = np.zeros((N, N))
    Acl[:n, :n] = Ad
    # x_{k+1} = Ad x_k + G0 u_{k-nd} + G1 u_{k-nd-1}
    def ublock(j):                                 # u_{k-j}; j = 0 is the current command -K x_k
        return slice(n + (j - 1) * mi, n + j * mi)
    for j, Gj in ((nd, G0), (nd + 1, G1)):
        if j == 0:
            Acl[:n, :n] += -Gj @ K
        else:
            Acl[:n, ublock(j)] += Gj
    # shift register: u_{k} = -K x_k goes to slot 1, slot j -> j+1
    Acl[ublock(1), :n] = -K
    for j in range(1, L):
        Acl[ublock(j + 1), ublock(j)] = np.eye(mi)
    return float(np.abs(np.linalg.eigvals(Acl)).max())


def trim_offset(profile, tau_att, e, pos_tol=None):
    """Steady altitude offset when the model mass is (1 + e) times the true mass (L5.5, DL13): the hover
    command is off by e m g and the z gain of the LQR designed with the model mass closes it."""
    m_true = profile["mass"]
    K = design(profile, tau_att, mass=m_true * (1 + e), pos_tol=pos_tol)["K"]
    return e * m_true * G / K[2, 2]
