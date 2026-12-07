import os
import numpy as np
from hardware import PROFILE
from scipy.linalg import solve_continuous_are
from scipy.linalg import expm
from scipy.linalg import solve_discrete_are

g = 9.81

# Mass, control period and inertia come from the hardware profile (CF_PROFILE, hardware.py)
m = PROFILE["mass"]

DT = PROFILE["dt"]

# Diagonal of the measured inertia tensor (Forster)
# The real tensor also has small off-diagonal terms (Ixy, Ixz, Iyz), deliberately dropped here
Ixx, Iyy, Izz = PROFILE["inertia"]

# First-order motor lag of the true plant, and of the model (DH4). CF_MODEL_LAG=0 designs a lag-blind
# 12-state LQR on purpose, only for the RH2.2 finding check.
TAU = PROFILE["motor_tau"]
TAU_MODEL = TAU if os.environ.get("CF_MODEL_LAG", "1") != "0" else 0.0

TRUE_INERTIA = np.array([Ixx, Iyy, Izz])

A = np.zeros((12, 12))

# state: [x',y',z',vx,vy,vz,phi,theta,psi,p,q,r] -> indices 0..11
A[0,3] = 1; A[1,4] = 1; A[2,5] = 1
A[3,7] = g; A[4,6] = -g
A[6,9] = 1; A[7,10] = 1; A[8,11] = 1


def input_matrix(inertia, mass=m):
    """input: [F, taux, tauy, tauz]"""
    B = np.zeros((12, 4))
    B[5,0] = 1/mass
    B[9,1] = 1/inertia[0]; B[10,2] = 1/inertia[1]; B[11,3] = 1/inertia[2]
    return B


B = input_matrix(TRUE_INERTIA)


def parse_mismatch(spec):
    """CF_MISMATCH="kx,ky,kz": the true inertia is k times what the model believes. Unset means 1,1,1."""
    if spec is None or not spec.strip():
        return np.ones(3)
    try:
        k = np.array([float(v) for v in spec.split(",")])
    except ValueError as e:
        raise ValueError(f"CF_MISMATCH must be 3 positive numbers, got {spec!r}") from e
    if len(k) != 3 or not np.all(k > 0):
        raise ValueError(f"CF_MISMATCH must be 3 positive numbers, got {spec!r}")
    return k


# Bryson tolerances, overridable so run_tests.py can tune without editing this file
POS_TOL = float(os.environ.get("CF_POS_TOL", 0.03))
TILT_TOL = float(os.environ.get("CF_TILT_TOL", 0.2))

# Bryson weights on the 12 physical states. Lag states (if any) get zero weight (DH4).
Q_STATE = np.diag([1/POS_TOL**2]*3 + [1/0.5**2]*3 +
                  [1/TILT_TOL**2, 1/TILT_TOL**2, 1/0.5**2] + [1/1.0**2]*3)
def input_weight(mass):
    return np.diag([1/(0.5*mass*g)**2] + [1/0.0015**2]*3)


R = input_weight(m)

# P = solve_continuous_are(A, B, Q, R)
# K = np.linalg.inv(R) @ B.T @ P


def state_weight(tau):
    if tau <= 0:
        return Q_STATE
    Qa = np.zeros((16, 16))
    Qa[:12, :12] = Q_STATE
    return Qa


def continuous_model(inertia, mass=m, tau=0.0):
    """12 states, or 16 with a first-order lag per input channel: u_a' = (u_c - u_a) / tau, x' = A x + B u_a."""
    B12 = input_matrix(inertia, mass)
    if tau <= 0:
        return A, B12
    Aa = np.zeros((16, 16))
    Aa[:12, :12] = A
    Aa[:12, 12:] = B12
    Aa[12:, 12:] = -np.eye(4) / tau
    Ba = np.zeros((16, 4))
    Ba[12:, :] = np.eye(4) / tau
    return Aa, Ba


def lag_rows(Ad, Bd):
    """The model's lag-state recursion u_a[k+1] = A_l u_a[k] + B_l u_c[k]. The controller runs exactly
    these rows to estimate the unmeasured lag states, so eta on them is zero by construction."""
    return Ad[12:, 12:], Bd[12:, :]


def design(inertia, dt=DT, mass=m, tau=TAU_MODEL, return_q=False):
    """ZOH discretisation and discrete LQR for a model with this inertia and motor lag. Returns Ad, Bd, P, K."""
    Ac, Bc = continuous_model(inertia, mass, tau)
    n = Ac.shape[0]
    Qn = state_weight(tau)
    if return_q:
        return Qn
    M = np.block([[Ac, Bc], [np.zeros((4, n)), np.zeros((4, 4))]])
    Md = expm(M * dt)
    Ad, Bd = Md[:n, :n], Md[:n, n:]
    Rm = input_weight(mass)
    P = solve_discrete_are(Ad, Bd, Qn, Rm)
    K = np.linalg.solve(Rm + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return Ad, Bd, P, K


# Oracle: designed from the true inertia and the true motor lag
Ad_true, Bd_true, P_true, K_true = design(TRUE_INERTIA, tau=TAU)

# What the controller and monitor use: the model, wrong by CF_MISMATCH (build step 4). Unset = the oracle.
MISMATCH = parse_mismatch(os.environ.get("CF_MISMATCH"))
MODEL_INERTIA = TRUE_INERTIA / MISMATCH
Ad, Bd, P, K = design(MODEL_INERTIA)
NX = Ad.shape[0]
Q = state_weight(TAU_MODEL)

# check before trusting K in sim: the model's own closed loop needs rho < 1
rho = np.abs(np.linalg.eigvals(Ad - Bd @ K)).max()
print(f" rho: {rho}")
assert rho < 1, "unstable closed loop"
