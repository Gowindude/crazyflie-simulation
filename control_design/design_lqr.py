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

Q = np.diag([1/POS_TOL**2]*3 + [1/0.5**2]*3 +
            [1/TILT_TOL**2, 1/TILT_TOL**2, 1/0.5**2] + [1/1.0**2]*3)
def input_weight(mass):
    return np.diag([1/(0.5*mass*g)**2] + [1/0.0015**2]*3)


R = input_weight(m)

# P = solve_continuous_are(A, B, Q, R)
# K = np.linalg.inv(R) @ B.T @ P


def design(inertia, dt=DT, mass=m):
    """ZOH discretisation and discrete LQR for a model with this inertia. Returns Ad, Bd, P, K."""
    M = np.block([[A, input_matrix(inertia, mass)], [np.zeros((4,12)), np.zeros((4,4))]])
    Md = expm(M * dt)
    Ad, Bd = Md[:12, :12], Md[:12, 12:]
    Rm = input_weight(mass)
    P = solve_discrete_are(Ad, Bd, Q, Rm)
    K = np.linalg.solve(Rm + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return Ad, Bd, P, K


# Oracle: designed from the true inertia
Ad_true, Bd_true, P_true, K_true = design(TRUE_INERTIA)

# What the controller and monitor use: the model, wrong by CF_MISMATCH (build step 4). Unset = the oracle.
MISMATCH = parse_mismatch(os.environ.get("CF_MISMATCH"))
MODEL_INERTIA = TRUE_INERTIA / MISMATCH
Ad, Bd, P, K = design(MODEL_INERTIA)

# check before trusting K in sim: the model's own closed loop needs rho < 1
rho = np.abs(np.linalg.eigvals(Ad - Bd @ K)).max()
print(f" rho: {rho}")
assert rho < 1, "unstable closed loop"
