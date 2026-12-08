"""Build step 5: Algorithm 1 of the paper, off-policy integral RL policy iteration (claude/REQUIREMENTS.md S5).

Ported from adaptive-switching-control (inaccurate-simple-harmonic.py, rocket-pitch.py). Data come from
the true plant flown under the behavior policy u = -K x + u_b (u_b the probe). Iteration i fits critic
weights w_v (V = w_v . phi_v(x), all quadratic monomials) and the next actor u~_{i+1} = -K_{i+1} x from
windows of W samples:

    w_v . [phi_v(x_{k+W}) - phi_v(x_k)] + vec(K-row weights) . 2 sum_j (u_b,j - mu_i(x_j)) R x_j dt
        = - sum_j (x_j' Q x_j + mu_i(x_j)' R mu_i(x_j)) dt,     mu_i(x) = -K_i x, K_0 = 0,

least squares, repeat until the weights stop changing. The fixed point is the augmentation that solves the
Riccati equation of the true closed loop (A - B K) with cost x'Qx + u~'Ru~. The paper's Algorithm 1 is
continuous time; on 2 ms samples the integrals are trapezoidal sums with the input held across each sample
(the plant is exact ZOH, unlike the forward-Euler plant in adaptive-switching-control, where left sums are
exact), so agreement with the continuous fixed point is O(dt^2) in the states (deviation #19).

Per chain (DS2, deviation #17): the model is decoupled into four chains, each with one input. Each chain is
learned separately, which assumes the plant's mismatch also stays inside each chain. learn_full is the
paper's whole-state form, kept for the S5.12 ablation.

Scaling (DS7, Equivalent): states and inputs are divided by their Bryson tolerances before the least
squares and the gains mapped back, so the regression sees O(1) numbers instead of 1e-5 to 1.
"""
import numpy as np

from design_lqr import DT, POS_TOL, Q, R, TILT_TOL, g, m

# chain: (state indices into the 16-state x, input index). Lag states 12..15 belong to inputs F, tx, ty, tz.
CHAINS = {
    "pitch": ([0, 3, 7, 10, 14], 2),   # x', vx, theta, q, lag tau_y  -> tau_y
    "roll": ([1, 4, 6, 9, 13], 1),     # y', vy, phi, p, lag tau_x    -> tau_x
    "z": ([2, 5, 12], 0),              # z', vz, lag F                -> F
    "yaw": ([8, 11, 15], 3),           # psi, r, lag tau_z            -> tau_z
}
INPUT_TOL = np.array([0.5 * m * g, 0.0015, 0.0015, 0.0015])
STATE_TOL = np.array([POS_TOL] * 3 + [0.5] * 3 + [TILT_TOL, TILT_TOL, 0.5] + [1.0] * 3 + list(INPUT_TOL))

# Probe (DS3): the frequencies of adaptive-switching-control, amplitude per sine in units of each input's
# tolerance, phase-shifted per channel. Defaults are set from S5.3 (tilt and altitude kept small).
FREQS = [1.0, 2.3, 3.7, 5.1, 7.9, 11.3]
CHANNEL_SPREAD = 0.137   # channel c uses FREQS * (1 + 0.137 c)
PROBE_AMP = 0.15
T_PE = 4.0            # s of probing per learning episode (S5.3)
WINDOW = 10           # samples per Bellman window
T_PE_FULL = 30.0      # whole-state learner: the critic is rank deficient below about 30 s of probing (S5.12)
WINDOW_FULL = 10
MAX_ITER = 100
EPS = 1e-9
MAX_COND = 1e6        # per chain: scaled regression condition above which the data are not exciting enough
#                       (good data about 1e4, a single-frequency probe 1e7)
MAX_COND_FULL = 1e9   # whole-state learner (200 weights): good data about 2e6, rank deficient 1e18


class NotExcited(ValueError):
    """The regression is rank deficient: the data do not excite every basis function (S5.2)."""


class Probe:
    """u_b(t): sum of sines on each of the 4 inputs, in physical units."""

    def __init__(self, seed=0, amp=PROBE_AMP, freqs=None, channels=(0, 1, 2, 3)):
        rng = np.random.default_rng(seed)
        base = np.array(FREQS if freqs is None else freqs, float)
        # each channel gets its own frequencies (channel 0 keeps the repo's set): with one shared set the
        # quadratic signals span only ~73 frequency combinations, too few for the whole-state critic (S5.12)
        self.freqs = base[None, :] * (1 + CHANNEL_SPREAD * np.arange(4))[:, None]
        self.phase = rng.uniform(0, 2 * np.pi, (4, len(base)))
        self.scale = np.zeros(4)
        self.scale[list(channels)] = amp * INPUT_TOL[list(channels)]

    def __call__(self, t):
        return self.scale * np.sin(self.freqs * t + self.phase).sum(1)


def _quad(X):
    """All monomials x_i x_j, i <= j, for each row of X."""
    n = X.shape[1]
    iu = np.triu_indices(n)
    return (X[:, :, None] * X[:, None, :])[:, iu[0], iu[1]]


def _P_from_wv(w_v, n):
    P = np.zeros((n, n))
    iu = np.triu_indices(n)
    P[iu] = w_v
    return (P + P.T) / 2   # diagonal w_ii, off-diagonal w_ij / 2 on both sides


def policy_iteration(X, U, Qs, Rs, W, dt=DT, max_cond=MAX_COND):
    """Algorithm 1 on scaled data X (N, n), behavior augmentation U (N, mu). Returns K (mu, n), P (n, n), info."""
    N, n = X.shape
    mu = U.shape[1]
    starts = np.arange(0, N - W, W)
    if len(starts) < 1:
        raise NotExcited("no complete window")
    # per-window sums that do not depend on the iteration
    psi_v = _quad(X[starts + W]) - _quad(X[starts])
    # trapezoidal state integrals over each sample interval; the input is held (ZOH) across it
    Xm = (X[:-1] + X[1:]) / 2
    XX = (np.einsum("ti,tj->tij", X[:-1], X[:-1]) + np.einsum("ti,tj->tij", X[1:], X[1:])) / 2
    Sxx = np.stack([XX[s:s + W].sum(0) for s in starts]) * dt                  # (nw, n, n)
    Sux = np.stack([U[s:s + W].T @ Xm[s:s + W] for s in starts]) * dt          # (nw, mu, n)
    xQx = np.einsum("wij,ij->w", Sxx, Qs)
    K = np.zeros((mu, n))
    prev = None
    for it in range(MAX_ITER):
        psi_u = 2 * np.einsum("ab,wbn->wan", Rs, Sux + K[None] @ Sxx).reshape(len(starts), mu * n)
        Psi = np.hstack([psi_v, psi_u])
        Phi = xQx + np.einsum("wij,ij->w", Sxx, K.T @ Rs @ K)
        if it == 0:
            s = np.linalg.svd(Psi, compute_uv=False)
            cond = s[0] / s[-1] if s[-1] > 0 else np.inf
            if Psi.shape[0] < Psi.shape[1] or not np.isfinite(cond) or cond > max_cond:
                raise NotExcited(f"{Psi.shape[0]} windows for {Psi.shape[1]} weights, condition {cond:.3g}")
        w = np.linalg.lstsq(Psi, -Phi, rcond=None)[0]
        nv = psi_v.shape[1]
        K = -w[nv:].reshape(mu, n)
        if prev is not None and np.linalg.norm(w - prev) < EPS * (1 + np.linalg.norm(w)):
            break
        prev = w
    P = _P_from_wv(w[:nv], n)
    resid = float(np.linalg.norm(Psi @ w + Phi))
    return K, P, {"iterations": it + 1, "condition": cond, "residual": resid, "windows": len(starts)}


def _learn(X, U, idx, inputs, W, dt, max_cond=MAX_COND):
    s, su = STATE_TOL[idx], INPUT_TOL[inputs]
    Qs = Q[np.ix_(idx, idx)] * np.outer(s, s)
    Rs = R[np.ix_(inputs, inputs)] * np.outer(su, su)
    Kb, Pb, info = policy_iteration(X[:, idx] / s, U[:, inputs] / su, Qs, Rs, W, dt, max_cond)
    return {"K": su[:, None] * Kb / s[None, :], "P": Pb / np.outer(s, s), "info": info}


def learn_chains(X, U, W=WINDOW, dt=DT, chains=CHAINS):
    """Per-chain Algorithm 1 on 16-state data. Returns {chain: {"K": (n_c,), "P": (n_c, n_c), "info"}}."""
    out = {}
    for name, (idx, inp) in chains.items():
        r = _learn(X, U, list(idx), [inp], W, dt)
        r["K"] = r["K"][0]
        out[name] = r
    return out


def learn_full(X, U, W=WINDOW_FULL, dt=DT):
    """The paper's whole-state form (S5.12 ablation): K (4, 16), P (16, 16)."""
    return _learn(X, U, list(range(16)), [0, 1, 2, 3], W, dt, MAX_COND_FULL)


def assemble(chains_result, chains=CHAINS):
    """Per-chain gains into the 4 x 16 augmentation gain K~ (u~ = -K~ x)."""
    Kt = np.zeros((4, 16))
    for name, (idx, inp) in chains.items():
        Kt[inp, idx] = chains_result[name]["K"]
    return Kt


class SafetyFallback:
    """DS5, deviation #18: revert to -K x if tilt or ||x||_Q leave the envelope. Latches once tripped."""

    def __init__(self, tilt_max=np.radians(30), x_max=10.0):
        self.tilt_max, self.x_max = tilt_max, x_max
        self.tripped = False

    def check(self, att, x_norm):
        if max(abs(att[0]), abs(att[1])) > self.tilt_max or x_norm > self.x_max:
            self.tripped = True
        return self.tripped
