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

    def __init__(self, seed=0, amp=PROBE_AMP, freqs=None, channels=None, input_tol=INPUT_TOL):
        """input_tol: per-input tolerance, one probe channel per entry (default the 4 realistic-profile inputs;
        the lab profile passes its 3, step M DM10). channels: the inputs probed, default all."""
        rng = np.random.default_rng(seed)
        input_tol = np.asarray(input_tol, float)
        nc = len(input_tol)
        channels = range(nc) if channels is None else channels
        base = np.array(FREQS if freqs is None else freqs, float)
        # each channel gets its own frequencies (channel 0 keeps the repo's set): with one shared set the
        # quadratic signals span only ~73 frequency combinations, too few for the whole-state critic (S5.12)
        self.freqs = base[None, :] * (1 + CHANNEL_SPREAD * np.arange(nc))[:, None]
        self.phase = rng.uniform(0, 2 * np.pi, (nc, len(base)))
        self.scale = np.zeros(nc)
        self.scale[list(channels)] = amp * input_tol[list(channels)]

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


# ---------- step M addendum 2 (DM14, deviation #26): noise-corrected least squares ----------
#
# Every quantity in a window's regression row (psi_v, psi_u, Phi) is a quadratic form of the window's stacked
# measured samples Z = [z_s, ..., z_{s+W}], z_k = [x_k; U_k]. With Z = Z_true + V, V Gaussian with covariance
# Gamma and independent of Z_true (DM19), for two quadratic forms q_i = Z'M_iZ, q_j = Z'M_jZ:
#     (q_i - c_i)(q_j - c_j) - 4 Z'M_i Gamma M_j Z + 2 tr(M_i Gamma M_j Gamma),   c = tr(M Gamma)
# has expectation q_i(Z_true) q_j(Z_true) exactly (Isserlis). Summed over windows it replaces the normal
# equations Psi'Psi w = -Psi'Phi. The rows are linear in a K-independent basis of quadratic forms b (the
# endpoint monomials, the Sxx and Sux entries), r = L(K) b, so the corrected Gram of b is formed once and
# L(K) G L(K)' gives the corrected normal equations at every policy-iteration step.

def window_forms(n, mu, W, dt):
    """Symmetric matrices M (nb, d, d), d = (W + 1)(n + mu), of the basis forms b = Z'MZ:
    [psi_v monomials (triu order, end minus start), Sxx (triu order), Sux (mu x n, row-major)]."""
    nz = n + mu
    d = (W + 1) * nz
    iu = np.triu_indices(n)

    def pair(j1, i1, j2, i2):
        E = np.zeros((d, d))
        a, b = j1 * nz + i1, j2 * nz + i2
        E[a, b] += 0.5
        E[b, a] += 0.5
        return E

    forms = []
    for a, b in zip(*iu):
        forms.append(pair(W, a, W, b) - pair(0, a, 0, b))
    for a, b in zip(*iu):
        forms.append(dt / 2 * sum(pair(j, a, j, b) + pair(j + 1, a, j + 1, b) for j in range(W)))
    for c in range(mu):
        for a in range(n):
            forms.append(dt / 2 * sum(pair(j, n + c, j, a) + pair(j, n + c, j + 1, a) for j in range(W)))
    return np.array(forms)


def regressor_map(K, Qs, Rs):
    """L (nr, nb): the regression row [psi_v, psi_u, Phi] = L b for the current actor K (mu, n)."""
    mu, n = K.shape
    iu = np.triu_indices(n)
    nq = len(iu[0])
    nb = 2 * nq + mu * n

    def row(b):
        psi_v = b[:nq]
        Sxx = np.zeros((n, n))
        Sxx[iu] = b[nq:2 * nq]
        Sxx = Sxx + np.triu(Sxx, 1).T
        Sux = b[2 * nq:].reshape(mu, n)
        psi_u = (2 * Rs @ (Sux + K @ Sxx)).reshape(-1)
        Phi = np.sum(Sxx * (Qs + K.T @ Rs @ K))
        return np.concatenate([psi_v, psi_u, [Phi]])

    return np.column_stack([row(e) for e in np.eye(nb)])


def window_noise_cov(C, Ku, W):
    """Gamma of the stacked window noise. C (>= W + 1, n, n): C[l] = E[n_{k+l} n_k'] of the state noise; the
    recorded input carries Ku n_k (the model feedback acting on the noise)."""
    n = C.shape[1]
    T = np.vstack([np.eye(n), Ku])
    nz = T.shape[0]
    G = np.zeros(((W + 1) * nz, (W + 1) * nz))
    for j1 in range(W + 1):
        for j2 in range(W + 1):
            l = j1 - j2
            Cl = C[l] if l >= 0 else C[-l].T
            G[j1 * nz:(j1 + 1) * nz, j2 * nz:(j2 + 1) * nz] = T @ Cl @ T.T
    return G


def basis_gram(X, U, W, dt, C=None, Ku=None):
    """(G_b, raw basis rows B (nw, nb)). G_b is the corrected Gram of the basis forms summed over windows;
    with C None it is B'B (ordinary least squares)."""
    N, n = X.shape
    mu = U.shape[1]
    starts = np.arange(0, N - W, W)
    Mf = window_forms(n, mu, W, dt)
    Zall = np.hstack([X, U])
    Z = np.stack([Zall[s:s + W + 1].reshape(-1) for s in starts])           # (nw, d)
    B = np.einsum("wd,kde,we->wk", Z, Mf, Z)
    if C is None:
        return B.T @ B, B
    Gam = window_noise_cov(C, Ku, W)
    c = np.einsum("kde,ed->k", Mf, Gam)
    Bt = B - c
    SZ = Z.T @ Z
    MG = Mf @ Gam                                                            # (nb, d, d)
    cross = np.einsum("ide,jed->ij", MG, Mf @ SZ)                         # tr(M_i Gam M_j SZ)
    quart = np.einsum("ide,jed->ij", MG, MG)
    Gb = Bt.T @ Bt - 4 * cross + 2 * len(starts) * quart
    return (Gb + Gb.T) / 2, B


def policy_iteration_corrected(X, U, Qs, Rs, W, dt=DT, max_cond=MAX_COND, C=None, Ku=None):
    """Algorithm 1 with the noise-corrected normal equations (DM14). Same interface and outputs as
    policy_iteration; C, Ku as in window_noise_cov (C None: ordinary least squares via normal equations)."""
    N, n = X.shape
    mu = U.shape[1]
    if len(np.arange(0, N - W, W)) < 1:
        raise NotExcited("no complete window")
    Gb, B = basis_gram(X, U, W, dt, C, Ku)
    nv = n * (n + 1) // 2
    K = np.zeros((mu, n))
    L0 = regressor_map(K, Qs, Rs)
    Psi0 = (B @ L0.T)[:, :-1]                                                # the raw rows, for the excitation check
    s = np.linalg.svd(Psi0, compute_uv=False)
    cond = s[0] / s[-1] if s[-1] > 0 else np.inf
    if Psi0.shape[0] < Psi0.shape[1] or not np.isfinite(cond) or cond > max_cond:
        raise NotExcited(f"{Psi0.shape[0]} windows for {Psi0.shape[1]} weights, condition {cond:.3g}")
    prev = None
    for it in range(MAX_ITER):
        L = regressor_map(K, Qs, Rs)
        Gr = L @ Gb @ L.T
        w = np.linalg.solve(Gr[:-1, :-1], -Gr[:-1, -1])
        K = -w[nv:].reshape(mu, n)
        if prev is not None and np.linalg.norm(w - prev) < EPS * (1 + np.linalg.norm(w)):
            break
        prev = w
    P = _P_from_wv(w[:nv], n)
    eig_min = float(np.linalg.eigvalsh(Gr[:-1, :-1])[0])
    return K, P, {"iterations": it + 1, "condition": cond, "windows": len(B), "gram_eig_min": eig_min,
                  "corrected": C is not None}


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
