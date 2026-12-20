"""Offline requirements for step M addendum 2 (claude/REQUIREMENTS.md M7.1 to M7.5): the KF thrust path, the
noise covariances, and the noise-corrected least squares inside Algorithm 1.

Each check compares against something derived independently (closed form, an impulse-response series, a direct
recompute of the regression, a Monte Carlo of the real filter), so a failure means a math error. Monte Carlo
checks use a joint 99% interval (Bonferroni over the entries compared) and fixed seeds.
"""
import numpy as np
import pytest
from scipy.stats import norm

import algorithm1 as a1
import hardware
import lab_learning as ll
import lab_lqr
from lab_link import ThrustPath, VelocityKF

P = hardware.PROFILES["cf21_vicon"]
LAB = P["lab"]
M, G = P["mass"], 9.81
PERIOD = 1.0 / LAB["vicon_rate"]
POS_STD, ATT_STD = LAB["vicon_pos_std"], np.radians(LAB["vicon_att_std"])
CTRL = lab_lqr.design(P, 0.108)
S_TOL, U_TOL = ll.tolerances(M)
CHAIN_MASK = np.zeros((3, 8), bool)
for _idx, _inp in ll.CHAINS.values():
    CHAIN_MASK[_inp, _idx] = True
RNG = np.random.default_rng(20261219)


def z_joint(m, level=0.99):
    """Two-sided normal quantile for a joint `level` interval over m entries (Bonferroni)."""
    return norm.ppf(1 - (1 - level) / (2 * m))


# ---------- M7.1: KF thrust path ----------

def path_reference(u, d, a):
    """y_k = a y_{k-1} + (1 - a) u_{k-d}, u_j = u_0 for j < 0, y_{-1} = u_0, written out independently."""
    y, out = u[0], []
    for k in range(len(u)):
        ud = u[k - d] if k - d >= 0 else u[0]
        y = a * y + (1 - a) * ud
        out.append(y)
    return np.array(out)


@pytest.mark.parametrize("delay,tau", [(0.010, 0.070), (0.0, 0.070), (0.030, 0.02),
                                       (0.010 * int(RNG.integers(0, 5)), float(RNG.uniform(0.01, 0.2)))])
def test_M7_1_thrust_path_closed_form(delay, tau):
    rng = np.random.default_rng(int(delay * 1e4) + 7)
    u = M * G + 0.05 * rng.standard_normal(500)
    tp = ThrustPath(delay, tau, PERIOD)
    y = np.array([tp.step(v) for v in u])
    ref = path_reference(u, int(round(delay / PERIOD)), np.exp(-PERIOD / tau))
    assert np.abs(y - ref).max() <= 1e-12 * np.abs(ref).max()


@pytest.mark.parametrize("delay", [0.0, 0.010, 0.040])
def test_M7_1_thrust_path_step_response(delay):
    """Unit step at k = 1 from 0: y_k = 0 for k <= d, 1 - a^(k - d) after (analytic)."""
    tau = 0.070
    d, a = int(round(delay / PERIOD)), np.exp(-PERIOD / tau)
    tp = ThrustPath(delay, tau, PERIOD)
    u = np.r_[0.0, np.ones(60)]
    y = np.array([tp.step(v) for v in u])
    k = np.arange(len(u))
    ref = np.where(k <= d, 0.0, 1 - a ** (k - d))
    assert np.abs(y - ref).max() <= 1e-12


def test_M7_1_zero_delay_zero_lag_is_identity():
    u = np.random.default_rng(3).standard_normal(100)
    tp = ThrustPath(0.0, 0.0, PERIOD)
    assert np.array_equal(np.array([tp.step(v) for v in u]), u)


def kf_run(kf, n=400, seed=5):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        pos = 0.01 * rng.standard_normal(3)
        att = 0.02 * rng.standard_normal(3)
        T = M * G * (1 + 0.1 * rng.standard_normal())
        out.append(kf.update(pos, att, T, k * PERIOD))
    return np.array(out)


def test_M7_1_old_path_bit_identical():
    """No thrust path is the step M KF; an identity path changes nothing, bit for bit."""
    assert np.array_equal(kf_run(VelocityKF(M)), kf_run(VelocityKF(M, thrust_path=ThrustPath(0.0, 0.0, PERIOD))))


def test_M7_1_kf_uses_the_path_output():
    """The KF with the path equals the plain KF fed the path's output (computed separately) on each predict."""
    rng = np.random.default_rng(11)
    data = [(0.01 * rng.standard_normal(3), 0.02 * rng.standard_normal(3), M * G * (1 + 0.1 * rng.standard_normal()))
            for _ in range(300)]
    kf1 = VelocityKF(M, thrust_path=ThrustPath(0.010, 0.070, PERIOD))
    kf2, tp = VelocityKF(M), ThrustPath(0.010, 0.070, PERIOD)
    for k, (p, a, T) in enumerate(data):
        v1 = kf1.update(p, a, T, k * PERIOD)
        v2 = kf2.update(p, a, tp.step(T) if k > 0 else T, k * PERIOD)
        assert np.array_equal(v1, v2)


# ---------- M7.2: noise covariances ----------

@pytest.mark.parametrize("chain", ["x", "y", "z"])
def test_M7_2_lags_equal_impulse_response_series(chain):
    """C(l) = sum_j h_{j+l} D h_j' with h_0 = Ce E + Dw, h_j = Ce A^j E: an independent derivation."""
    A, E, D, Ce, Dw = ll.noise_process(chain, PERIOD, POS_STD, ATT_STD)
    nl = 12
    h, Aj = [Ce @ E + Dw], np.eye(2)
    for _ in range(20000):
        Aj = A @ Aj
        h.append(Ce @ Aj @ E)
        if np.abs(Aj).max() < 1e-20:
            break
    h += [0 * h[0]] * nl
    ref = np.array([sum(h[j + l] @ D @ h[j].T for j in range(len(h) - nl)) for l in range(nl)])
    C = ll.noise_lags(chain, PERIOD, POS_STD, ATT_STD, nl)
    for l in range(nl):
        assert np.abs(C[l] - ref[l]).max() <= 1e-12 * np.abs(ref[0]).max(), l


def test_M7_2_steady_gain_is_the_filter_fixed_point():
    """The steady-state gain is a fixed point of the KF covariance recursion and equals the real VelocityKF's gain
    after it has run long enough."""
    L, F, Gv = ll.kf_steady_state(PERIOD)
    kf = VelocityKF(M)
    for k in range(5000):
        kf.update(np.zeros(3), np.zeros(3), M * G, k * PERIOD)
    Pm = F @ kf.P[0] @ F.T + np.outer(Gv, Gv) * kf.sa ** 2
    L_kf = Pm[:, 0] / (Pm[0, 0] + kf.sp ** 2)
    assert np.abs(L - L_kf).max() <= 1e-9 * np.abs(L).max()


def test_M7_2_monte_carlo_of_the_real_filter():
    """1e5 frames of the real VelocityKF at hover with Vicon-spec noise only: the sample lag covariances of the
    chain noise [pos, vel, att] agree with the closed form within the joint 99% interval (batch means)."""
    n, warm, nb, nl = 100_000, 3000, 100, 4
    rng = np.random.default_rng(2026)
    kf = VelocityKF(M)
    ep = POS_STD * rng.standard_normal((n + warm, 3))
    ea = ATT_STD * rng.standard_normal((n + warm, 3))
    vel = np.zeros((n + warm, 3))
    for k in range(n + warm):
        vel[k] = kf.update(ep[k], ea[k], M * G, k * PERIOD)
    ep, ea, vel = ep[warm:], ea[warm:], vel[warm:]
    series = {"x": np.column_stack([ep[:, 0], vel[:, 0], ea[:, 1]]),
              "y": np.column_stack([ep[:, 1], vel[:, 1], ea[:, 0]]),
              "z": np.column_stack([ep[:, 2], vel[:, 2]])}
    checks = []
    for chain, S in series.items():
        C = ll.noise_lags(chain, PERIOD, POS_STD, ATT_STD, nl)
        L = len(S) // nb
        for l in range(nl):
            est = np.array([(S[b * L + l:(b + 1) * L][:, :, None] * S[b * L:(b + 1) * L - l][:, None, :]).mean(0)
                            for b in range(nb)])
            mean, se = est.mean(0), est.std(0, ddof=1) / np.sqrt(nb)
            checks.append((chain, l, C[l], mean, se))
    m = sum(c[2].size for c in checks)
    z = z_joint(m)
    for chain, l, C, mean, se in checks:
        ok = np.abs(mean - C) <= z * se + 1e-30
        assert ok.all(), (chain, l, C, mean, se)


# ---------- M7.3: the correction is exact in expectation, and inert at zero noise ----------

def chain_data(chain, tau=0.328, T=16.0, seed=0):
    """Noise-free scaled chain data from the linear 8-state plant flown under u = -K x + probe (exact ZOH)."""
    dt = CTRL["dt"]
    Ac, Bc = lab_lqr.continuous_model(M, tau)
    Ad, Bd = lab_lqr.zoh(Ac, Bc, dt)
    probe = a1.Probe(seed=seed, amp=ll.AMP, input_tol=U_TOL)
    x = np.zeros(8)
    X, U = [], []
    for k in range(int(round(T / dt))):
        ub = probe(k * dt)
        X.append(x)
        U.append(ub)
        x = Ad @ x + Bd @ (-CTRL["K"] @ x + ub)
    X, U = np.array(X), np.array(U)
    idx, inp = ll.CHAINS[chain]
    Qs = CTRL["Q"][np.ix_(idx, idx)] * np.outer(S_TOL[idx], S_TOL[idx])
    Rs = CTRL["R"][np.ix_([inp], [inp])] * U_TOL[inp] ** 2
    return X[:, idx] / S_TOL[idx], U[:, [inp]] / U_TOL[inp], Qs, Rs


def direct_rows(X, U, K, Qs, Rs, W, dt):
    """[Psi | Phi] written out sample by sample from the paper's window equation (independent of window_forms)."""
    rows = []
    for s in range(0, len(X) - W, W):
        xs, xe = X[s], X[s + W]
        psi_v = [xe[a] * xe[b] - xs[a] * xs[b] for a in range(X.shape[1]) for b in range(a, X.shape[1])]
        Sxx = sum((np.outer(X[t], X[t]) + np.outer(X[t + 1], X[t + 1])) / 2 for t in range(s, s + W)) * dt
        Sux = sum(np.outer(U[t], (X[t] + X[t + 1]) / 2) for t in range(s, s + W)) * dt
        psi_u = (2 * Rs @ (Sux + K @ Sxx)).reshape(-1)
        Phi = np.sum(Sxx * (Qs + K.T @ Rs @ K))
        rows.append(np.r_[psi_v, psi_u, Phi])
    return np.array(rows)


@pytest.mark.parametrize("chain", ["x", "y", "z"])
def test_M7_3_basis_reproduces_the_regression_rows(chain):
    X, U, Qs, Rs = chain_data(chain)
    W, dt = ll.WINDOW, CTRL["dt"]
    K = RNG.standard_normal((1, X.shape[1]))
    _, B = a1.basis_gram(X, U, W, dt)
    rows = B @ a1.regressor_map(K, Qs, Rs).T
    ref = direct_rows(X, U, K, Qs, Rs, W, dt)
    assert np.abs(rows - ref).max() <= 1e-12 * np.abs(ref).max()


@pytest.mark.parametrize("tau,seed", [(0.328, 0), (0.524, 1), (0.869, int(RNG.integers(2, 1000)))])
def test_M7_3_zero_noise_equals_the_step_m_learner(tau, seed):
    """With a zero noise covariance the corrected learner solves the same least squares as the step M learner
    (normal equations instead of lstsq: equal to rounding, 1e-9). noise=None is the step M code path itself."""
    dt = CTRL["dt"]
    Ac, Bc = lab_lqr.continuous_model(M, tau)
    Ad, Bd = lab_lqr.zoh(Ac, Bc, dt)
    probe = a1.Probe(seed=seed, amp=ll.AMP, input_tol=U_TOL)
    x, X, U = np.zeros(8), [], []
    for k in range(1600):
        ub = probe(k * dt)
        X.append(x)
        U.append(ub)
        x = Ad @ x + Bd @ (-CTRL["K"] @ x + ub)
    X, U = np.array(X), np.array(U)
    nm = ll.noise_model(P, CTRL["K"], S_TOL, U_TOL)
    zero = {k: (0 * C, Ku) for k, (C, Ku) in nm.items()}
    K0 = ll.learn_chains(X, U, CTRL["Q"], CTRL["R"], dt, S_TOL, U_TOL)[0]
    Kz = ll.learn_chains(X, U, CTRL["Q"], CTRL["R"], dt, S_TOL, U_TOL, noise=zero)[0]
    assert np.abs(Kz - K0).max() <= 1e-9 * np.abs(K0).max()


def noise_sequence(chain, n, rng):
    """A stationary realization of the chain's noise process (scaled), started from its stationary covariance."""
    A, E, D, Ce, Dw = ll.noise_process(chain, PERIOD, POS_STD, ATT_STD)
    from scipy.linalg import solve_discrete_lyapunov
    Se = solve_discrete_lyapunov(A, E @ D @ E.T)
    eps = np.linalg.cholesky(Se) @ rng.standard_normal(2)
    w = rng.standard_normal((n, 2)) * np.sqrt(np.diag(D))
    out = np.zeros((n, Ce.shape[0]))
    for k in range(n):
        eps = A @ eps + E @ w[k]
        out[k] = Ce @ eps + Dw @ w[k]
    idx = ll.CHAINS[chain][0]
    return out / S_TOL[idx]


@pytest.mark.parametrize("chain", ["x", "y", "z"])
def test_M7_3_corrected_normal_equations_are_unbiased(chain):
    """Fixed noise-free trajectory, 2000 noise draws of the modeled process (state noise n, input noise Ku n):
    the mean corrected normal-equation matrix [Psi Phi]'[Psi Phi] at a random actor equals the noise-free one
    within the joint 99% interval; the uncorrected mean is outside it."""
    X, U, Qs, Rs = chain_data(chain)
    W, dt = ll.WINDOW, CTRL["dt"]
    C, Ku = ll.noise_model(P, CTRL["K"], S_TOL, U_TOL)[chain]
    rng = np.random.default_rng(77)
    K = 0.5 * rng.standard_normal((1, X.shape[1]))
    L = a1.regressor_map(K, Qs, Rs)
    iu = np.triu_indices(L.shape[0])
    clean = (L @ a1.basis_gram(X, U, W, dt)[0] @ L.T)[iu]
    corr, raw = [], []
    for _ in range(2000):
        nz = noise_sequence(chain, len(X), rng)
        Xn, Un = X + nz, U + nz @ Ku.T
        corr.append((L @ a1.basis_gram(Xn, Un, W, dt, C, Ku)[0] @ L.T)[iu])
        raw.append((L @ a1.basis_gram(Xn, Un, W, dt)[0] @ L.T)[iu])
    corr, raw = np.array(corr), np.array(raw)
    z = z_joint(len(clean))
    se_c = corr.std(0, ddof=1) / np.sqrt(len(corr))
    se_r = raw.std(0, ddof=1) / np.sqrt(len(raw))
    assert (np.abs(corr.mean(0) - clean) <= z * se_c).all()
    assert (np.abs(raw.mean(0) - clean) > z * se_r).any()


# ---------- M7.4: closed-loop consistency with noisy feedback ----------

def closed_loop_learn(tau, noise_seed, probe_seed=0, warm=2.0, T=None, noisy=True, models=None):
    """Linear 8-state plant at the true tau, 100 Hz, feedback u = -K x_hat + probe on the measured state (Vicon
    position and attitude, real VelocityKF velocity). Returns the learned K~ for each noise model in `models`."""
    T = ll.T_PE if T is None else T
    dt = CTRL["dt"]
    Ac, Bc = lab_lqr.continuous_model(M, tau)
    Ad, Bd = lab_lqr.zoh(Ac, Bc, dt)
    K = CTRL["K"]
    probe = a1.Probe(seed=probe_seed, amp=ll.AMP, input_tol=U_TOL)
    rng = np.random.default_rng(noise_seed)
    kf = VelocityKF(M)
    x, u_prev = np.zeros(8), np.zeros(3)
    nw, nt = int(round(warm / dt)), int(round(T / dt))
    X, U = [], []
    for k in range(nw + nt):
        ep = POS_STD * rng.standard_normal(3) * noisy
        ea = ATT_STD * rng.standard_normal(3) * noisy
        pos_m = x[:3] + ep
        att_m = np.r_[x[6] + ea[0], x[7] + ea[1], ea[2]]
        v = kf.update(pos_m, att_m, M * G + u_prev[2], k * dt)
        xh = np.r_[pos_m, v, att_m[:2]]
        ub = probe((k - nw) * dt) if k >= nw else np.zeros(3)
        u = -K @ xh + ub
        if k >= nw:
            X.append(xh)
            U.append(u + K @ xh)
        x = Ad @ x + Bd @ u
        u_prev = u
    X, U = np.array(X), np.array(U)
    return {name: ll.learn_chains(X, U, CTRL["Q"], CTRL["R"], dt, S_TOL, U_TOL, noise=nm)[0]
            for name, nm in models.items()}


@pytest.mark.skip(reason="M7.4 withdrawn in step M addendum 3 (its criterion assumed the DM19 feedback effect is "
                         "zero); replaced by M8.2's exact closed-loop prediction. Kept for the record.")
@pytest.mark.parametrize("tau", [0.328, 0.524])
def test_M7_4_closed_loop_consistency(tau):
    nm = ll.noise_model(P, CTRL["K"], S_TOL, U_TOL)
    ref = closed_loop_learn(tau, 0, noisy=False, models={"ols": None})["ols"]
    runs = [closed_loop_learn(tau, 1000 + i, models={"ols": None, "corr": nm}) for i in range(200)]
    m = CHAIN_MASK.sum()
    z = z_joint(m)
    out = {}
    for name in ("corr", "ols"):
        D = np.array([r[name][CHAIN_MASK] for r in runs])
        mean, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(len(D))
        out[name] = (mean - ref[CHAIN_MASK]) / se
    print(f"\ntau {tau}: reference {np.round(ref[CHAIN_MASK], 4)}")
    print(f"  corrected mean - reference, in standard errors (DM19 residual): {np.round(out['corr'], 2)}")
    print(f"  uncorrected mean - reference, in standard errors: {np.round(out['ols'], 2)}  (joint z {z:.2f})")
    assert (np.abs(out["corr"]) <= z).all()
    assert (np.abs(out["ols"]) > z).any()
