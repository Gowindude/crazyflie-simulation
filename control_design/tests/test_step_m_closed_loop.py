"""Offline requirements for step M addendum 3 (claude/REQUIREMENTS.md M8.1 to M8.4): the exact expectation of
the noise-corrected Gram under closed-loop noisy feedback (DM20), and the 64 s probing flight (DM21, DM22).

Each check compares against an independent derivation or a Monte Carlo of the loop, at a tight tolerance or a
joint (Bonferroni) 99% interval with fixed seeds. The batched Monte Carlo simulator is itself checked against the
real VelocityKF loop. Assumptions behind the expected values (process rule): linear plant, white Gaussian Vicon
noise, KF attitude-to-acceleration map linearized along the noise-free path (neglected terms about 3e-6
relative). The DM19 feedback effect is inside the expected value, not assumed zero.
"""
import numpy as np
import pytest
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import t as student_t

import algorithm1 as a1
import closed_loop_moments as cm
import lab_learning as ll
from lab_link import VelocityKF
from trajectories import SEQ_LAB_END, SEQ_LAB_STEPS, SEQ_LONG_END, SEQ_LONG_STEPS, duration, reference

RNG = np.random.default_rng(20261219 + 3)
S_TOL, U_TOL = ll.tolerances(cm.M)


def z_joint(m, dof, level=0.99):
    """Two-sided joint `level` quantile over m entries (Bonferroni), Student t with the standard errors' dof."""
    return student_t.ppf(1 - (1 - level) / (2 * m), dof)


def real_loop(su, ep, ea):
    """The M7.4 loop written with the real VelocityKF, one run."""
    K, Ad, Bd, dt = su["K"], su["Ad"], su["Bd"], su["dt"]
    kf, x, up = VelocityKF(cm.M), np.zeros(8), np.zeros(3)
    XH = []
    for k in range(len(ep)):
        pm = x[:3] + ep[k]
        am = np.r_[x[6] + ea[k, 0], x[7] + ea[k, 1], ea[k, 2]]
        v = kf.update(pm, am, cm.M * cm.G + up[2], k * dt)
        xh = np.r_[pm, v, am[:2]]
        u = -K @ xh + su["ub"][k]
        XH.append(xh)
        x = Ad @ x + Bd @ u
        up = u
    return np.array(XH)


@pytest.mark.parametrize("tau,seed", [(0.328, 1), (0.524, 2), (float(RNG.uniform(0.2, 0.9)), 3)])
def test_M8_simulator_equals_the_real_filter_loop(tau, seed):
    su = cm.setup(tau, 3.0, probe_seed=seed)
    n = su["nw"] + su["nt"]
    ep, ea = cm.noise(3, n, np.random.default_rng(seed))
    XH = cm.simulate(su, ep, ea)[0]
    for b in range(3):
        ref = real_loop(su, ep[b], ea[b])
        assert np.abs(XH[b] - ref).max() <= 1e-12 * np.abs(ref).max()


# ---------- M8.1: closed-loop covariance ----------

def state_cov(mats, n):
    Dn = np.diag(np.r_[[cm.POS_STD ** 2] * 3, [cm.ATT_STD ** 2] * 3])
    Sig, out = np.zeros((cm.NS, cm.NS)), []
    for k in range(n):
        A, Bw, H, Dw = mats[k]
        out.append(H @ Sig @ H.T + Dw @ Dn @ Dw.T)            # Cov(y_k)
        Sig = A @ Sig @ A.T + Bw @ Dn @ Bw.T
    return np.array(out), Sig


def test_M8_1_covariance_matches_monte_carlo():
    """Cov(x_hat_k, U_k) propagated through the linearized closed loop equals a 10^4-run Monte Carlo of the
    (nonlinear-KF) loop at the last frame and mid-probe, within the joint 99% interval."""
    su = cm.setup(0.524, 4.0, probe_seed=5)
    n = su["nw"] + su["nt"]
    z = np.zeros((1, n, 3))
    _, _, _, ATT, THR = cm.simulate(su, z, z)
    mats = cm.ltv(su, ATT[0], THR[0])
    Cy, _ = state_cov(mats, n)
    rng = np.random.default_rng(81)
    frames = [su["nw"] + su["nt"] // 2, n - 1]
    rows = list(range(8))                                       # U is the probe: deterministic, variance 0
    sums = {f: [] for f in frames}
    for _ in range(40):
        ep, ea = cm.noise(250, n, rng)
        XH = cm.simulate(su, ep, ea)[0]
        for f in frames:
            d = XH[:, f, :] - XH[:, f, :].mean(0)
            sums[f].append(d.T @ d / (len(d) - 1))
    checks = []
    for f in frames:
        est = np.array(sums[f])                                 # 40 batch covariances of 250 runs
        checks.append((f, Cy[f][np.ix_(rows, rows)], est.mean(0), est.std(0, ddof=1) / np.sqrt(len(est))))
        assert np.abs(Cy[f][8:, :]).max() == 0.0                # U rows carry no noise with feedback on
    z = z_joint(sum(c[1].size for c in checks), 39)
    for f, C, mean, se in checks:
        assert (np.abs(mean - C) <= z * se + 1e-300).all(), (f, (mean - C) / se)


def test_M8_1_hover_steady_state_solves_lyapunov():
    """Probe off, long run: the KF gain converges, the loop is time invariant, and the propagated covariance
    solves the discrete Lyapunov equation of the final A, B to 1e-12 relative."""
    su = cm.setup(0.328, 60.0, warm=0.0)
    su["ub"][:] = 0.0
    n = su["nw"] + su["nt"]
    z = np.zeros((1, n, 3))
    _, _, _, ATT, THR = cm.simulate(su, z, z)
    mats = cm.ltv(su, ATT[0], THR[0])
    _, Sig = state_cov(mats, n)
    A, Bw = mats[-1][0], mats[-1][1]
    Dn = np.diag(np.r_[[cm.POS_STD ** 2] * 3, [cm.ATT_STD ** 2] * 3])
    ref = solve_discrete_lyapunov(A, Bw @ Dn @ Bw.T)
    assert np.abs(Sig - ref).max() <= 1e-12 * np.abs(ref).max()


def test_M8_1_feedback_cut_leaves_the_plant_noise_free():
    """Noise not fed to the controller: the plant block of the deviation state, and its cross-covariance with
    the KF block, stay exactly 0."""
    su = cm.setup(0.328, 4.0)
    n = su["nw"] + su["nt"]
    z = np.zeros((1, n, 3))
    _, _, _, ATT, THR = cm.simulate(su, z, z, feedback=False)
    mats = cm.ltv(su, ATT[0], THR[0], feedback=False)
    Dn = np.diag(np.r_[[cm.POS_STD ** 2] * 3, [cm.ATT_STD ** 2] * 3])
    Sig = np.zeros((cm.NS, cm.NS))
    for A, Bw, _, _ in mats:
        Sig = A @ Sig @ A.T + Bw @ Dn @ Bw.T
        assert np.abs(Sig[:8, :]).max() == 0.0


# ---------- M8.2: exact expectation of the corrected Gram ----------

@pytest.mark.parametrize("chain", ["x", "y", "z"])
def test_M8_2a_zero_noise_prediction_is_the_noise_free_gram(chain):
    su = cm.setup(0.328, 4.0)
    _, G0, S, mats = cm.predict(su, chain)
    s_tol, u_tol = ll.tolerances(cm.M)
    idx, _ = ll.CHAINS[chain]
    m_zero = cm.expected_gram  # same machinery with S = 0 and no correction
    n = su["nw"] + su["nt"]
    z = np.zeros((1, n, 3))
    XH, UR, _, _, _ = cm.simulate(su, z, z)
    X = XH[0, su["nw"]:][:, idx] / s_tol[idx]
    U = UR[0, su["nw"]:][:, [ll.CHAINS[chain][1]]] / u_tol[ll.CHAINS[chain][1]]
    starts = np.arange(0, len(X) - ll.WINDOW, ll.WINDOW)
    Zall = np.hstack([X, U])
    m = np.stack([Zall[s:s + ll.WINDOW + 1].reshape(-1) for s in starts])
    Mf = a1.window_forms(len(idx), 1, ll.WINDOW, su["dt"])
    Gz = m_zero(m, 0 * S, Mf, None)
    assert np.abs(Gz - G0).max() <= 1e-9 * np.abs(G0).max()


@pytest.mark.parametrize("chain", ["x", "y", "z"])
def test_M8_2b_learner_noise_model_gives_the_noise_free_gram(chain):
    """If every window's noise covariance is the learner's own Gamma (the M7.3 situation: noise independent of
    the true state, as modeled), the expected corrected Gram equals the noise-free one to 1e-9."""
    su = cm.setup(0.524, 4.0, probe_seed=4)
    _, G0, S, _ = cm.predict(su, chain)
    idx, inp = ll.CHAINS[chain]
    C, Ku = ll.noise_model(cm.P, su["K"], S_TOL, U_TOL)[chain]
    Gam = a1.window_noise_cov(C, Ku, ll.WINDOW)
    n = su["nw"] + su["nt"]
    z = np.zeros((1, n, 3))
    XH, UR, _, _, _ = cm.simulate(su, z, z)
    X = XH[0, su["nw"]:][:, idx] / S_TOL[idx]
    U = UR[0, su["nw"]:][:, [inp]] / U_TOL[inp]
    starts = np.arange(0, len(X) - ll.WINDOW, ll.WINDOW)
    Zall = np.hstack([X, U])
    m = np.stack([Zall[s:s + ll.WINDOW + 1].reshape(-1) for s in starts])
    Mf = a1.window_forms(len(idx), 1, ll.WINDOW, su["dt"])
    Ge = cm.expected_gram(m, np.broadcast_to(Gam, S.shape), Mf, Gam)
    assert np.abs(Ge - G0).max() <= 1e-9 * np.abs(G0).max()


M82C_CASES = [(0.328, 16.0, 0), (0.524, 16.0, 0), (0.328, 64.0, 0), (0.524, 64.0, 0),
              (float(RNG.uniform(0.2, 0.9)), 16.0, int(RNG.integers(10, 1000))),
              (float(RNG.uniform(0.2, 0.9)), 16.0, int(RNG.integers(10, 1000)))]


def monte_carlo_grams(su, runs, seed, chunk=50):
    n = su["nw"] + su["nt"]
    rng = np.random.default_rng(seed)
    out = {c: [] for c in ll.CHAINS}
    for _ in range(runs // chunk):
        ep, ea = cm.noise(chunk, n, rng)
        XH, UR, _, _, _ = cm.simulate(su, ep, ea)
        for c in ll.CHAINS:
            out[c].append(cm.chain_gram(XH, UR, su, c))
    return {c: np.concatenate(v) for c, v in out.items()}


@pytest.mark.parametrize("tau,T,probe_seed", M82C_CASES)
def test_M8_2c_closed_loop_expectation(tau, T, probe_seed):
    """400 seeds of the noisy closed loop: the mean corrected Gram equals the prediction within the joint 99%
    interval on every entry of every chain; where the predicted feedback term exceeds 4 standard errors, the
    noise-free Gram is outside the interval on at least one entry."""
    su = cm.setup(tau, T, probe_seed=probe_seed)
    grams = monte_carlo_grams(su, 400, seed=int(1000 * tau) + int(T) + probe_seed)
    iu = {}
    preds = {}
    for c in ll.CHAINS:
        Gp, G0, _, _ = cm.predict(su, c)
        iu[c] = np.triu_indices(len(Gp))
        preds[c] = (Gp[iu[c]], G0[iu[c]])
    m = sum(len(p[0]) for p in preds.values())
    z = z_joint(m, 399)
    for c in ll.CHAINS:
        D = grams[c][:, iu[c][0], iu[c][1]]
        mean, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(len(D))
        Gp, G0 = preds[c]
        r_pred, r_clean, r_fb = (mean - Gp) / se, (mean - G0) / se, (Gp - G0) / se
        print(f"\n{c} tau {tau:.3f} T {T}: max |mean - pred| {np.abs(r_pred).max():.2f} se, "
              f"max |pred - clean| {np.abs(r_fb).max():.2f} se, max |mean - clean| {np.abs(r_clean).max():.2f} se "
              f"(joint z {z:.2f})")
        assert (np.abs(r_pred) <= z).all(), (c, np.round(r_pred, 2))
        if np.abs(r_fb).max() > 4:
            assert (np.abs(r_clean) > z).any(), c


# ---------- M8.4: flight and probing length ----------

def test_M8_4_long_flight_reference():
    assert duration("step_seq_lab_long") == SEQ_LONG_END == 78.0
    assert duration("step_seq_lab") == SEQ_LAB_END == 30.0
    for t in np.r_[RNG.uniform(0, 78, 200), [s[0] for s in SEQ_LONG_STEPS], [s[0] - 1e-9 for s in SEQ_LONG_STEPS]]:
        ref = np.zeros(3)
        for ts, axis, size in SEQ_LONG_STEPS:
            ref[axis] += size * (t >= ts)
        p, v, a, yaw = reference("step_seq_lab_long", t)
        assert np.array_equal(p, ref) and not v.any() and not a.any() and yaw == 0.0
    assert SEQ_LONG_STEPS[0] == SEQ_LAB_STEPS[0]
    assert [s[1:] for s in SEQ_LONG_STEPS] == [s[1:] for s in SEQ_LAB_STEPS]
    assert SEQ_LONG_STEPS[0][0] + 64.0 < SEQ_LONG_STEPS[1][0]


@pytest.mark.parametrize("t_pe", [16.0, 64.0])
def test_M8_4_probing_length(t_pe):
    """The learner probes for exactly t_pe / dt outer steps after the switch (6400 at 64 s); default 16 s."""
    import lab_lqr
    ctrl = lab_lqr.design(cm.P, 0.108)
    kw = {} if t_pe == 16.0 else {"t_pe": t_pe}
    lr = ll.make_learner("always", 1.0, ctrl, **kw)
    assert lr.t_pe == t_pe
    dt = ctrl["dt"]
    x = np.zeros(8)
    t0 = 1.0                                                 # the anchored switch, as on the flight
    for k in range(int(round((t_pe + 1) / dt))):
        lr.step(t0 + k * dt, x, np.zeros(3), 0.0, 1.0, 0.6, True, np.zeros(3))
    assert lr.t_switch == t0
    assert len(lr._X) == int(round(t_pe / dt))
    assert lr.data_spent == len(lr._X) * dt


# ---------- M8.3: size of the feedback effect and the learned gains (report only) ----------

@pytest.mark.parametrize("tau,T", [(0.328, 16.0), (0.524, 16.0), (0.328, 64.0), (0.524, 64.0)])
def test_M8_3_gain_report(tau, T):
    """Report, no pass/fail beyond finiteness: per chain the predicted feedback term relative to G_b; the
    corrected and uncorrected learned gains against the noise-free learner over 400 seeds (bias and spread,
    relative); the fraction of runs whose attitude gain is more than 25% off."""
    su = cm.setup(tau, T)
    ctrl, dt, nw = su["ctrl"], su["dt"], su["nw"]
    n = nw + su["nt"]
    zero = np.zeros((1, n, 3))
    XH0, UR0, _, _, _ = cm.simulate(su, zero, zero)
    ref = ll.learn_chains(XH0[0, nw:], UR0[0, nw:], ctrl["Q"], ctrl["R"], dt, S_TOL, U_TOL)[0]
    nm = ll.noise_model(cm.P, su["K"], S_TOL, U_TOL)
    rng = np.random.default_rng(int(1000 * tau) + int(T) + 99)
    Ks = {"corr": [], "ols": []}
    for _ in range(8):
        ep, ea = cm.noise(50, n, rng)
        XH, UR, _, _, _ = cm.simulate(su, ep, ea)
        for b in range(50):
            X, U = XH[b, nw:], UR[b, nw:]
            Ks["corr"].append(ll.learn_chains(X, U, ctrl["Q"], ctrl["R"], dt, S_TOL, U_TOL, noise=nm)[0])
            Ks["ols"].append(ll.learn_chains(X, U, ctrl["Q"], ctrl["R"], dt, S_TOL, U_TOL)[0])
    print(f"\ntau {tau} T {T}")
    for c, (idx, inp) in ll.CHAINS.items():
        Gp, G0, _, _ = cm.predict(su, c)
        r = ref[inp, idx]
        line = f"  {c}: feedback term max |pred - clean| / max |clean| {np.abs(Gp - G0).max() / np.abs(G0).max():.2e}; ref {np.round(r, 3)}"
        for name in ("corr", "ols"):
            D = np.array([k[inp, idx] for k in Ks[name]])
            assert np.isfinite(D).all()
            bias, sd = (D.mean(0) - r) / np.abs(r), D.std(0) / np.abs(r)
            line += f"\n     {name}: bias {np.round(100 * bias, 1)} %, sd {np.round(100 * sd, 1)} %"
            if c != "z":
                off = np.mean(np.abs(D[:, -1] - r[-1]) > 0.25 * abs(r[-1]))
                line += f", attitude gain > 25% off in {100 * off:.1f} % of runs"
        print(line)
