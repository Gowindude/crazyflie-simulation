"""Step M addendum 4 offline tests (claude/REQUIREMENTS.md M9.1 to M9.5): the second-order attitude model with the
gyro rate. Each test compares against an independently derived quantity (closed form, identity, exact data), so a
failure means a math error.

    python -m pytest control_design/tests/test_step_m9.py
"""
import os
import sys

import numpy as np
import pytest
from scipy.linalg import expm, solve_continuous_are

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import algorithm1 as a1
import hardware
import lab_learning as ll
import lab_lqr
import lab_sysid as sid
from lab_link import AttitudeFilter, GyroLog
from trajectories import SEQ_ATT2_STEPS, SEQ_LONG_STEPS, SEQ_LONG_END, duration, reference

P = hardware.PROFILES["cf21_vicon"]
M = P["mass"]
G = 9.81
DT = P["lab"]["outer_dt"]
RNG = np.random.default_rng(20261220)
MASK2 = np.zeros((3, 10), bool)
for _idx, _inp in ll.CHAINS2.values():
    MASK2[_inp, _idx] = True
WN1, ZETA1 = 13.9, 1.17          # a model near the replica's identified s = 1 values (any positive values work)


# ---------- M9.1: the model ----------

@pytest.mark.parametrize("wn,zeta,m", [(WN1, ZETA1, M)] + [tuple(RNG.uniform([4, 0.5, 0.02], [20, 4, 0.04]))
                                                            for _ in range(3)])
def test_M9_1_entries(wn, zeta, m):
    A, B = lab_lqr.continuous_model2(m, wn, zeta)
    Aw, Bw = np.zeros((10, 10)), np.zeros((10, 3))
    Aw[0, 3] = Aw[1, 4] = Aw[2, 5] = 1          # x' = vx, y' = vy, z' = vz
    Aw[3, 7], Aw[4, 6] = G, -G                  # vx' = g theta, vy' = -g phi (ENU)
    Bw[5, 2] = 1 / m                            # vz' = dT / m
    Aw[6, 8] = Aw[7, 9] = 1                     # phi' = p, theta' = q
    Aw[8, 6] = Aw[9, 7] = -wn ** 2              # p' = wn^2 (phi_c - phi) - 2 zeta wn p
    Aw[8, 8] = Aw[9, 9] = -2 * zeta * wn
    Bw[8, 0] = Bw[9, 1] = wn ** 2
    assert np.array_equal(A, Aw) and np.array_equal(B, Bw)


@pytest.mark.parametrize("wn,zeta", [(WN1, ZETA1), (7.9, 2.5), (6.2, 4.3)])
def test_M9_1_zoh_dare_decoupling(wn, zeta):
    d = lab_lqr.design2(P, wn, zeta)
    blk = expm(np.block([[d["Ac"], d["Bc"]], [np.zeros((3, 13))]]) * DT)
    assert np.allclose(d["Ad"], blk[:10, :10], rtol=0, atol=1e-12)
    assert np.allclose(d["Bd"], blk[:10, 10:], rtol=0, atol=1e-12)
    Q8, R = lab_lqr.weights(8, M)
    assert np.array_equal(d["Q"][:8, :8], Q8) and not d["Q"][8:].any() and not d["Q"][:, 8:].any()
    assert np.array_equal(d["R"], R)
    Ad, Bd, Pm = d["Ad"], d["Bd"], d["P"]
    res = Ad.T @ Pm @ Ad - Pm - Ad.T @ Pm @ Bd @ np.linalg.solve(R + Bd.T @ Pm @ Bd, Bd.T @ Pm @ Ad) + d["Q"]
    assert np.abs(res).max() <= 1e-10 * np.abs(Pm).max()
    assert np.abs(d["K"][~MASK2]).max() <= 1e-12 * np.abs(d["K"]).max()
    assert np.abs(np.linalg.eigvals(Ad - Bd @ d["K"])).max() < 1


def test_M9_1_first_order_design_unchanged():
    """design() is untouched: the 8-state gain still equals the DARE solution built here from scratch."""
    d = lab_lqr.design(P, 0.108)
    Ac, Bc = lab_lqr.continuous_model(M, 0.108)
    Ad, Bd = lab_lqr.zoh(Ac, Bc, DT)
    Q, R = lab_lqr.weights(8, M)
    from scipy.linalg import solve_discrete_are
    Pm = solve_discrete_are(Ad, Bd, Q, R)
    assert np.array_equal(d["K"], np.linalg.solve(R + Bd.T @ Pm @ Bd, Bd.T @ Pm @ Ad))


# ---------- M9.2: gyro log ----------

@pytest.mark.parametrize("delay", [0.0, 0.010, 0.0137])
def test_M9_2_gyro_log_newest_old_enough(delay):
    g = GyroLog(delay)
    ts = np.cumsum(RNG.uniform(0.001, 0.003, 600))
    vals = RNG.normal(size=(600, 3))
    reads = np.sort(RNG.uniform(0, ts[-1] + 0.02, 200))
    i = 0
    for tr in reads:
        while i < len(ts) and ts[i] <= tr:
            g.record(ts[i], vals[i])
            i += 1
        ok = np.nonzero(ts[:i] <= tr - delay + 1e-12)[0]
        want = vals[ok[-1]] if len(ok) else np.zeros(3)
        assert np.array_equal(g.read(tr), want)


# ---------- M9.3: attitude filter ----------

def test_M9_3_recursion_and_vicon_convergence():
    wc, f = 1.0, 100.0
    a = wc / f
    af = AttitudeFilter(wc, f)
    v0 = RNG.normal(size=3)
    assert np.array_equal(af.update(v0, np.zeros(3)), v0)
    v = RNG.normal(size=3)
    for k in range(1, 301):                       # constant Vicon, zero gyro: error (1 - a)^k exactly
        out = af.update(v, np.zeros(3))
        assert np.allclose(out - v, (1 - a) ** k * (v0 - v), rtol=0, atol=1e-13)   # roundoff over k steps
    af2 = AttitudeFilter(wc, f)                    # the recursion itself on random inputs
    att = None
    for _ in range(100):
        vv, gg = RNG.normal(size=3), RNG.normal(size=3)
        out = af2.update(vv, gg)
        att = vv.copy() if att is None else (1 - a) * (att + gg / f) + a * vv
        assert np.array_equal(out, att)


def test_M9_3_gyro_bias_steady_error():
    """Vicon at rest (0), gyro bias b: fixed point e = (1 - a)(e + b/f), e = b (1 - a) / (a f)."""
    wc, f = 1.0, 100.0
    a = wc / f
    af = AttitudeFilter(wc, f)
    b = RNG.normal(0, 0.01, 3)
    af.update(np.zeros(3), b)
    for _ in range(20000):
        out = af.update(np.zeros(3), b)
    assert np.allclose(out, b * (1 - a) / (a * f), rtol=1e-10, atol=0)


def test_M9_3_vicon_noise_variance():
    """White Vicon noise sigma, no motion, no gyro: e_k = (1 - a) e_{k-1} + a n_k, steady variance a^2 s^2 / (1 - (1 - a)^2);
    Monte Carlo mean of e^2 within its 99% interval."""
    wc, f, sig = 1.0, 100.0, 0.00175
    a = wc / f
    want = a ** 2 * sig ** 2 / (1 - (1 - a) ** 2)
    rng = np.random.default_rng(5)
    runs, burn = 4000, 2000
    af = AttitudeFilter(wc, f)
    af.att = np.zeros(runs)                       # vectorized over runs: the recursion is elementwise
    for _ in range(burn):
        af.update(sig * rng.standard_normal(runs), np.zeros(runs))
    e2 = af.att ** 2
    # e is Gaussian with variance want, so e^2 has variance 2 want^2
    se = np.sqrt(2) * want / np.sqrt(runs)
    assert abs(e2.mean() - want) <= 2.576 * se


# ---------- M9.4: identification ----------

def axis_data(wn, zeta, dt, d, seed, T=64.0):
    A = np.array([[0, 1], [-wn ** 2, -2 * zeta * wn]])
    B = np.array([[0], [wn ** 2]])
    Ad, Bd = lab_lqr.zoh(A, B, dt)
    n = int(round(T / dt))
    t = np.arange(n) * dt
    rng = np.random.default_rng(seed)
    u = sum(0.01 * np.sin(w * t + rng.uniform(0, 2 * np.pi)) for w in a1.FREQS)
    S = np.zeros((n, 2))
    for k in range(n - 1):
        S[k + 1] = Ad @ S[k] + Bd[:, 0] * u[k]
    Sm = np.vstack([np.zeros((d, 2)), S[:n - d]])     # measured samples d samples old
    return Sm, u


@pytest.mark.parametrize("wn,zeta,d", [(WN1, ZETA1, 1), (7.9, 2.5, 0)] +
                         [(*RNG.uniform([4, 0.5], [20, 4]), int(RNG.integers(0, 2))) for _ in range(3)])
def test_M9_4a_regression_exact(wn, zeta, d):
    Sm, u = axis_data(wn, zeta, DT, d, seed=int(wn * 1000))
    w, z, Ac, Bc, _ = sid.identify_axis(Sm[:, 0], Sm[:, 1], u, DT, d)
    assert abs(w / wn - 1) <= 1e-6 and abs(z / zeta - 1) <= 1e-6
    assert abs(Ac[0, 1] - 1) <= 1e-6 and abs(Ac[0, 0]) <= 1e-6 * wn and abs(Bc[1] / wn ** 2 - 1) <= 1e-6


@pytest.mark.parametrize("wn,zeta,d", [(WN1, ZETA1, 1), (6.2, 4.3, 0)])
def test_M9_4b_gyro_angle_second_order(wn, zeta, d):
    errs = []
    for dt in (0.01, 0.005, 0.0025):
        Sm, u = axis_data(wn, zeta, dt, d, seed=7)
        ang = sid.gyro_angle(Sm[:, 0], Sm[:, 1], dt)
        w, z, *_ = sid.identify_axis(ang, Sm[:, 1], u, dt, d)
        errs.append(max(abs(w / wn - 1), abs(z / zeta - 1)))
    ratios = [errs[0] / errs[1], errs[1] / errs[2]]
    print(f"\n  wn {wn} zeta {zeta}: errors {['%.2e' % e for e in errs]}, ratios {['%.2f' % r for r in ratios]}")
    assert all(3.5 <= r <= 4.5 for r in ratios)


# ---------- M9.5: learner converges to the paper's closed form on the 10-state model ----------

def exact_probe_data2(wn_t, zeta_t, dt, seed, T=16.0):
    model = lab_lqr.design2(P, WN1, ZETA1)
    Ac, Bc = lab_lqr.continuous_model2(M, wn_t, zeta_t)
    Ad, Bd = lab_lqr.zoh(Ac, Bc, dt)
    s_tol, u_tol = ll.tolerances(M, n=10)
    probe = a1.Probe(seed=seed, amp=ll.AMP, input_tol=u_tol)
    n = int(round(T / dt))
    x = np.zeros(10)
    X, U = np.zeros((n, 10)), np.zeros((n, 3))
    for k in range(n):
        ub = probe(k * dt)
        X[k], U[k] = x, ub
        x = Ad @ x + Bd @ (-model["K"] @ x + ub)
    Pc = solve_continuous_are(Ac - Bc @ model["K"], Bc, model["Q"], model["R"])
    Kt_star = np.linalg.solve(model["R"], Bc.T @ Pc)
    return X, U, model, Kt_star, s_tol, u_tol


def rel2(K, K_star):
    return np.linalg.norm((K - K_star)[MASK2]) / np.linalg.norm(K_star[MASK2])


@pytest.mark.parametrize("wn_t,zeta_t,seed", [(7.9, 2.5, 0), (6.2, 4.3, 0), (10.0, 1.8, 0),
                                              (7.9, 2.5, int(RNG.integers(1, 1000)))])
def test_M9_5_convergence_to_closed_form(wn_t, zeta_t, seed):
    """(6.2, 4.3) is the edge: near the 1/5 level, where the model LQR is barely stabilizing. Policy iteration needs
    a stabilizing initial policy (the paper's precondition), asserted first; beyond it (e.g. wn 5, zeta 5) the
    method does not apply."""
    model = lab_lqr.design2(P, WN1, ZETA1)
    Ac, Bc = lab_lqr.continuous_model2(M, wn_t, zeta_t)
    assert np.linalg.eigvals(Ac - Bc @ model["K"]).real.max() < 0
    res = []
    for dt in (0.01, 0.005, 0.0025):
        X, U, model, Kt_star, s_tol, u_tol = exact_probe_data2(wn_t, zeta_t, dt, seed)
        Kt, _ = ll.learn_chains(X, U, model["Q"], model["R"], dt, s_tol, u_tol, W=int(round(0.1 / dt)), max_cond=1e10)
        assert np.abs(Kt_star[~MASK2]).max() <= 1e-12 * np.abs(Kt_star).max()
        res.append(Kt)
    errs = [rel2(K, Kt_star) for K in res]
    rich = [rel2(2 * res[i + 1] - res[i], Kt_star) for i in range(2)]
    ratios = [errs[0] / errs[1], errs[1] / errs[2]]
    print(f"\n  wn {wn_t} zeta {zeta_t} seed {seed}: errors {['%.2e' % e for e in errs]}, "
          f"ratios {['%.3f' % r for r in ratios]}, Richardson {['%.1e' % r for r in rich]}")
    assert all(1.8 <= r <= 2.2 for r in ratios)
    assert rich[1] <= 1e-4 and 3.0 <= rich[0] / rich[1] <= 5.0


def test_M9_learn_chains_rejects_corrected_10_state():
    with pytest.raises(ValueError):
        ll.learn_chains(np.zeros((50, 10)), np.zeros((50, 3)), np.eye(10), np.eye(3), DT, np.ones(10), np.ones(3),
                        noise={})


# ---------- DM30: the flight ----------

def test_DM30_flight():
    assert SEQ_ATT2_STEPS[0] == (1.0, 0, 0.15) and SEQ_ATT2_STEPS[1:] == SEQ_LONG_STEPS[1:]
    assert duration("step_seq_lab_att2") == SEQ_LONG_END
    for t in RNG.uniform(0, SEQ_LONG_END, 200):
        want = np.zeros(3)
        for ts, ax, sz in SEQ_ATT2_STEPS:
            want[ax] += sz * (t >= ts)
        p, v, acc, _ = reference("step_seq_lab_att2", t)
        assert np.array_equal(p, want) and not v.any() and not acc.any()
    s_tol, _ = ll.tolerances(M)
    assert abs(0.15 / s_tol[0] - 0.75) <= 1e-12 and 0.15 / s_tol[0] > ll.X_MIN


# ---------- M10.8: whole-state learner on the 10-state model (DM36) ----------

@pytest.mark.parametrize("wn_t,zeta_t", [(7.9, 2.5), (6.2, 4.3)])
def test_M10_8_whole_state_convergence(wn_t, zeta_t):
    """The paper's whole-state Algorithm 1 (all quadratic monomials of the 10 states, 3 inputs) on exact data
    converges to the closed-form K~* at first order in dt."""
    errs = []
    for dt in (0.01, 0.005, 0.0025):
        X, U, model, Kt_star, s_tol, u_tol = exact_probe_data2(wn_t, zeta_t, dt, seed=0, T=32.0)
        Qs = model["Q"] * np.outer(s_tol, s_tol)
        Rs = model["R"] * np.outer(u_tol, u_tol)
        Kb, _, _ = a1.policy_iteration(X / s_tol, U / u_tol, Qs, Rs, int(round(0.1 / dt)), dt, 1e14)
        Kt = u_tol[:, None] * Kb / s_tol[None, :]
        errs.append(np.linalg.norm(Kt - Kt_star) / np.linalg.norm(Kt_star))
    ratios = [errs[0] / errs[1], errs[1] / errs[2]]
    print(f"\n  whole state wn {wn_t} zeta {zeta_t}: errors {['%.2e' % e for e in errs]}, ratios {['%.3f' % r for r in ratios]}")
    assert all(1.8 <= r <= 2.2 for r in ratios)
