"""Step M addendum offline tests (claude/REQUIREMENTS.md M6.1, M6.4 to M6.9): the 0.2 m retune and Algorithm 1 on
the lab profile. Each test compares against an independently derived quantity (closed form, identity, hand
value), so a failure means a math error.

    python -m pytest control_design/tests/test_step_m_learn.py
"""
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy.linalg import solve_continuous_are

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import algorithm1 as a1
import hardware
import lab_learning as ll
import lab_lqr
from lab_link import sent_command, to_cflib, UINT16_MAX
from learning import MODEL, PROBE, COMPOSITE, FALLBACK

P = hardware.PROFILES["cf21_vicon"]
M = P["mass"]
G = 9.81
CHAIN_MASK = np.zeros((3, 8), bool)
for _idx, _inp in ll.CHAINS.values():
    CHAIN_MASK[_inp, _idx] = True
RNG = np.random.default_rng(20261219)


# ---------- M6.1: the retune ----------

def test_M6_1_weights_exact():
    m = lab_lqr.design(P, 0.108, pos_tol=0.2)
    want = np.diag([1 / 0.2 ** 2] * 3 + [1 / 0.5 ** 2] * 3 + [1 / 0.17 ** 2] * 2)
    assert np.array_equal(m["Q"], want)
    assert lab_lqr.POS_TOL == 0.2 or os.environ.get("CF_LAB_POS_TOL")   # the default is the retune (DM8)


@pytest.mark.parametrize("tau,pos_tol", [(0.108, 0.2), (0.108, 0.1), (0.328, 0.2), (0.869, 0.2),
                                         (float(RNG.uniform(0.05, 1.0)), float(RNG.uniform(0.05, 0.5)))])
def test_M6_1_dare_residual_and_decoupling(tau, pos_tol):
    """K solves the DARE, and because the model is three decoupled chains with diagonal Q and R, K has no
    entries across chains (math, not tuning)."""
    m = lab_lqr.design(P, tau, pos_tol=pos_tol)
    A, B, Pm, Q, R, K = m["Ad"], m["Bd"], m["P"], m["Q"], m["R"], m["K"]
    res = A.T @ Pm @ A - Pm - A.T @ Pm @ B @ np.linalg.solve(R + B.T @ Pm @ B, B.T @ Pm @ A) + Q
    assert np.abs(res).max() <= 1e-10 * np.abs(Pm).max()
    assert np.abs(K[~CHAIN_MASK]).max() <= 1e-12
    assert np.abs(K[CHAIN_MASK]).min() > 1e-3


def test_M6_1_guard_is_ten_cm():
    """x_min = 0.5 at 0.2 m is the same physical guard as 1.0 at 0.1 m: a pure 0.1 m position error has
    ||x||_Q = 0.5 exactly (DM9)."""
    Q = lab_lqr.design(P, 0.108, pos_tol=0.2)["Q"]
    for axis in range(3):
        x = np.zeros(8); x[axis] = 0.1
        assert np.sqrt(x @ Q @ x) == pytest.approx(ll.X_MIN, rel=1e-15)
    Q1 = lab_lqr.design(P, 0.108, pos_tol=0.1)["Q"]
    x = np.zeros(8); x[0] = 0.1
    assert np.sqrt(x @ Q1 @ x) == pytest.approx(1.0, rel=1e-15)


def test_M6_1_step_l_gain_reproduced():
    """pos_tol=0.1 gives bit for bit the gain the step L code path computed (environment variable 0.1, no
    argument), run in a separate interpreter."""
    code = ("import sys; sys.path.insert(0, r'%s'); import hardware, lab_lqr; "
            "print(repr(lab_lqr.design(hardware.PROFILES['cf21_vicon'], 0.108)['K'].tolist()))"
            % os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ, CF_LAB_POS_TOL="0.1", CF_PROFILE="cf21_vicon")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    K_env = np.array(eval(out.stdout.strip().splitlines()[-1]))
    assert np.array_equal(K_env, lab_lqr.design(P, 0.108, pos_tol=0.1)["K"])


# ---------- M6.4: convergence to the paper's closed form ----------

def exact_probe_data(tau, dt, seed, T=16.0):
    """Noise-free linear 8-state plant at the true tau, behavior u = -K x + probe, sampled at dt (exact ZOH)."""
    model = lab_lqr.design(P, 0.108)
    Ac, Bc = lab_lqr.continuous_model(M, tau)
    Ad, Bd = lab_lqr.zoh(Ac, Bc, dt)
    s_tol, u_tol = ll.tolerances(M)
    probe = a1.Probe(seed=seed, amp=ll.AMP, input_tol=u_tol)
    n = int(round(T / dt))
    x = np.zeros(8)
    X, U = np.zeros((n, 8)), np.zeros((n, 3))
    for k in range(n):
        ub = probe(k * dt)
        X[k], U[k] = x, ub
        x = Ad @ x + Bd @ (-model["K"] @ x + ub)
    Pc = solve_continuous_are(Ac - Bc @ model["K"], Bc, model["Q"], model["R"])
    Kt_star = np.linalg.solve(model["R"], Bc.T @ Pc)        # the paper's fixed point (CARE of the true loop)
    return X, U, model, Kt_star, s_tol, u_tol


def learned_gains(tau, dt, seed):
    X, U, model, Kt_star, s_tol, u_tol = exact_probe_data(tau, dt, seed)
    Kt, _ = ll.learn_chains(X, U, model["Q"], model["R"], dt, s_tol, u_tol, W=int(round(0.1 / dt)), max_cond=1e8)
    assert np.abs(Kt_star[~CHAIN_MASK]).max() <= 1e-12     # the closed form is block-decoupled too
    return Kt, Kt_star


def rel(K, K_star):
    return np.linalg.norm((K - K_star)[CHAIN_MASK]) / np.linalg.norm(K_star[CHAIN_MASK])


@pytest.mark.parametrize("tau,seed", [(0.328, 0), (0.524, 0), (0.869, 0), (0.328, int(RNG.integers(1, 1000)))])
def test_M6_4_first_order_convergence(tau, seed):
    """Per-chain Algorithm 1 (trapezoidal sums, 0.1 s windows) on exact data converges to the paper's closed
    form at first order in dt: the error halves with each halving of the sample step, and the Richardson
    extrapolation 2 K(dt/2) - K(dt) removes it (what is left shrinks 4x per halving). At the graded levels
    (1/3, 1/5) the raw error at the 10 ms control rate is within 1%."""
    dts = (0.01, 0.005, 0.0025)
    res = [learned_gains(tau, dt, seed) for dt in dts]
    K_star = res[0][1]
    errs = [rel(K, K_star) for K, _ in res]
    rich = [rel(2 * res[i + 1][0] - res[i][0], K_star) for i in range(2)]
    ratios = [errs[0] / errs[1], errs[1] / errs[2]]
    print(f"\n  tau {tau} seed {seed}: errors {['%.2e' % e for e in errs]}, ratios {['%.3f' % r for r in ratios]}, "
          f"Richardson {['%.1e' % r for r in rich]}")
    assert all(1.8 <= r <= 2.2 for r in ratios)
    assert rich[1] <= 1e-4 and 3.0 <= rich[0] / rich[1] <= 5.0
    if tau < 0.6:
        assert errs[0] <= 0.01


# ---------- M6.5: the module is the M5.1 math ----------

@pytest.mark.parametrize("level,seed", [(1 / 3, 0), (1 / 5, 3), (1 / 3, int(RNG.integers(5, 1000)))])
def test_M6_5_module_equals_m5_learn(level, seed):
    import test_step_m as m5
    s = m5.m5_setup(m5.LEVELS[level][0])
    X, U = m5.m5_fly(s, seed)
    s_tol, u_tol = ll.tolerances(M)
    Kt, _ = ll.learn_chains(X, U, s["Q"], s["R"], m5.DT, s_tol, u_tol)
    ref = m5.m5_learn(X, U, s)
    assert np.allclose(Kt, ref, rtol=1e-12, atol=0)


# ---------- M6.6: probe ----------

@pytest.mark.parametrize("seed", [0, 1, int(RNG.integers(2, 10 ** 6))])
def test_M6_6_probe_closed_form_and_bound(seed):
    _, u_tol = ll.tolerances(M)
    pr = a1.Probe(seed=seed, amp=ll.AMP, input_tol=u_tol)
    phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, (3, len(a1.FREQS)))
    freqs = np.array(a1.FREQS)[None, :] * (1 + a1.CHANNEL_SPREAD * np.arange(3))[:, None]
    ts = np.concatenate([[0.0, ll.T_PE], RNG.uniform(0, 100, 200)])
    for t in ts:
        want = ll.AMP * u_tol * np.sin(freqs * t + phase).sum(1)
        assert np.allclose(pr(t), want, rtol=0, atol=1e-15 * u_tol.max())
    big = np.array([pr(t) for t in RNG.uniform(0, 1000, 5000)])
    assert (np.abs(big) <= 6 * ll.AMP * u_tol + 1e-15).all()
    assert np.array_equal(pr(1.234), a1.Probe(seed=seed, amp=ll.AMP, input_tol=u_tol)(1.234))
    assert not np.array_equal(pr(1.234), a1.Probe(seed=seed + 1, amp=ll.AMP, input_tol=u_tol)(1.234))


# ---------- M6.7: clamp-aware bookkeeping ----------

def lab_learner(seed=0):
    return ll.make_learner("always", None, lab_lqr.design(P, 0.108), seed=seed)


def test_M6_7_applied_replaces_recorded_input():
    L = lab_learner()
    ctrl = lab_lqr.design(P, 0.108)
    att = np.zeros(3)
    x = RNG.normal(0, 0.01, 8)
    du_m = -ctrl["K"] @ x
    L.applied(np.ones(3))                                  # nothing recorded yet: no effect
    assert L._U == [] and L.phase == MODEL
    du = L.step(0.0, x, du_m, 0.0, 1.0, 0.1, False, att)   # not anchored: stays MODEL
    assert du is du_m
    for k in range(5):
        x = RNG.normal(0, 0.01, 8)
        du_m = -ctrl["K"] @ x
        du = L.step(0.01 * (k + 1), x, du_m, 0.0, 1.0, 0.6, True, att)
        assert L.phase == PROBE
        assert np.array_equal(L._U[-1], L.probe(0.01 * (k + 1) - L.t_switch))   # before applied(): the probe
        u_sent = du + RNG.normal(0, 1e-3, 3)                   # as if clamped / quantised
        L.applied(u_sent)
        assert np.array_equal(L._U[-1], u_sent - du_m)
        before = [u.copy() for u in L._U]
        L.applied(u_sent * 2)                                  # a second call has no recorded step to fix
        assert all(np.array_equal(a, b) for a, b in zip(before, L._U))


def test_M6_7_no_effect_after_probing():
    L = lab_learner(seed=1)
    ctrl = lab_lqr.design(P, 0.108)
    _, u_tol = ll.tolerances(M)
    # drive the probe phase on the exact linear plant at 1/3 so the regression is well posed
    Ac, Bc = lab_lqr.continuous_model(M, 0.328)
    Ad, Bd = lab_lqr.zoh(Ac, Bc, ctrl["dt"])
    x = np.zeros(8); x[0] = 0.15
    t = 0.0
    while L.phase in (MODEL, PROBE):
        du_m = -ctrl["K"] @ x
        du = L.step(t, x, du_m, 0.0, 1.0, max(0.6, np.sqrt(x @ ctrl["Q"] @ x)), True, np.zeros(3))
        L.applied(du)
        x = Ad @ x + Bd @ du
        t += ctrl["dt"]
    assert L.phase == COMPOSITE
    n = len(L._U)
    assert n == int(round(ll.T_PE / ctrl["dt"]))
    assert L.data_spent == pytest.approx(ll.T_PE, abs=1e-9)
    du_m = -ctrl["K"] @ x
    du = L.step(t, x, du_m, 0.0, 1.0, 0.1, False, np.zeros(3))
    assert np.array_equal(du, du_m - L.K_tilde @ x)       # composite law exactly
    L.applied(du + 1.0)
    assert len(L._U) == n


@pytest.mark.parametrize("phi,theta,T", [(0.0, 0.0, M * G), (0.1, -0.05, 1.1 * M * G),
                                         tuple(RNG.uniform(-0.17, 0.17, 2)) + (float(RNG.uniform(0.2, 1.8) * M * G),),
                                         (np.radians(10.0), -np.radians(10.0), M * G)])
def test_M6_7_sent_command_inverts_to_cflib(phi, theta, T):
    cmd = to_cflib(phi, theta, T, P)
    assert not cmd[4]
    ph, th, Ts = sent_command(cmd, P)
    assert ph == pytest.approx(phi, abs=1e-12) and th == pytest.approx(theta, abs=1e-12)
    assert abs(Ts - T) <= 0.5 * 4 * P["thrust_cap"] / UINT16_MAX + 1e-15


@pytest.mark.parametrize("phi,theta", [(0.3, 0.0), (0.0, -0.4), (-0.2, 0.25)])
def test_M6_7_sent_command_reports_the_clamp(phi, theta):
    cmd = to_cflib(phi, theta, M * G, P)
    assert cmd[4]
    ph, th, _ = sent_command(cmd, P)
    c = np.radians(P["lab"]["angle_clamp"])
    assert ph == pytest.approx(np.clip(phi, -c, c), abs=1e-12)
    assert th == pytest.approx(np.clip(theta, -c, c), abs=1e-12)


# ---------- M6.8: fallback thresholds ----------

def test_M6_8_fallback_boundaries():
    f = a1.SafetyFallback(tilt_max=ll.TILT_MAX, x_max=ll.XQ_MAX)
    assert not f.check((ll.TILT_MAX, 0.0, 0.0), 0.0)
    assert not f.check((0.0, -ll.TILT_MAX, 0.0), ll.XQ_MAX)
    assert f.check((np.nextafter(ll.TILT_MAX, 1.0), 0.0, 0.0), 0.0)
    assert f.check((0.0, 0.0, 0.0), 0.0)                   # latches
    g = a1.SafetyFallback(tilt_max=ll.TILT_MAX, x_max=ll.XQ_MAX)
    assert g.check((0.0, 0.0, 3.0), np.nextafter(ll.XQ_MAX, np.inf))   # yaw is not checked, ||x||_Q is
    assert ll.TILT_MAX == np.radians(15.0) and ll.XQ_MAX == 5.0


def test_M6_8_learner_uses_lab_fallback():
    L = lab_learner()
    x = np.zeros(8)
    L.step(0.0, x, np.zeros(3), 0.0, 1.0, 0.6, True, np.zeros(3))
    assert L.phase == PROBE
    du_m = np.array([0.01, 0.02, 0.03])
    assert L.step(0.01, x, du_m, 0.0, 1.0, 0.6, True, np.array([np.radians(15.5), 0, 0])) is du_m
    assert L.phase == FALLBACK and L.fell_back == "safety"


# ---------- M6.9: defaults unchanged ----------

def test_M6_9_default_probe_is_the_four_channel_one():
    p = a1.Probe(seed=3)
    rng = np.random.default_rng(3)
    phase = rng.uniform(0, 2 * np.pi, (4, len(a1.FREQS)))
    assert np.array_equal(p.phase, phase)
    assert np.array_equal(p.scale, a1.PROBE_AMP * a1.INPUT_TOL)
    assert p.freqs.shape == (4, len(a1.FREQS))


def test_M6_9_off_mode_is_identity():
    L = ll.make_learner("off", None, lab_lqr.design(P, 0.108))
    du_m = np.array([1.0, 2.0, 3.0])
    for k in range(10):
        assert L.step(0.01 * k, np.ones(8), du_m, 1.0, 0.0, 10.0, True, np.zeros(3)) is du_m


# ---------- DM13: the flight ----------

def test_DM13_step_seq_lab_reference():
    from trajectories import reference, duration, SEQ_LAB_STEPS, SEQ_LAB_END, SEQ_LAB_SCORE
    assert duration("step_seq_lab") == SEQ_LAB_END == 30.0
    want = {0.99: (0, 0), 1.0: (0.1, 0), 17.99: (0.1, 0), 18.0: (0.0, 0), 21.0: (0.0, 0.1), 24.0: (0.0, 0.0),
            27.0: (0.1, 0.0), 29.99: (0.1, 0.0)}
    for t, (x, y) in want.items():
        p, v, a, _ = reference("step_seq_lab", t)
        assert np.allclose(p, [x, y, 0], atol=1e-15) and not v.any() and not a.any()
    # probing (16 s from the first anchored step just after 1 s) ends before the first scored step
    assert SEQ_LAB_STEPS[0][0] + ll.T_PE < SEQ_LAB_STEPS[1][0]
    assert all(b[0] - a[0] >= SEQ_LAB_SCORE for a, b in zip(SEQ_LAB_STEPS[1:], SEQ_LAB_STEPS[2:]))
    assert SEQ_LAB_END - SEQ_LAB_STEPS[-1][0] >= SEQ_LAB_SCORE
