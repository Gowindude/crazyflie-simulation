"""Offline requirements for build step 5, Algorithm 1 (claude/REQUIREMENTS.md S5.1 to S5.4, S5.10, S5.12).

Algorithm 1 is off-policy integral RL policy iteration, ported from adaptive-switching-control. From data
of the true plant flown under the behavior policy u = -K x + probe, it learns the augmentation
u~ = -K~ x whose fixed point is the augmented Riccati solution on the true closed loop (A_t - B_t K, Q, R).
Here the "true plant" is the realistic 16-state linear model (ZOH, 2 ms) with a model-side inertia
mismatch, so the reference K~ is known exactly (discrete Riccati; the learner is the paper's
continuous-time regression on samples, so agreement is to O(dt), deviation #19).
"""
import numpy as np
import pytest
from scipy.linalg import solve_continuous_are, solve_discrete_are, solve_discrete_lyapunov

import hardware

pytestmark = pytest.mark.skipif(hardware.PROFILE_NAME != "cf21_lighthouse", reason="realistic profile only")

import algorithm1 as a1
from design_lqr import DT, R, TAU, TRUE_INERTIA, Q, continuous_model, design

LEVELS = [1.0, 3.0, 5.0, 7.0]


def models(k):
    """(true plant Ad, Bd), model gain K for model-side roll/pitch mismatch k (model believes I / k)."""
    At, Bt, _, _ = design(TRUE_INERTIA)
    K = design(TRUE_INERTIA / np.array([k, k, 1.0]))[3]
    return At, Bt, K


def reference(K):
    """The paper's continuous fixed point: K~, P~ from the Riccati equation of the true continuous closed
    loop (A_c - B_c K, B_c, Q, R), K the model's gain (held between samples on the real drone)."""
    Ac, Bc = continuous_model(TRUE_INERTIA, tau=TAU)
    Pc = solve_continuous_are(Ac - Bc @ K, Bc, Q, R)
    return np.linalg.solve(R, Bc.T @ Pc), Pc


def fly(At, Bt, K, T, seed, x0=None, amp=a1.PROBE_AMP, freqs=None, dt=DT):
    """Behavior policy on the linear true plant. Returns states X (N, 16) and behavior augmentations U (N, 4)."""
    probe = a1.Probe(seed=seed, amp=amp, freqs=freqs)
    if x0 is None:
        x0 = np.zeros(16)
        x0[0], x0[1] = -0.1, -0.1
    n = int(round(T / dt))
    X, U = np.zeros((n, 16)), np.zeros((n, 4))
    x = x0.copy()
    for i in range(n):
        u_t = probe(i * dt)
        X[i], U[i] = x, u_t
        x = At @ x + Bt @ (-K @ x + u_t)
    return X, U


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


# ---------- S5.1: converges to the closed form ----------
# On 2 ms samples the learner (continuous-time regression) differs from the continuous fixed point by O(dt):
# up to about 10% in the roll/pitch gains at I/5, where the wrong model's gains are aggressive. That gain
# error costs nothing measurable (S5.4: composite cost within 0.1% of the closed form). So convergence is
# checked on finely sampled data, and the O(dt) trend separately.

FINE_DT = 1e-4


@pytest.mark.parametrize("k", LEVELS)
@pytest.mark.parametrize("seed", range(5))
def test_S5_1_per_chain_learner_matches_closed_form(k, seed):
    _, _, K = models(k)
    At, Bt, _, _ = design(TRUE_INERTIA, dt=FINE_DT)
    Kt_ref, P_ref = reference(K)
    X, U = fly(At, Bt, K, a1.T_PE, seed, dt=FINE_DT)
    res = a1.learn_chains(X, U, W=int(round(a1.WINDOW * DT / FINE_DT)), dt=FINE_DT)
    for name, (idx, inp) in a1.CHAINS.items():
        r = res[name]
        assert rel(r["K"], Kt_ref[inp, idx]) < 0.02, (name, rel(r["K"], Kt_ref[inp, idx]))
        assert rel(r["P"], P_ref[np.ix_(idx, idx)]) < 0.02, (name, rel(r["P"], P_ref[np.ix_(idx, idx)]))


@pytest.mark.parametrize("k", [3.0, 5.0])
def test_S5_1_error_is_order_dt(k):
    """Gain error to the continuous fixed point shrinks in proportion to the sample time."""
    _, _, K = models(k)
    Kt_ref, _ = reference(K)
    err = []
    for dt in [2e-3, 5e-4]:
        At, Bt, _, _ = design(TRUE_INERTIA, dt=dt)
        X, U = fly(At, Bt, K, a1.T_PE, 0, dt=dt)
        res = a1.learn_chains(X, U, W=int(round(a1.WINDOW * DT / dt)), dt=dt)
        err.append(max(rel(res[n]["K"], Kt_ref[inp, idx]) for n, (idx, inp) in a1.CHAINS.items()))
    print(f"\n  I/{k:g}: worst chain gain error {100 * err[0]:.2f}% at 2 ms, {100 * err[1]:.2f}% at 0.5 ms")
    assert err[1] < err[0] / 3


def test_S5_1_chains_cover_the_state_once():
    idx = sorted(i for idx, _ in a1.CHAINS.values() for i in idx)
    assert idx == list(range(16))
    assert sorted(inp for _, inp in a1.CHAINS.values()) == [0, 1, 2, 3]


def test_S5_1_model_gain_is_block_diagonal_per_chain():
    """Per-chain learning relies on the model being decoupled: K has no cross-chain entries."""
    _, _, K = models(5.0)
    for name, (idx, inp) in a1.CHAINS.items():
        other = [i for i in range(16) if i not in idx]
        assert np.abs(K[inp, other]).max() < 1e-9 * np.abs(K[inp, idx]).max(), name


# ---------- S5.2: persistent excitation ----------

def test_S5_2_zero_probe_raises():
    At, Bt, K = models(3.0)
    X, U = fly(At, Bt, K, a1.T_PE, 0, amp=0.0)
    with pytest.raises(a1.NotExcited):
        a1.learn_chains(X, U, W=a1.WINDOW)


def test_S5_2_single_frequency_from_rest_raises():
    At, Bt, K = models(3.0)
    X, U = fly(At, Bt, K, 20.0, 0, x0=np.zeros(16), freqs=[2.3])
    with pytest.raises(a1.NotExcited):
        a1.learn_chains(X, U, W=a1.WINDOW)


# ---------- S5.3: window length and data length ----------

@pytest.mark.parametrize("W", [5, 10, 20])
def test_S5_3_window_length(W):
    """At the real 2 ms rate: the composite's cost is within 1% of the closed form for each window length."""
    At, Bt, K = models(5.0)
    Kt_ref, _ = reference(K)
    X, U = fly(At, Bt, K, a1.T_PE, 1)
    Kt = a1.assemble(a1.learn_chains(X, U, W=W))
    xs = scored_steps()
    assert J(At, Bt, K + Kt, xs) == pytest.approx(J(At, Bt, K + Kt_ref, xs), rel=0.01)


def test_S5_3_report_shortest_T_PE():
    At, Bt, K = models(5.0)
    Kt_ref, _ = reference(K)
    xs = scored_steps()
    J_ref = J(At, Bt, K + Kt_ref, xs)
    print()
    for T in [0.5, 1.0, 2.0, 3.0, 4.0]:
        X, U = fly(At, Bt, K, T, 1)
        try:
            Kt = a1.assemble(a1.learn_chains(X, U, W=a1.WINDOW))
            tilt = np.degrees(np.abs(X[:, 6:8]).max())
            print(f"  T_PE {T:3.1f} s: composite cost / closed form {J(At, Bt, K + Kt, xs) / J_ref:.4f}, "
                  f"max tilt {tilt:.1f} deg, max |z| {100 * np.abs(X[:, 2]).max():.2f} cm")
        except a1.NotExcited as e:
            print(f"  T_PE {T:3.1f} s: not excited ({e})")


# ---------- S5.4: the composite on the true plant ----------

def J(At, Bt, Kc, xs):
    Acl = At - Bt @ Kc
    if np.abs(np.linalg.eigvals(Acl)).max() >= 1:
        return np.inf
    P = solve_discrete_lyapunov(Acl.T, Q + Kc.T @ R @ Kc)
    return sum(x @ P @ x for x in xs)


def scored_steps():
    xs = []
    for i in [0, 1]:
        x = np.zeros(16)
        x[i] = -0.1
        xs.append(x)
    return xs


@pytest.mark.parametrize("k", LEVELS)
def test_S5_4_composite_cost_matches_closed_form(k):
    At, Bt, K = models(k)
    Kt_ref, _ = reference(K)
    X, U = fly(At, Bt, K, a1.T_PE, 2)
    Kt = a1.assemble(a1.learn_chains(X, U, W=a1.WINDOW))
    xs = scored_steps()
    J_learned, J_closed = J(At, Bt, K + Kt, xs), J(At, Bt, K + Kt_ref, xs)
    Pt = solve_discrete_are(At, Bt, Q, R)
    J_star = J(At, Bt, np.linalg.solve(R + Bt.T @ Pt @ Bt, Bt.T @ Pt @ At), xs)
    print(f"\n  I/{k:g}: model {J(At, Bt, K, xs) / J_star:.4f}, composite learned {J_learned / J_star:.4f}, "
          f"closed form {J_closed / J_star:.4f}")
    assert J_learned == pytest.approx(J_closed, rel=0.01)


# ---------- S5.10: safety fallback ----------

def test_S5_10_fallback_trips_on_tilt_and_state_and_latches():
    s = a1.SafetyFallback()
    assert not s.check(np.radians([10, -10, 3]), 5.0)
    assert s.check(np.radians([31, 0, 0]), 1.0)
    assert s.check(np.radians([0, 0, 0]), 0.1)          # latched
    s = a1.SafetyFallback()
    assert not s.check(np.radians([0, 29.9, 0]), 9.99)
    assert s.check(np.radians([0, -30.1, 0]), 0.0)
    s = a1.SafetyFallback()
    assert s.check(np.zeros(3), 10.01)


@pytest.mark.parametrize("seed", range(5))
def test_S5_10_fallback_random_inside_never_trips(seed):
    rng = np.random.default_rng(seed)
    s = a1.SafetyFallback()
    for _ in range(1000):
        att = np.radians(rng.uniform(-29.9, 29.9, 3))
        assert not s.check(att, rng.uniform(0, 9.99))


# ---------- S5.12: decoupling ablation (offline part) ----------

def test_S5_12_full_state_learner_agrees_with_per_chain_on_decoupled_mismatch():
    At, Bt, K = models(5.0)
    X, U = fly(At, Bt, K, a1.T_PE_FULL, 3)
    Kt_chain = a1.assemble(a1.learn_chains(X, U, W=a1.WINDOW))
    Kt_full = a1.learn_full(X, U, W=a1.WINDOW_FULL)["K"]
    xs = scored_steps()
    assert J(At, Bt, K + Kt_full, xs) == pytest.approx(J(At, Bt, K + Kt_chain, xs), rel=0.02)


def test_S5_12_report_off_diagonal_coupling():
    """Off-diagonal inertia x10 in the plant: the per-chain learner cannot represent the coupling."""
    from scipy.linalg import expm
    from design_lqr import A as A12, TAU, m
    off = 10 * np.array([[0, 0.83e-6, 0.72e-6], [0.83e-6, 0, 1.80e-6], [0.72e-6, 1.80e-6, 0]])
    B12 = np.zeros((12, 4))
    B12[5, 0] = 1 / m
    B12[9:12, 1:4] = np.linalg.inv(np.diag(TRUE_INERTIA) + off)
    Ac = np.zeros((16, 16))
    Ac[:12, :12], Ac[:12, 12:], Ac[12:, 12:] = A12, B12, -np.eye(4) / TAU
    Bc = np.zeros((16, 4))
    Bc[12:] = np.eye(4) / TAU
    Md = expm(np.block([[Ac, Bc], [np.zeros((4, 20))]]) * DT)
    At, Bt = Md[:16, :16], Md[:16, 16:]
    K = design(TRUE_INERTIA)[3]
    X, U = fly(At, Bt, K, a1.T_PE_FULL, 4)
    Kt_chain = a1.assemble(a1.learn_chains(X, U, W=a1.WINDOW))
    Kt_full = a1.learn_full(X, U, W=a1.WINDOW_FULL)["K"]
    Acl = At - Bt @ K
    Pa = solve_discrete_are(Acl, Bt, Q, R)
    Kt_ref = np.linalg.solve(R + Bt.T @ Pa @ Bt, Bt.T @ Pa @ Acl)   # discrete form; this plant has no continuous helper
    xs = scored_steps()
    Pt = solve_discrete_are(At, Bt, Q, R)
    Js = J(At, Bt, np.linalg.solve(R + Bt.T @ Pt @ Bt, Bt.T @ Pt @ At), xs)
    print(f"\n  off-diagonal x10: model {J(At, Bt, K, xs) / Js:.4f}, per-chain composite "
          f"{J(At, Bt, K + Kt_chain, xs) / Js:.4f}, full-state composite {J(At, Bt, K + Kt_full, xs) / Js:.4f}, "
          f"closed form {J(At, Bt, K + Kt_ref, xs) / Js:.4f}")
