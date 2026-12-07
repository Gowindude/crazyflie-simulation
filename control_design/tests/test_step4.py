"""Offline requirements for build step 4 (claude/REQUIREMENTS.md, R4.0 to R4.6). No Webots, runs in seconds.

The mismatch is injected in the model, not the plant: CF_MISMATCH="kx,ky,kz" means the true inertia is
k times what the controller's model believes, so K, Ad and Bd are designed from TRUE_INERTIA / k while
the plant (Webots proto, or Ad_true/Bd_true here) keeps the true inertia. The oracle is then simply
the LQR designed from the true inertia (K_true).
"""
import os
import subprocess
import sys

import numpy as np
import pytest

# Steps 1 to 4 were built on the 12-state ideal sim; these requirements are recorded against it (DH7).
# The 16-state monitor on the realistic profile is covered by test_lag.py.
pytestmark = pytest.mark.skipif(__import__("os").environ.get("CF_PROFILE") != "ideal", reason="set CF_PROFILE=ideal")

import design_lqr as dl
from design_lqr import Q, R, DT, TRUE_INERTIA, design, parse_mismatch
from mismatch import MismatchMonitor, QH, RH
from switching import (calibrate_xi, cost, definition2_ratio, switch_delay, switch_index,
                       xi_crit_series)

LEVELS = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 5.0, 7.0, 10.0]
TYPES = {
    "rollpitch": lambda k: (k, k, 1.0),
    "roll": lambda k: (k, 1.0, 1.0),
    "yaw": lambda k: (1.0, 1.0, k),
    "rollpitch_inv": lambda k: (1 / k, 1 / k, 1.0),  # model overestimates inertia
}
CASES = [(t, k) for t in TYPES for k in LEVELS[1:]]

Ad_true, Bd_true, P_true, K_true = design(TRUE_INERTIA)


def model(type_, k):
    return design(TRUE_INERTIA / np.array(TYPES[type_](k)))


def random_excursion(rng, size):
    x = rng.standard_normal(12) / QH
    return x * size / np.linalg.norm(QH * x)


def fly(K, Ad_m, Bd_m, x0, steps=2000, x_min=1.0):
    """True linear plant under controller K, monitor built on the model (Ad_m, Bd_m).
    Returns a log dict with the same columns the Webots log has."""
    mon = MismatchMonitor(x_min, Ad=Ad_m, Bd=Bd_m)
    x = x0.copy()
    rows, xs, dus = [], [], []
    for _ in range(steps):
        du = -K @ x
        rows.append(mon.update(x, du))
        xs.append(x.copy())
        dus.append(du)
        x = Ad_true @ x + Bd_true @ du
    rows = np.array(rows, dtype=float)
    d = {"t": np.arange(steps) * DT, "eta2": rows[:, 0], "den": rows[:, 1],
         "x_norm": rows[:, 2], "anchored": rows[:, 3]}
    for i, name in enumerate(["ex", "ey", "ez", "evx", "evy", "evz", "eroll", "epitch", "eyaw", "p", "q", "r"]):
        d[name] = np.array(xs)[:, i]
    for i, name in enumerate(["du_F", "du_tx", "du_ty", "du_tz"]):
        d[name] = np.array(dus)[:, i]
    return d, np.array(xs), np.array(dus)


def synthetic(eta2, den, x_norm, anchored):
    n = len(eta2)
    return {"t": np.arange(n) * DT, "eta2": np.asarray(eta2, float), "den": np.asarray(den, float),
            "x_norm": np.asarray(x_norm, float), "anchored": np.asarray(anchored, float)}


# ---------- R4.0: mismatch injection ----------

def test_R4_0c_parse_mismatch():
    assert np.array_equal(parse_mismatch(None), np.ones(3))
    assert np.array_equal(parse_mismatch(""), np.ones(3))
    assert np.array_equal(parse_mismatch("2,2,1"), np.array([2.0, 2.0, 1.0]))
    assert np.allclose(parse_mismatch(" 1.25 , 0.5 ,3 "), [1.25, 0.5, 3.0])


@pytest.mark.parametrize("spec", ["2,2", "2,2,1,1", "a,b,c", "2,0,1", "2,-1,1", "1,,1"])
def test_R4_0c_malformed_mismatch_raises(spec):
    with pytest.raises(ValueError):
        parse_mismatch(spec)


def test_R4_0b_no_mismatch_model_is_the_true_design():
    """With CF_MISMATCH unset the controller's K, Ad, Bd are the true design (so W1 can hold)."""
    if os.environ.get("CF_MISMATCH"):
        pytest.skip("CF_MISMATCH set in this environment")
    assert np.array_equal(dl.K, K_true)
    assert np.array_equal(dl.Ad, Ad_true) and np.array_equal(dl.Bd, Bd_true)


@pytest.mark.parametrize("spec", ["2,2,1", "1.25,1,1", "1,1,3", "0.5,0.5,1"])
def test_R4_0b_env_mismatch_changes_only_the_model(spec, tmp_path):
    """A fresh import with CF_MISMATCH set designs K from TRUE_INERTIA / k and leaves K_true alone."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = ("import numpy as np, design_lqr as d;"
            "np.save('K.npy', d.K); np.save('Kt.npy', d.K_true); np.save('Bd.npy', d.Bd)")
    tmp = str(tmp_path)
    env = dict(os.environ, CF_MISMATCH=spec, PYTHONPATH=here)
    subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env, check=True, capture_output=True)
    _, Bd_m, _, K_m = design(TRUE_INERTIA / parse_mismatch(spec))
    assert np.allclose(np.load(os.path.join(tmp, "K.npy")), K_m, rtol=1e-12, atol=0)
    assert np.allclose(np.load(os.path.join(tmp, "Bd.npy")), Bd_m, rtol=1e-12, atol=0)
    assert np.allclose(np.load(os.path.join(tmp, "Kt.npy")), K_true, rtol=1e-12, atol=0)
    assert not np.allclose(K_m, K_true)


@pytest.mark.parametrize("type_,k", CASES)
def test_R4_0d_mismatched_closed_loop_is_stable(type_, k):
    """Safety: the wrong-model LQR still stabilises the true linear plant at every level."""
    _, _, _, K_m = model(type_, k)
    assert np.abs(np.linalg.eigvals(Ad_true - Bd_true @ K_m)).max() < 1


@pytest.mark.parametrize("seed", range(5))
def test_R4_0e_mismatch_is_visible_to_the_monitor(seed):
    """Sanity link to R1.2: the model-side mismatch makes eta nonzero on the true plant."""
    rng = np.random.default_rng(seed)
    Ad_m, Bd_m, _, K_m = model("rollpitch", 2.0)
    d, _, _ = fly(K_m, Ad_m, Bd_m, random_excursion(rng, 4.0), steps=600)
    assert d["eta2"].max() > 1e-6 * d["den"].max()


# ---------- switch timing (used by R4.1 to R4.3) ----------

def test_switch_index_first_step_where_xi_exceeds_xi_crit():
    # xi_crit = sqrt(den/eta2) = 4, 2, 1, 0.5 on the anchored, above-x_min steps
    d = synthetic(eta2=[0, 1, 4, 16, 64], den=[16] * 5, x_norm=[2] * 5, anchored=[0, 1, 1, 1, 1])
    assert np.allclose(xi_crit_series(d)[1:], [4, 2, 1, 0.5])
    assert np.isinf(xi_crit_series(d)[0])
    assert switch_index(d, 0.4) is None
    assert switch_index(d, 0.75) == 4
    assert switch_index(d, 1.5) == 3
    assert switch_index(d, 3.0) == 2
    assert switch_index(d, 10.0) == 1


def test_switch_index_needs_anchor_and_x_min_guard():
    d = synthetic(eta2=[100] * 4, den=[1] * 4, x_norm=[2, 0.5, 2, 2], anchored=[0, 1, 1, 1])
    assert switch_index(d, 1.0) == 2          # step 0 not anchored, step 1 below x_min
    assert switch_index(d, 1.0, x_min=3.0) is None


def test_switch_index_at_equality_does_not_switch():
    d = synthetic(eta2=[4, 4], den=[16, 16], x_norm=[2, 2], anchored=[1, 1])  # xi_crit = 2
    assert switch_index(d, 2.0) is None
    assert switch_index(d, 2.0 + 1e-9) == 0


@pytest.mark.parametrize("seed", range(20))
def test_switch_index_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 300
    d = synthetic(eta2=rng.exponential(1, n), den=rng.exponential(5, n),
                  x_norm=rng.uniform(0, 3, n), anchored=rng.random(n) < 0.6)
    for xi in [0.3, 1.0, 3.0]:
        hits = [i for i in range(n) if d["anchored"][i] and d["x_norm"][i] > 1.0
                and d["eta2"][i] > 0 and xi > np.sqrt(d["den"][i] / d["eta2"][i])]
        assert switch_index(d, xi) == (hits[0] if hits else None)


def test_switch_delay_measured_from_the_same_excursion():
    # excursion 1 at steps 1..2 never switches, excursion 2 anchors at step 5 and switches at step 7
    d = synthetic(eta2=[0, 0, 0, 0, 0, 0, 0, 100, 0], den=[1] * 9, x_norm=[2] * 9,
                  anchored=[0, 1, 1, 0, 0, 1, 1, 1, 0])
    assert switch_delay(d, 1.0) == pytest.approx(2 * DT)
    assert switch_delay(d, 0.01) is None


# ---------- R4.2 / D3: calibrating xi from healthy runs ----------

def test_calibrate_xi_is_min_xi_crit_over_margin():
    a = synthetic(eta2=[1, 4], den=[16, 16], x_norm=[2, 2], anchored=[1, 1])   # min 2
    b = synthetic(eta2=[16], den=[16], x_norm=[2], anchored=[1])               # min 1
    assert calibrate_xi([a, b], margin=2.0) == pytest.approx(0.5)
    assert calibrate_xi([a], margin=4.0) == pytest.approx(0.5)


def test_calibrate_xi_ignores_runs_that_never_anchor_but_needs_one():
    never = synthetic(eta2=[0, 0], den=[1, 1], x_norm=[0.1, 0.1], anchored=[0, 0])
    a = synthetic(eta2=[1], den=[16], x_norm=[2], anchored=[1])
    assert calibrate_xi([never, a], margin=2.0) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        calibrate_xi([never], margin=2.0)


# ---------- R4.4: cost ----------

@pytest.mark.parametrize("seed", range(5))
def test_R4_4a_cost_matches_hand_computation(seed):
    rng = np.random.default_rng(seed)
    d, xs, dus = fly(K_true, Ad_true, Bd_true, random_excursion(rng, 3.0), steps=1000)
    t0, window = 0.5, 3.0
    hand = sum((x @ Q @ x + u @ R @ u) * DT for t, x, u in zip(d["t"], xs, dus) if t0 <= t < t0 + window)
    assert cost(d, t0, window) == pytest.approx(hand, rel=1e-9)


def test_R4_4b_cost_window_ignores_anchoring():
    rng = np.random.default_rng(0)
    d, _, _ = fly(K_true, Ad_true, Bd_true, random_excursion(rng, 3.0), steps=1000)
    other = dict(d, anchored=1 - d["anchored"])
    assert cost(d, 0.2) == cost(other, 0.2)
    assert cost(d, 0.2, 1.0) < cost(d, 0.2, 3.0)


# ---------- R4.5a: oracle is a valid u* stand-in ----------

@pytest.mark.parametrize("type_,k", CASES)
def test_R4_5a_oracle_cost_never_worse(type_, k):
    Ad_m, Bd_m, _, K_m = model(type_, k)
    for seed in range(20):
        x0 = random_excursion(np.random.default_rng(seed), 4.0)
        J_nominal = cost(fly(K_m, Ad_m, Bd_m, x0)[0], 0.0, 1e9)
        J_oracle = cost(fly(K_true, Ad_true, Bd_true, x0)[0], 0.0, 1e9)
        assert J_oracle <= J_nominal * (1 + 1e-9)
        # infinite-horizon optimum: J_oracle equals x0' P_true x0 up to the discrete-sum convention
        assert J_oracle == pytest.approx(x0 @ P_true @ x0 * DT, rel=1e-3)


# ---------- R4.6a: Theorem 1 in our discrete, weighted form (D6) ----------

W = R + Bd_true.T @ P_true @ Bd_true


@pytest.mark.parametrize("seed", range(10))
def test_R4_6a_discrete_value_identity(seed):
    """V(x+) - V(x) = -|x|_Q^2 - |u|_R^2 + |u - u*|_W^2 for any u on the true plant (the step D6 relies on)."""
    rng = np.random.default_rng(seed)
    x = random_excursion(rng, 4.0)
    u = rng.standard_normal(4) / RH
    u_star = -K_true @ x
    x_next = Ad_true @ x + Bd_true @ u
    lhs = x_next @ P_true @ x_next - x @ P_true @ x
    rhs = -x @ Q @ x - u @ R @ u + (u - u_star) @ W @ (u - u_star)
    assert lhs == pytest.approx(rhs, rel=1e-8, abs=1e-8 * abs(x @ P_true @ x))


@pytest.mark.parametrize("type_,k", CASES)
def test_R4_6a_value_decreases_while_definition2_and_eq17_hold(type_, k):
    Ad_m, Bd_m, _, K_m = model(type_, k)
    covered = 0
    for seed in range(20):
        d, xs, dus = fly(K_m, Ad_m, Bd_m, random_excursion(np.random.default_rng(seed), 4.0), steps=600)
        ratio = definition2_ratio(xs, dus, d["eta2"], K_true, W)
        V = np.einsum("ti,ij,tj->t", xs, P_true, xs)
        for xi in [0.05, 0.2, 1.0, 5.0]:
            holds = ((d["anchored"][:-1] > 0) & (ratio[:-1] <= xi)
                     & (xi ** 2 * d["eta2"][:-1] <= d["den"][:-1]))
            covered += holds.sum()
            dV = V[1:] - V[:-1]
            assert np.all(dV[holds] <= 1e-9 * V[:-1][holds])
    assert covered > 0, "conditions never held together, test is vacuous"
