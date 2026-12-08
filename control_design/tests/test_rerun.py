"""Offline requirements for step RR, rerun of steps 2 to 4 on the realistic profile (claude/REQUIREMENTS.md).

RR0.1: the plant starts at trim (rotor lag state at the hover rotor speed) instead of rotors at rest.
RR0.3: the offline switching analysis works on the model's state size (16 with lag states).
"""
from math import sqrt

import numpy as np
import pytest

import hardware
from plant import MotorLag

P = hardware.PROFILES["cf21_lighthouse"]


# ---------- RR0.1: start at trim ----------

@pytest.mark.parametrize("name", list(hardware.PROFILES))
def test_RR0_1_hover_speed_is_trim(name):
    p = hardware.PROFILES[name]
    w_h = hardware.hover_speed(p)
    assert w_h == pytest.approx(sqrt(p["mass"] * hardware.G / (4 * p["k_f"])), rel=1e-12)
    w, _ = hardware.allocator(p)(p["mass"] * hardware.G, 0.0, 0.0, 0.0)
    assert np.allclose(w, w_h, rtol=1e-9)


@pytest.mark.parametrize("tau", [0.03, 0.07, 0.1])
def test_RR0_1_motor_lag_starts_at_its_initial_state(tau):
    w_h = hardware.hover_speed(P)
    lag = MotorLag(tau, P["dt"], n=4, w0=w_h)
    for _ in range(200):
        assert np.allclose(lag.step(np.full(4, w_h)), w_h, rtol=1e-12)
    # a step from the initial state still reaches 63% at tau
    lag = MotorLag(tau, P["dt"], n=4, w0=w_h)
    out = np.array([lag.step(np.full(4, w_h + 100.0))[0] for _ in range(int(3 * tau / P["dt"]))])
    k = int(np.argmax(out >= w_h + 100 * (1 - np.exp(-1))))
    assert abs((k + 1) * P["dt"] - tau) <= P["dt"] * (1 + 1e-9)


def test_RR0_1_default_initial_state_is_rest():
    lag = MotorLag(0.07, P["dt"], n=4)
    assert np.array_equal(lag.w, np.zeros(4))


def test_RR0_1_zero_lag_ignores_initial_state():
    lag = MotorLag(0.0, P["dt"], n=4, w0=1234.0)
    w = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.array_equal(lag.step(w), w)


# ---------- RR0.3: 16-state analysis ----------

def synthetic_log(rng, n=300, dt=0.002):
    import switching as sw
    d = {"t": np.arange(n) * dt}
    for c in sw.STATE_COLS + sw.UA_COLS + sw.DU_COLS:
        d[c] = rng.standard_normal(n) * 0.1
    return d


@pytest.mark.parametrize("seed", range(5))
def test_RR0_3_states_include_lag_states_for_16_state_models(seed):
    import switching as sw
    d = synthetic_log(np.random.default_rng(seed))
    x16, du = sw.states(d, nx=16)
    x12, du12 = sw.states(d, nx=12)
    assert x16.shape[1] == 16 and x12.shape[1] == 12
    assert np.array_equal(x16[:, :12], x12) and np.array_equal(du, du12)
    assert np.array_equal(x16[:, 12:], np.stack([d[c] for c in sw.UA_COLS], 1))


@pytest.mark.parametrize("seed", range(5))
def test_RR0_3_cost_hand_check_16_state(seed):
    """Lag states carry zero Q weight, so J on 16 states equals J on the 12 physical states."""
    import switching as sw
    from design_lqr import Q_STATE, R, state_weight
    d = synthetic_log(np.random.default_rng(seed))
    t0, window = 0.1, 0.3
    w = (d["t"] >= t0) & (d["t"] < t0 + window)
    hand = 0.0
    for i in np.flatnonzero(w):
        x = np.array([d[c][i] for c in sw.STATE_COLS])
        u = np.array([d[c][i] for c in sw.DU_COLS])
        hand += (x @ Q_STATE @ x + u @ R @ u) * sw.DT
    assert sw.cost(d, t0, window, nx=16) == pytest.approx(hand, rel=1e-9)
    assert sw.cost(d, t0, window, nx=12) == pytest.approx(hand, rel=1e-9)
    assert state_weight(0.07).shape == (16, 16)


@pytest.mark.parametrize("seed", range(5))
def test_RR0_3_definition2_ratio_with_16_state_gain(seed):
    """u* = -K* x on the 16-state x: the ratio uses the full gain, lag columns included."""
    import switching as sw
    from design_lqr import R, TRUE_INERTIA, design
    rng = np.random.default_rng(seed)
    Ad, Bd, P_, K = design(TRUE_INERTIA, dt=P["dt"], mass=P["mass"], tau=P["motor_tau"])
    W = R + Bd.T @ P_ @ Bd
    x = rng.standard_normal((50, 16))
    du = rng.standard_normal((50, 4)) * 0.01
    eta2 = rng.uniform(0.1, 2.0, 50)
    r = sw.definition2_ratio(x, du, eta2, K, W)
    e = -x @ K.T - du
    assert np.allclose(r, np.sqrt(np.einsum("ti,ij,tj->t", e, W, e) / eta2), rtol=1e-12)
    # the lag columns matter: dropping them changes the answer
    r12 = sw.definition2_ratio(np.hstack([x[:, :12], np.zeros((50, 4))]), du, eta2, K, W)
    assert not np.allclose(r, r12)


# ---------- RR3.1: default gust per profile ----------

def test_RR3_1_default_gust_per_profile():
    """Ideal keeps the step 3 gust; realistic uses the re-sized one (3 x 3 grid at T/W 1.54, peak |x|_Q 3.04)."""
    assert hardware.PROFILES["ideal"]["gust"] == ((0.15, 0.0, 0.0), 0.05)
    assert hardware.PROFILES["cf21_lighthouse"]["gust"] == ((0.15, 0.0, 0.0), 0.1)
    import gusts
    force, dur = hardware.PROFILE["gust"]
    assert gusts.DEFAULT_FORCE == force and gusts.DEFAULT_DURATION == dur


# ---------- RR4.3: wrong-model 16-state LQR is stable ----------

RR_LEVELS = [1.25, 1.5, 2.0, 3.0, 5.0, 7.0]   # x10 unstable with the lag (rho 1.0005), see RR4.3
RR_TYPES = {"rollpitch": lambda k: (k, k, 1.0), "roll": lambda k: (k, 1.0, 1.0),
            "yaw": lambda k: (1.0, 1.0, k), "rollpitch_inv": lambda k: (1 / k, 1 / k, 1.0)}


@pytest.mark.parametrize("type_", RR_TYPES)
@pytest.mark.parametrize("k", RR_LEVELS)
def test_RR4_3_wrong_model_16_state_lqr_is_stable(type_, k):
    from design_lqr import design
    inertia = np.array(P["inertia"])
    Ad_t, Bd_t, _, _ = design(inertia, dt=P["dt"], mass=P["mass"], tau=P["motor_tau"])
    _, _, _, K_m = design(inertia / np.array(RR_TYPES[type_](k)), dt=P["dt"], mass=P["mass"], tau=P["motor_tau"])
    assert K_m.shape == (4, 16)
    assert np.abs(np.linalg.eigvals(Ad_t - Bd_t @ K_m)).max() < 1


def test_RR4_sweep_constants():
    """Trimmed sweep (DR6) and seeds (DR3) as approved."""
    import step4_sweep as sw
    assert sw.levels("cf21_lighthouse") == [1.0] + RR_LEVELS
    assert sw.levels("ideal") == [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 5.0, 7.0, 10.0]
    assert list(sw.CAL_SEEDS) == [0, 1, 2] and list(sw.HELDOUT_NOISE_SEEDS) == [10, 11, 12]
    assert sw.xi_file("ideal").endswith("step4_xi.json") and sw.xi_file("cf21_lighthouse").endswith("stepRR_xi.json")
    assert sw.prefix("ideal") == "step4_" and sw.prefix("cf21_lighthouse") == "rr4_"


@pytest.mark.parametrize("seed", range(3))
def test_RR4_4_true_lag_state_from_rotor_speeds(seed):
    """Option 2 u* needs the true lag state: actual [F, tau] from the lagged rotor speeds, minus trim."""
    import step4_sweep as sw
    rng = np.random.default_rng(seed)
    w = hardware.hover_speed(P) + rng.uniform(-200, 200, (20, 4))
    d = {f"wa{i + 1}": w[:, i] for i in range(4)}
    ua = sw.true_lag_states(d, P)
    M = hardware.mixer(P)
    expect = (P["k_f"] * w ** 2) @ M.T - np.array([P["mass"] * hardware.G, 0, 0, 0])
    assert np.allclose(ua, expect, rtol=1e-12, atol=1e-15)
    d0 = {f"wa{i + 1}": np.full(3, hardware.hover_speed(P)) for i in range(4)}
    assert np.allclose(sw.true_lag_states(d0, P), 0, atol=1e-12)
