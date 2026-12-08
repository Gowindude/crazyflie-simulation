"""Offline requirements for build step 5, the in-flight sequence (claude/REQUIREMENTS.md S5.0, S5.5, S5.6,
S5.9, S5.10 offline analogs). learning.Learner is what the Webots controller calls every step:

    model -Kx  --(Eq. 40 fires, mode "switch"; or first anchor, mode "always")-->  probe for T_PE
    --> Algorithm 1 per chain --> composite -(K + K~)x;   safety trip or no excitation --> back to -Kx

Here the plant is the realistic 16-state linear model with a model-side mismatch, the monitor is the real
MismatchMonitor on the model, and the lag states are known exactly (the model's lag rows equal the plant's).
"""
import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

import hardware

pytestmark = pytest.mark.skipif(hardware.PROFILE_NAME != "cf21_lighthouse", reason="realistic profile only")

import algorithm1 as a1
from design_lqr import DT, Q, R, TRUE_INERTIA, design
from learning import COMPOSITE, FALLBACK, MODEL, PROBE, Learner
from mismatch import MismatchMonitor
from switching import switch_index

XI = 1.2      # about what RR2 predicts for the realistic step-calibrated xi


def fly(k, mode, steps=((0.0, 0, 0.1),), T=12.0, xi=XI, seed=0, amp=a1.PROBE_AMP, kill_at=None):
    """Linear plant flown by the controller + monitor + Learner. steps: (time, axis, size) setpoint steps.
    Returns a log dict like run_tests.load gives, plus the Learner."""
    At, Bt, _, _ = design(TRUE_INERTIA)
    Am, Bm, _, K = design(TRUE_INERTIA / np.array([k, k, 1.0]))
    mon = MismatchMonitor(1.0, Ad=Am, Bd=Bm)
    learner = Learner(mode, xi, K, seed=seed, amp=amp)
    x = np.zeros(16)
    ref = np.zeros(3)
    n = int(round(T / DT))
    log = {c: np.zeros(n) for c in ["t", "eta2", "den", "x_norm", "anchored", "phase", "J"]}
    log["x"], log["du"] = np.zeros((n, 16)), np.zeros((n, 4))
    for i in range(n):
        t = i * DT
        for (ts, axis, size) in steps:
            if abs(t - ts) < DT / 2:
                ref[axis] += size
                x[axis] -= size            # error state jumps when the setpoint steps
        du_m = -K @ x
        eta2, den, x_norm, anchored = mon.update(x, du_m)
        att = x[6:9] if kill_at is None or t < kill_at else np.radians([40.0, 0, 0])
        du = learner.step(t, x, du_m, eta2, den, x_norm, anchored, att)
        log["t"][i], log["eta2"][i], log["den"][i], log["x_norm"][i], log["anchored"][i] = t, eta2, den, x_norm, anchored
        log["phase"][i] = learner.phase
        log["x"][i], log["du"][i] = x, du
        log["J"][i] = (x[:12] @ Q[:12, :12] @ x[:12] + du @ R @ du) * DT
        x = At @ x + Bt @ du
    return log, learner


# ---------- S5.0: off mode changes nothing ----------

def test_S5_0_off_mode_returns_the_model_input_unchanged():
    _, _, _, K = design(TRUE_INERTIA)
    learner = Learner("off", XI, K)
    rng = np.random.default_rng(0)
    for i in range(500):
        du_m = rng.standard_normal(4)
        out = learner.step(i * DT, rng.standard_normal(16), du_m, 5.0, 1.0, 3.0, True, np.zeros(3))
        assert out is du_m
        assert learner.phase == MODEL


def test_S5_0_unknown_mode_raises():
    with pytest.raises(ValueError):
        Learner("sometimes", XI, np.zeros((4, 16)))


# ---------- S5.5: the online switch is Eq. 40 ----------

@pytest.mark.parametrize("k", [3.0, 5.0])
def test_S5_5_online_switch_equals_offline_switch_index(k):
    log, learner = fly(k, "switch")
    i_off = switch_index(log, XI)
    assert i_off is not None
    assert learner.t_switch == pytest.approx(log["t"][i_off])
    assert np.all(log["phase"][:i_off] == MODEL) and log["phase"][i_off] == PROBE


def test_S5_5_exact_model_never_switches_and_spends_no_data():
    log, learner = fly(1.0, "switch", steps=((0.0, 0, 0.1), (3.0, 1, 0.1), (6.0, 0, -0.1)))
    assert learner.t_switch is None and learner.data_spent == 0.0
    assert np.all(log["phase"] == MODEL)


# ---------- S5.6 / S5.7: probe, then learn, then composite ----------

@pytest.mark.parametrize("k", [3.0, 5.0])
def test_S5_6_probe_window_then_composite(k):
    log, learner = fly(k, "switch")
    probe = log["phase"] == PROBE
    assert probe.sum() * DT == pytest.approx(a1.T_PE, abs=DT)
    first_comp = np.argmax(log["phase"] == COMPOSITE)
    assert first_comp == np.flatnonzero(probe)[-1] + 1
    assert np.all(log["phase"][first_comp:] == COMPOSITE)
    assert learner.data_spent == pytest.approx(a1.T_PE, abs=DT)
    assert np.degrees(np.abs(log["x"][:, 6:8]).max()) < 15


@pytest.mark.parametrize("k", [3.0, 5.0])
def test_S5_7_learned_gain_is_the_closed_form_composite(k):
    """The learned K~ performs like the closed form on the true plant (S5.4 criterion, in the loop)."""
    _, learner = fly(k, "switch")
    At, Bt, _, _ = design(TRUE_INERTIA)
    K = design(TRUE_INERTIA / np.array([k, k, 1.0]))[3]
    Acl = At - Bt @ K
    Pa = solve_discrete_are(Acl, Bt, Q, R)
    Kt_ref = np.linalg.solve(R + Bt.T @ Pa @ Bt, Bt.T @ Pa @ Acl)
    from scipy.linalg import solve_discrete_lyapunov

    def J(Kc):
        A = At - Bt @ Kc
        P = solve_discrete_lyapunov(A.T, Q + Kc.T @ R @ Kc)
        return sum(x @ P @ x for x in [np.eye(16)[0] * 0.1, np.eye(16)[1] * 0.1])
    assert J(K + learner.K_tilde) == pytest.approx(J(K + Kt_ref), rel=0.01)


# ---------- S5.8 offline analog: later steps cost less ----------

def step_costs(log, times, window=3.0):
    return [log["J"][(log["t"] >= t) & (log["t"] < t + window)].sum() for t in times]


@pytest.mark.parametrize("k", [3.0, 5.0])
def test_S5_8_composite_beats_model_on_later_steps(k):
    seq = ((0.0, 0, 0.1), (6.0, 0, -0.1), (9.0, 1, 0.1), (12.0, 1, -0.1))
    later = [6.0, 9.0, 12.0]
    learned, _ = fly(k, "switch", steps=seq, T=15.0)
    model, _ = fly(k, "off", steps=seq, T=15.0)
    oracle, _ = fly(1.0, "off", steps=seq, T=15.0)
    for t, Jl, Jm, Jo in zip(later, step_costs(learned, later), step_costs(model, later), step_costs(oracle, later)):
        print(f"\n  I/{k:g} step at {t:4.1f} s: model {Jm / Jo:.4f}, composite {Jl / Jo:.4f} (oracle 1)")
        assert Jl < Jm
        assert (Jm - Jl) >= 0.5 * (Jm - Jo)


# ---------- S5.9: always-learn baseline ----------

def test_S5_9_always_learn_probes_at_the_first_anchor_even_with_an_exact_model():
    log, learner = fly(1.0, "always", steps=((0.0, 0, 0.1),))
    first_anchor = np.argmax(log["anchored"] > 0)
    assert log["phase"][first_anchor] == PROBE
    assert learner.data_spent == pytest.approx(a1.T_PE, abs=DT)
    assert np.any(log["phase"] == COMPOSITE)


# ---------- S5.10: fallback ----------

def test_S5_10_fallback_on_tilt_reverts_to_the_model():
    log, learner = fly(5.0, "switch", kill_at=3.0)
    after = log["t"] >= 3.0
    assert np.all(log["phase"][after] == FALLBACK)
    assert learner.fell_back == "safety"


def test_S5_10_no_excitation_falls_back_instead_of_learning():
    log, learner = fly(5.0, "switch", amp=0.0)
    assert learner.fell_back == "not excited"
    assert learner.K_tilde is None
    assert log["phase"][-1] == FALLBACK
