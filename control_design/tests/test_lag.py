"""Offline requirements for step R part 2, motor lag (claude/REQUIREMENTS.md RH2).

Plant: each rotor speed follows its command through a first-order lag (plant.MotorLag), time constant
from the profile. Model (DH4): one lag state per input channel [F, taux, tauy, tauz], appended to the 12
states, so the LQR and monitor work on 16 states. The lag states are not measured; the controller
estimates them by running the model's own lag rows forward from its commands.
"""
from math import exp

import numpy as np
import pytest

import hardware
from design_lqr import Q_STATE, R, design, lag_rows
from mismatch import MismatchMonitor
from plant import MotorLag

P = hardware.PROFILES["cf21_lighthouse"]
DT, TAU, MASS = P["dt"], P["motor_tau"], P["mass"]
INERTIA = np.array(P["inertia"])
LAGS = [0.03, 0.05, 0.07, 0.1]


def test_profiles_carry_motor_lag():
    assert hardware.PROFILES["ideal"]["motor_tau"] == 0.0
    assert P["motor_tau"] == pytest.approx(0.070)


# ---------- RH2.1: plant lag layer ----------

@pytest.mark.parametrize("tau", LAGS)
def test_RH2_1_step_reaches_63_percent_at_tau(tau):
    lag = MotorLag(tau, DT, n=4)
    out = np.array([lag.step(np.full(4, 1000.0)) for _ in range(int(5 * tau / DT))])
    k = int(np.argmax(out[:, 0] >= 1000 * (1 - exp(-1))))
    assert abs((k + 1) * DT - tau) <= DT * (1 + 1e-9)  # step k is the value after k + 1 updates
    assert np.allclose(out[:, 0], out[:, 3])
    assert out[-1, 0] == pytest.approx(1000 * (1 - exp(-5 * tau / tau)), rel=1e-3)


def test_RH2_1_zero_lag_is_passthrough():
    lag = MotorLag(0.0, DT, n=4)
    rng = np.random.default_rng(0)
    for _ in range(100):
        w = rng.uniform(0, 2760, 4)
        assert np.array_equal(lag.step(w), w)


def test_RH2_1_exact_discretisation():
    lag = MotorLag(TAU, DT, n=1)
    a = exp(-DT / TAU)
    w, cmds = 0.0, np.random.default_rng(1).uniform(0, 2760, 200)
    for c in cmds:
        w = a * w + (1 - a) * c
        assert lag.step(np.array([c]))[0] == pytest.approx(w, rel=1e-12)


# ---------- RH2.3: lag-aware LQR ----------

@pytest.mark.parametrize("tau", LAGS)
def test_RH2_3_lag_aware_lqr_is_stable(tau):
    Ad, Bd, P_, K = design(INERTIA, dt=DT, mass=MASS, tau=tau)
    assert Ad.shape == (16, 16) and Bd.shape == (16, 4) and K.shape == (4, 16)
    assert np.abs(np.linalg.eigvals(Ad - Bd @ K)).max() < 1


def test_RH2_3_zero_lag_gives_the_12_state_design():
    Ad, Bd, _, K = design(INERTIA, dt=DT, mass=MASS, tau=0.0)
    assert Ad.shape == (12, 12) and K.shape == (4, 12)


def test_RH2_2_report_12_state_lqr_on_lagged_plant():
    """Finding check (report): the lag-blind LQR on the lagged linear plant."""
    _, _, _, K12 = design(INERTIA, dt=DT, mass=MASS, tau=0.0)
    print()
    for tau in LAGS:
        Ad, Bd, _, _ = design(INERTIA, dt=DT, mass=MASS, tau=tau)
        rho = np.abs(np.linalg.eigvals(Ad - Bd @ np.hstack([K12, np.zeros((4, 4))]))).max()
        print(f"  lag {tau * 1e3:3.0f} ms: 12-state LQR rho {rho:.4f}")


def test_lag_rows_match_the_augmented_model():
    """The controller's lag-state estimator uses exactly the model's lag rows (so eta on them is zero)."""
    Ad, Bd, _, _ = design(INERTIA, dt=DT, mass=MASS, tau=TAU)
    A_l, B_l = lag_rows(Ad, Bd)
    assert np.array_equal(A_l, Ad[12:, 12:]) and np.array_equal(B_l, Bd[12:, :])
    assert np.allclose(A_l, exp(-DT / TAU) * np.eye(4)) and np.allclose(B_l, (1 - exp(-DT / TAU)) * np.eye(4))
    assert np.allclose(Ad[12:, :12], 0)


def test_state_weight_on_lag_states_is_zero():
    Q16 = design(INERTIA, dt=DT, mass=MASS, tau=TAU, return_q=True)
    assert Q16.shape == (16, 16)
    assert np.array_equal(Q16[:12, :12], Q_STATE) and np.all(Q16[12:, :] == 0) and np.all(Q16[:, 12:] == 0)


# ---------- RH2.4: monitor on the 16-state model ----------

QH16 = np.sqrt(np.concatenate([np.diag(Q_STATE), np.zeros(4)]))


def excursion(rng, size=4.0):
    x = np.zeros(16)
    x[:12] = rng.standard_normal(12) / np.sqrt(np.diag(Q_STATE))
    return x * size / np.linalg.norm(QH16 * x)


def fly16(model, plant, x0, steps=1500):
    """True plant `plant`, controller and monitor on `model` (each (Ad, Bd, P, K)).
    The controller's lag estimate runs the model's lag rows from its own commands."""
    Ad_m, Bd_m, _, K = model
    Ad_p, Bd_p, _, _ = plant
    A_l, B_l = lag_rows(Ad_m, Bd_m)
    mon = MismatchMonitor(1.0, Ad=Ad_m, Bd=Bd_m, qh=QH16)
    x, ua_hat = x0.copy(), x0[12:].copy()
    out = []
    for _ in range(steps):
        xc = np.concatenate([x[:12], ua_hat])
        du = -K @ xc
        out.append(mon.update(xc, du))
        x = Ad_p @ x + Bd_p @ du
        ua_hat = A_l @ ua_hat + B_l @ du
    return np.array(out, dtype=float)


@pytest.mark.parametrize("seed", range(10))
def test_RH2_4_matched_16_state_plant_gives_zero_eta(seed):
    m = design(INERTIA, dt=DT, mass=MASS, tau=TAU)
    out = fly16(m, m, excursion(np.random.default_rng(seed)))
    assert out[:, 3].any()
    assert out[:, 0].max() <= 1e-12 * out[:, 1].max()


MISMATCHES = {
    "inertia x2": lambda: design(INERTIA * np.array([2, 2, 1]), dt=DT, mass=MASS, tau=TAU),
    "lag 70 ms, model 50 ms": lambda: design(INERTIA, dt=DT, mass=MASS, tau=TAU),
}


@pytest.mark.parametrize("name", MISMATCHES)
@pytest.mark.parametrize("seed", range(5))
def test_RH2_4_mismatched_16_state_plant_gives_nonzero_eta(name, seed):
    plant = MISMATCHES[name]()
    model = design(INERTIA, dt=DT, mass=MASS, tau=0.05 if "lag" in name else TAU)
    out = fly16(model, plant, excursion(np.random.default_rng(seed)))
    assert out[:, 0].max() > 1e-6 * out[:, 1].max()
