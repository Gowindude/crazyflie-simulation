"""Offline requirements for the LQR design and the mismatch monitor. No Webots, runs in seconds.

Requirement IDs match claude/REQUIREMENTS.md. Randomised cases use fixed seeds so failures reproduce.
Run: python -m pytest control_design/tests
"""
from math import pi

import numpy as np
import pytest

# Steps 1 to 4 were built on the 12-state ideal sim; these requirements are recorded against it (DH7).
# The 16-state monitor on the realistic profile is covered by test_lag.py.
pytestmark = pytest.mark.skipif(__import__("os").environ.get("CF_PROFILE") != "ideal", reason="set CF_PROFILE=ideal")

from design_lqr import K, Ad, Bd, Q, R
from mismatch import MismatchMonitor, QH

SEEDS = range(20)


def weighted(x):
    return float(np.sqrt(x @ Q @ x))


def random_excursion(rng, size):
    """A random 12-state error with ||x||_Q = size."""
    x = rng.standard_normal(12) / QH
    return x * size / weighted(x)


def fly(Bp, x0, steps=600, x_min=1.0):
    """Closed loop on a linear plant (Ad, Bp) from x0, monitor attached. Returns per-step outputs."""
    mon = MismatchMonitor(x_min)
    x = x0.copy()
    out = []
    for _ in range(steps):
        du = -K @ x
        out.append(mon.update(x, du))
        x = Ad @ x + Bp @ du
    return np.array(out, dtype=float)  # columns: eta2, den, x_norm, anchored


def test_R0_1_discrete_closed_loop_stable():
    assert np.abs(np.linalg.eigvals(Ad - Bd @ K)).max() < 1


@pytest.mark.parametrize("seed", SEEDS)
def test_R1_1_matched_plant_gives_zero_eta(seed):
    rng = np.random.default_rng(seed)
    out = fly(Bd, random_excursion(rng, rng.uniform(1.5, 8)))
    assert out[:, 3].any(), "excursion should anchor"
    assert out[:, 0].max() <= 1e-12 * out[:, 1].max()


# plant input columns to scale, and the factor: inertia or mass up means less effect per unit input
MISMATCHES = {
    "roll/pitch inertia x2.5": (slice(1, 3), 2.5),
    "yaw inertia x2.5": (slice(3, 4), 2.5),
    "mass x1.5": (slice(0, 1), 1.5),
}


@pytest.mark.parametrize("name", MISMATCHES)
@pytest.mark.parametrize("seed", range(5))
def test_R1_2_mismatched_plant_gives_nonzero_eta(name, seed):
    rng = np.random.default_rng(seed)
    cols, factor = MISMATCHES[name]
    Bp = Bd.copy()
    Bp[:, cols] /= factor
    out = fly(Bp, random_excursion(rng, 4.0))
    assert out[:, 0].max() > 1e-6 * out[:, 1].max()


@pytest.mark.parametrize("seed", SEEDS)
def test_R1_3_anchors_only_after_x_min_is_exceeded(seed):
    assert not fly(Bd, np.zeros(12))[:, 3].any()
    # a small initial error can still grow past x_min in the transient, which should anchor
    rng = np.random.default_rng(seed)
    out = fly(Bd, random_excursion(rng, rng.uniform(0.1, 0.99)))
    for k in np.flatnonzero(out[:, 3]):
        assert out[: k + 1, 2].max() > 1.0


def test_R1_4_anchor_release_hysteresis():
    mon = MismatchMonitor(1.0)
    direction = np.zeros(12)
    direction[0] = 1 / QH[0]  # ||direction||_Q = 1
    norms = [0.5, 1.2, 0.8, 0.6, 0.4, 0.8, 1.1]
    expected = [False, True, True, True, False, False, True]
    got = [mon.update(direction * n, np.zeros(4))[3] for n in norms]
    assert got == expected


@pytest.mark.parametrize("seed", SEEDS)
def test_R1_5_eta_is_zero_at_anchor(seed):
    rng = np.random.default_rng(seed)
    mon = MismatchMonitor(1.0)
    x = random_excursion(rng, 2.0)
    eta2, _, _, anchored = mon.update(x, -K @ x)
    assert anchored and eta2 == 0.0


def test_R1_6_yaw_error_wrap_does_not_create_eta():
    mon = MismatchMonitor(1.0)
    x = np.zeros(12)
    x[8] = pi - 0.05  # anchors on yaw alone
    mon.update(x, np.zeros(4))
    x[8] = -pi + 0.05  # same heading after wrap, 0.1 rad away
    eta2, _, _, _ = mon.update(x, np.zeros(4))
    assert eta2 == pytest.approx(Q[8, 8] * 0.1 ** 2, rel=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_R1_7_threshold_numerator(seed):
    rng = np.random.default_rng(seed)
    x, du = rng.standard_normal(12), rng.standard_normal(4) * 1e-3
    _, den, x_norm, _ = MismatchMonitor(1e9).update(x, du)
    assert den == pytest.approx(x @ Q @ x + du @ R @ du, rel=1e-12)
    assert x_norm == pytest.approx(weighted(x), rel=1e-12)


@pytest.mark.parametrize("x_min", [0.3, 1.0, 2.5, 7.0])
def test_R1_8_x_min_is_respected(x_min):
    rng = np.random.default_rng(1)
    for size in rng.uniform(0.05, 10, 200):
        mon = MismatchMonitor(x_min)
        anchored = mon.update(random_excursion(rng, size), np.zeros(4))[3]
        assert anchored == (size > x_min)
