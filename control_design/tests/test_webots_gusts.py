"""Webots requirements R3.2 to R3.6 for gusts (claude/REQUIREMENTS.md). Opt-in, slow:
    CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_gusts.py -s
-s shows the recorded min xi_crit per case. Logs land in claude/runs/ with a pytest_gust_ prefix.
"""
import os

import numpy as np
import pytest

from design_lqr import m
from eta_floor import eta_metrics
from run_tests import load, run

pytestmark = [
    pytest.mark.skipif(not os.environ.get("CF_WEBOTS_TESTS"), reason="set CF_WEBOTS_TESTS=1"),
    # these results are tied to the ideal sim (steps 1 to 4, DH7)
    pytest.mark.skipif(os.environ.get("CF_PROFILE") != "ideal", reason="set CF_PROFILE=ideal"),
]

RELEASE_WITHIN = 2.0


def gust_run(test, name, force, start, duration):
    os.environ["CF_GUST"] = ",".join(str(v) for v in [*force, start, duration])
    try:
        return load(run(test, label="pytest_gust_" + name))
    finally:
        os.environ.pop("CF_GUST")


def default():
    from gusts import DEFAULT_FORCE, DEFAULT_DURATION
    return np.array(DEFAULT_FORCE, dtype=float), DEFAULT_DURATION


def release_delay(d, gust_end):
    """Seconds from the end of the gust to the last anchored step, None if it never anchored."""
    anchored = np.flatnonzero(d["anchored"] > 0)
    if not len(anchored):
        return None
    return d["t"][anchored[-1]] - gust_end


def record(name, d):
    m_ = eta_metrics(d)
    print(f"\n  {name}: peak |x|_Q {m_['max_x_norm']:.2f}, min xi_crit {m_['min_xi_crit']:.3g}, sat {m_['sat_steps']}")
    return m_


def test_R3_2_applied_force_matches_request():
    force, _ = default()
    start, dur = 1.0, 0.5
    d = gust_run("hover", "accel", force, start, dur)
    dt = d["t"][1] - d["t"][0]
    pos = np.stack([d["x"], d["y"], d["z"]], 1)
    k0 = int(np.argmax(d["t"] >= start))
    acc = lambda k: (pos[k + 1] - 2 * pos[k] + pos[k - 1]) / dt ** 2
    measured = (acc(k0) - acc(k0 - 1)) @ force / np.linalg.norm(force)
    assert measured == pytest.approx(np.linalg.norm(force) / m, rel=0.05)


def test_R3_3_default_gust_size_inside_envelope():
    force, dur = default()
    d = gust_run("hover", "size", force, 1.0, dur)
    m_ = record("default gust at hover", d)
    assert 2.0 <= m_["max_x_norm"] <= 4.0
    assert m_["sat_steps"] == 0


def test_R3_4_hover_gust_anchors_and_releases():
    force, dur = default()
    d = gust_run("hover", "hover", force, 1.0, dur)
    record("hover", d)
    delay = release_delay(d, 1.0 + dur)
    assert delay is not None, "default gust should anchor"
    assert delay <= RELEASE_WITHIN


@pytest.mark.parametrize("direction", ["+x", "-x", "+y", "+z"])
def test_R3_5_waypoint_gust_releases(direction):
    force, dur = default()
    axis, sign = "xyz".index(direction[1]), 1 if direction[0] == "+" else -1
    f = np.zeros(3)
    f[axis] = sign * np.linalg.norm(force)
    d = gust_run("waypoints", "wp" + direction, f, 4.0, dur)
    record(f"waypoints {direction}", d)
    delay = release_delay(d, 4.0 + dur)
    assert delay is None or delay <= RELEASE_WITHIN


@pytest.mark.parametrize("seed", range(5))
def test_R3_6_random_gusts_release(seed):
    force, dur = default()
    rng = np.random.default_rng(seed)
    direction = rng.standard_normal(3)
    f = direction / np.linalg.norm(direction) * np.linalg.norm(force) * rng.uniform(0.5, 1.0)
    start = rng.uniform(1.0, 11.0)
    d = gust_run("waypoints", f"rand{seed}", f, start, dur)
    record(f"random seed {seed}", d)
    delay = release_delay(d, start + dur)
    assert delay is None or delay <= RELEASE_WITHIN
