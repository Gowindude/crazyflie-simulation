"""Webots requirements. Slow (minutes), so opt-in:
    CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots.py
Requirement IDs match claude/REQUIREMENTS.md. W1 compares against the oracle logs in claude/runs/
(untracked), and skips if they are missing.
"""
import os
from math import pi

import numpy as np
import pytest

from design_lqr import Ad, Bd, Q, R
from eta_floor import eta_metrics
from run_tests import RUNS, load, run

pytestmark = [
    pytest.mark.skipif(not os.environ.get("CF_WEBOTS_TESTS"), reason="set CF_WEBOTS_TESTS=1"),
    # these results are tied to the ideal sim (steps 1 to 4, DH7)
    pytest.mark.skipif(os.environ.get("CF_PROFILE") != "ideal", reason="set CF_PROFILE=ideal"),
]

STATES = "ex,ey,ez,evx,evy,evz,eroll,epitch,eyaw,p,q,r".split(",")
INPUTS = "du_F,du_tx,du_ty,du_tz".split(",")


@pytest.fixture(scope="module")
def logs():
    """One Webots run per case, shared across the tests below."""
    cases = {"step_x": ("step_x", 1.0, None), "waypoints": ("waypoints", 1.0, None),
             "step_x_0.1": ("step_x", 1.0, "0.1"), "fig8_1.5": ("fig8", 1.5, None)}
    out = {}
    for name, (test, speed, size) in cases.items():
        os.environ["CF_STEP_SIZE"] = size or "0.5"
        out[name] = load(run(test, speed, label="pytest_" + name))
    os.environ.pop("CF_STEP_SIZE")
    return out


@pytest.mark.parametrize("name,oracle", [("step_x", "oracle_step_x_1.0.csv"),
                                         ("waypoints", "oracle_waypoints_1.0.csv")])
def test_W1_flight_unchanged_from_oracle(logs, name, oracle):
    path = os.path.join(RUNS, oracle)
    if not os.path.exists(path):
        pytest.skip("oracle log missing")
    o, d = load(path), logs[name]
    assert len(d["t"]) == len(o["t"])
    for k in o:
        assert np.array_equal(d[k], o[k]), k


def recompute(d, x_min=1.0):
    """Independent re-implementation of the monitor from the logged x and du."""
    X = np.stack([d[c] for c in STATES], 1)
    DU = np.stack([d[c] for c in INPUTS], 1)
    xm, eta2, den, anchored = None, [], [], []
    for x, du in zip(X, DU):
        n = np.sqrt(x @ Q @ x)
        if xm is None and n > x_min:
            xm = x.copy()
        elif xm is not None and n < x_min / 2:
            xm = None
        anchored.append(xm is not None)
        if xm is None:
            eta2.append(0.0)
        else:
            e = x - xm
            e[8] = (e[8] + pi) % (2 * pi) - pi
            eta2.append(e @ Q @ e)
            xm = Ad @ xm + Bd @ du
        den.append(n ** 2 + du @ R @ du)
    return np.array(eta2), np.array(den), np.array(anchored)


@pytest.mark.parametrize("name", ["step_x", "step_x_0.1"])
def test_W2_logged_eta_matches_offline_recompute(logs, name):
    d = logs[name]
    eta2, den, anchored = recompute(d)
    assert np.array_equal(anchored, d["anchored"] > 0)
    peak = lambda a, b: np.abs(a - b).max() / np.abs(b).max()
    assert peak(den, d["den"]) < 1e-3
    # the CSV keeps 6 decimals, and x_m integrates that rounding open loop, so eta2 is looser
    assert peak(eta2, d["eta2"]) < 5e-2


def test_W3_course_flight_inside_envelope_never_anchors(logs):
    for name in ["waypoints", "fig8_1.5"]:
        assert not (logs[name]["anchored"] > 0).any(), name


def test_W4_matched_floor_regression(logs):
    """Baseline measured in build step 2 (xi_crit 6.68). Guards against the floor getting worse."""
    m = eta_metrics(logs["step_x_0.1"])
    assert m["sat_steps"] == 0
    assert m["min_xi_crit"] > 5.0
