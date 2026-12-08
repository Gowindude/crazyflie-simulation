"""Webots requirements for step RR part 0 on the realistic profile (claude/REQUIREMENTS.md RR0). Opt-in:
    CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_rerun.py -s
"""
import os
from math import pi

import numpy as np
import pytest

import hardware
from design_lqr import Ad, Bd, NX, Q, R
from run_tests import RUNS, load, run, run_many

pytestmark = [
    pytest.mark.skipif(not os.environ.get("CF_WEBOTS_TESTS"), reason="set CF_WEBOTS_TESTS=1"),
    pytest.mark.skipif(hardware.PROFILE_NAME != "cf21_lighthouse", reason="realistic profile only"),
]
P = hardware.PROFILE
STATES = "ex,ey,ez,evx,evy,evz,eroll,epitch,eyaw,p,q,r".split(",")
UA = "ua_F,ua_tx,ua_ty,ua_tz".split(",")
INPUTS = "du_F,du_tx,du_ty,du_tz".split(",")
CLEAN = {"CF_STEP_SIZE": None, "CF_YAW_STEP": None, "CF_GUST": None, "CF_MISMATCH": None, "CF_SEED": None}


def job(test, label, **env):
    return {"test": test, "label": "pytest_rr_" + label, "env": dict(CLEAN, **env)}


@pytest.fixture(scope="module")
def logs():
    jobs = {"hover": job("hover", "hover"),
            "x0.1": job("step_x", "x0.1", CF_STEP_SIZE="0.1"),
            "waypoints": job("waypoints", "waypoints")}
    paths = run_many(list(jobs.values()))
    return {k: load(p) for k, p in zip(jobs, paths)}


# ---------- RR0.1: start at trim ----------

def test_RR0_1_hover_starts_at_trim(logs):
    d = logs["hover"]
    after = d["t"] > 0.05      # Webots' own rotor still slews from 0 for about 20 ms
    sat = hardware.saturated_steps({k: v[after] for k, v in d.items()})
    tilt = np.degrees(np.maximum(np.abs(d["roll"]), np.abs(d["pitch"])))
    print(f"\n  hover: saturated steps after 0.05 s {sat}, anchored steps {(d['anchored'] > 0).sum()}, "
          f"max tilt {tilt.max():.3f} deg, max |z| {1000 * np.abs(d['z']).max():.2f} mm")
    assert sat == 0
    assert not (d["anchored"] > 0).any()
    assert tilt.max() < 2.0   # about 1 deg from the estimator starting on one noisy attitude sample (0.01 rad)
    assert np.abs(d["z"]).max() < 0.002


def test_RR0_1_lag_layer_starts_at_hover_speed(logs):
    """RH2.1 with the new initial state: logged actual speeds are the commands through the lag from w_hover."""
    from plant import MotorLag
    d = logs["hover"]
    lag = MotorLag(P["motor_tau"], P["dt"], w0=hardware.hover_speed(P))
    W = np.stack([d[f"w{i}"] for i in range(1, 5)], 1)
    WA = np.stack([d[f"wa{i}"] for i in range(1, 5)], 1)
    assert np.abs(np.array([lag.step(w) for w in W]) - WA).max() < 1e-3


def test_RR0_1_waypoints_no_spin_up_transient(logs):
    """No sag at start: tilt in the first second is the reference's own (ideal sim 10.3 deg there), no saturation."""
    d = logs["waypoints"]
    tilt = np.degrees(np.maximum(np.abs(d["roll"]), np.abs(d["pitch"])))
    early, after = d["t"] < 1.0, d["t"] > 0.05
    sat = hardware.saturated_steps({k: v[after] for k, v in d.items()})
    print(f"\n  waypoints: max tilt first second {tilt[early].max():.1f} deg (ideal 10.3), max |z| first 0.3 s "
          f"{1000 * np.abs(d['z'][d['t'] < 0.3]).max():.2f} mm, saturated {sat}, anchored steps {(d['anchored'] > 0).sum()}")
    assert tilt[early].max() < 10.3 + 2.0
    assert sat == 0
    assert np.abs(d["z"][d["t"] < 0.3]).max() < 0.002


# ---------- RR0.4: W2 on 16 states ----------

def recompute(d, x_min=1.0):
    """Independent monitor on the logged 16-state x (x12 plus lag estimate) and du."""
    X = np.stack([d[c] for c in STATES + (UA if NX == 16 else [])], 1)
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


def test_RR0_4_logged_eta_matches_16_state_recompute(logs):
    d = logs["x0.1"]
    eta2, den, anchored = recompute(d)
    assert anchored.any()
    assert np.array_equal(anchored, d["anchored"] > 0)
    peak = lambda a, b: np.abs(a - b).max() / np.abs(b).max()
    assert peak(den, d["den"]) < 1e-3
    assert peak(eta2, d["eta2"]) < 5e-2


# ---------- RR0.5: parallel runner ----------

def test_RR0_5_parallel_equals_serial():
    cases = [job("step_x", "par_x", CF_STEP_SIZE="0.1", CF_SEED="3"),
             job("step_yaw", "par_yaw", CF_YAW_STEP="0.5", CF_SEED="4"),
             job("hover", "par_hover", CF_SEED="5")]
    parallel = [load(p) for p in run_many(cases)]
    for c, a in zip(cases, parallel):
        b = load(run(c["test"], label=c["label"] + "_serial", env=c["env"]))
        for k in a:
            assert np.array_equal(a[k], b[k]), (c["label"], k)


# ---------- RR0.1b: realistic oracle baseline ----------

@pytest.mark.parametrize("name,test,env", [("step_x", "step_x", {}),
                                           ("waypoints", "waypoints", {})])
def test_RR0_1b_flight_unchanged_from_realistic_oracle(name, test, env):
    path = os.path.join(RUNS, f"oracle_rh_{test}_1.0.csv")
    if not os.path.exists(path):
        pytest.skip("realistic oracle not recorded yet (python control_design/run_tests.py oracle_rh)")
    o = load(path)
    d = load(run(test, label="pytest_rr_w1_" + name, env=dict(CLEAN, **env)))
    assert len(d["t"]) == len(o["t"])
    for k in o:
        assert np.array_equal(d[k], o[k]), k
