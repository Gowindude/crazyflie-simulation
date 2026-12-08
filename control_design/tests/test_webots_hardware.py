"""Webots requirements for step R on the realistic profile (claude/REQUIREMENTS.md RH1.3, RH3.1). Opt-in:
    CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_hardware.py -s
Runs on the default (realistic) profile; skipped when CF_PROFILE selects another.
"""
import os
from math import sqrt

import numpy as np
import pytest

import hardware
from run_tests import load, run

pytestmark = [
    pytest.mark.skipif(not os.environ.get("CF_WEBOTS_TESTS"), reason="set CF_WEBOTS_TESTS=1"),
    pytest.mark.skipif(hardware.PROFILE_NAME != "cf21_lighthouse", reason="realistic profile only"),
]
P = hardware.PROFILE


@pytest.fixture(scope="module")
def hover():
    return load(run("hover", label="pytest_rh_hover"))


def test_RH3_1_control_period_is_profile_dt(hover):
    assert np.allclose(np.diff(hover["t"]), P["dt"], atol=1e-6)


def test_RH1_3_hover_rotor_speed_and_altitude(hover):
    settled = hover["t"] > 3.0
    w_hover = sqrt(P["mass"] * hardware.G / (4 * P["k_f"]))
    w = (hover["w_max"][settled] + hover["w_min"][settled]) / 2
    print(f"\n  hover rotor speed {w.mean():.1f} rad/s, expected {w_hover:.1f}; "
          f"altitude error {1000 * np.abs(hover['z'][settled]).max():.2f} mm")
    assert w.mean() == pytest.approx(w_hover, rel=0.01)
    assert np.abs(hover["z"][settled]).max() < 0.01


# ---------- RH2: motor lag ----------

def flight(test, label, **env):
    keys = ("CF_STEP_SIZE", "CF_YAW_STEP", "CF_MODEL_LAG")
    saved = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ.pop(k, None)
        os.environ.update(env)
        return load(run(test, label="pytest_rh_" + label))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_RH2_1_lag_layer_in_webots(hover):
    """The rotor speeds sent to Webots are the logged commands through the profile's lag."""
    from plant import MotorLag
    lag = MotorLag(P["motor_tau"], P["dt"], w0=hardware.hover_speed(P))  # plant starts at trim (RR0.1)
    W = np.stack([hover[f"w{i}"] for i in range(1, 5)], 1)
    WA = np.stack([hover[f"wa{i}"] for i in range(1, 5)], 1)
    recomputed = np.array([lag.step(w) for w in W])
    assert np.abs(recomputed - WA).max() < 1e-3     # 6-decimal logging of ~2000 rad/s


def test_RH2_2_report_lag_blind_lqr():
    """Finding check: the 12-state LQR on the lagged plant (linear check predicts unstable at 70 ms)."""
    d = flight("step_x", "lagblind", CF_STEP_SIZE="0.05", CF_MODEL_LAG="0")
    tilt = np.degrees(np.maximum(np.abs(d["roll"]), np.abs(d["pitch"])))
    late = d["t"] > d["t"][-1] - 1.0
    print(f"\n  lag-blind LQR, 0.05 m step: max tilt {tilt.max():.1f} deg, "
          f"last-second |x error| {np.abs(d['tex'][late]).max() * 100:.2f} cm, max tilt in last second {tilt[late].max():.1f} deg")


CASES = {
    "x0.05": ("step_x", {"CF_STEP_SIZE": "0.05"}, "ex"),
    "x0.1": ("step_x", {"CF_STEP_SIZE": "0.1"}, "ex"),
    "y0.1": ("step_y", {"CF_STEP_SIZE": "0.1"}, "ey"),
    "yaw0.25": ("step_yaw", {"CF_YAW_STEP": "0.25"}, "eyaw"),
    "waypoints": ("waypoints", {}, None),
}


@pytest.mark.parametrize("name", CASES)
def test_RH2_3_lag_aware_lqr_flies(name):
    test, env, err = CASES[name]
    d = flight(test, "lag16_" + name, **env)
    airborne = d["t"] > 1.0                          # rotors spin up from rest in the first ~0.3 s
    sat = hardware.saturated_steps({k: v[airborne] for k, v in d.items()})
    tilt = np.degrees(np.maximum(np.abs(d["roll"]), np.abs(d["pitch"])))
    late = d["t"] > d["t"][-1] - 0.5
    # score against the true state (t-prefixed columns); ex.. are the estimate the controller used
    final = np.abs(d["t" + err][late]).max() if err else np.abs(np.stack([d["tex"], d["tey"], d["tez"]])[:, late]).max()
    # estimator check: actual thrust deviation from the lagged rotor speeds vs the controller's estimate.
    # On waypoints this includes the reference feedforward m*a_ref passing through the lag, which the
    # estimate does not track (known gap, extends deviation #5)
    WA = np.stack([d[f"wa{i}"] for i in range(1, 5)], 1)
    F_act = P["k_f"] * (WA ** 2).sum(1) - P["mass"] * hardware.G
    est_err = np.abs(F_act - d["ua_F"])[airborne].max()
    print(f"\n  {name}: max tilt {tilt.max():.1f} deg, final error {final * 1000:.2f} (mm or mrad), "
          f"airborne saturated steps {sat}, thrust-lag estimate error {est_err * 1000:.2f} mN")
    assert tilt.max() < 30
    assert final < 0.01


# ---------- RH4: sensing ----------

STATE = "ex,ey,ez,evx,evy,evz,eroll,epitch,eyaw,p,q,r".split(",")
GROUPS = {"pos": slice(0, 3), "vel": slice(3, 6), "att": slice(6, 9), "rates": slice(9, 12)}


def est_error(d, after=1.5):
    est = np.stack([d[c] for c in STATE], 1)
    true = np.stack([d["t" + c] for c in STATE], 1)
    e = (est - true)[d["t"] > after]
    e[:, 8] = (e[:, 8] + np.pi) % (2 * np.pi) - np.pi
    return {k: float(np.sqrt((e[:, s] ** 2).mean(0)).max()) for k, s in GROUPS.items()}


def test_RH4_1_same_seed_bit_identical_different_seed_differs():
    a = flight("hover", "seed0a", CF_SEED="0")
    b = flight("hover", "seed0b", CF_SEED="0")
    c = flight("hover", "seed1", CF_SEED="1")
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    assert not np.array_equal(a["ex"], c["ex"])


@pytest.mark.parametrize("name", ["hover", "x0.1"])
def test_RH4_3_estimate_error_in_flight(name, hover):
    d = hover if name == "hover" else flight("step_x", "sense_x0.1", CF_STEP_SIZE="0.1")
    r = est_error(d)
    print(f"\n  {name}: estimate RMS error pos {r['pos'] * 1000:.2f} mm, vel {r['vel'] * 1000:.1f} mm/s, "
          f"att {np.degrees(r['att']):.3f} deg, rates {np.degrees(r['rates']):.3f} deg/s")
    # same bounds as the offline estimator test (RH4.3)
    assert r["pos"] < 0.01 and r["vel"] < 0.05 and r["att"] < 0.02 and r["rates"] < 0.05


def test_RH4_4_controller_uses_the_estimate(hover):
    """The logged error state the controller acted on is the estimate, not the truth."""
    est = np.stack([hover[c] for c in STATE], 1)
    true = np.stack([hover["t" + c] for c in STATE], 1)
    assert np.abs(est - true)[hover["t"] > 1.5].max() > 1e-4
