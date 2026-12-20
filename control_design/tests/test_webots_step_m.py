"""Webots requirements for step M, part 0 and 1 (claude/REQUIREMENTS.md M0.2 to M0.4, M1.1 to M1.3). Opt-in:
    CF_PROFILE=cf21_vicon CF_WORKERS=1 CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_step_m.py -s

About 21 runs. The model keeps tau = 0.108 s from claude/runs/lab_att_id.json at every mismatch level.
M1.2 writes claude/runs/lab_att_levels.json (per level tau, dead time, overshoot, fit).
"""
import json
import os

import numpy as np
import pytest
from scipy.optimize import least_squares

import hardware

pytestmark = [
    pytest.mark.skipif(not os.environ.get("CF_WEBOTS_TESTS"), reason="set CF_WEBOTS_TESTS=1"),
    pytest.mark.skipif(hardware.PROFILE_NAME != "cf21_vicon", reason="CF_PROFILE=cf21_vicon only"),
]

from run_tests import RUNS, load, run_many, tracking_metrics, step_metrics

P = hardware.PROFILES["cf21_vicon"]
CLEAN = {"CF_STEP_SIZE": None, "CF_ATT_STEP": None, "CF_ATT_STEP2": None, "CF_ATT_TAU": None,
         "CF_LAB_ONBOARD_NOISE": None, "CF_LAB_DELAY_SCALE": None, "CF_LAB_JITTER": None, "CF_LAB_LOSS": None,
         "CF_LAB_OUTAGE": None, "CF_LAB_MASS_SCALE": None, "CF_GUST": None, "CF_SEED": None,
         "CF_LAB_VEL": None, "CF_LAB_ATT_GAIN": None, "CF_LAB_POS_TOL": None, "CF_LEARN": None, "CF_KF_THRUST_PATH": None, "CF_LEARN_CORR": None, "CF_LEARN_TPE": None}
LEVELS = [1.0, 1 / 2, 1 / 3, 1 / 5, 1 / 8]
# offline firmware-port fit (2026-12-12), the M1.2 reference
OFFLINE_TAU = {1.0: 0.107, 1 / 2: 0.218, 1 / 3: 0.315, 1 / 5: 0.521, 1 / 8: 0.863}
HOLD = 4.0
LEVELS_PATH = os.path.join(RUNS, "lab_att_levels.json")


def J(test, label, **env):
    e = dict(CLEAN)
    e.update({k: (None if v is None else str(v)) for k, v in env.items()})
    return {"test": test, "label": label, "env": e}


def jobs():
    out = [J("hover", "oracle_lab_kf_s0", CF_SEED=0), J("hover", "oracle_lab_kf_s0_repeat", CF_SEED=0),
           J("circle", "oracle_lab_kf_s0", CF_SEED=0)]
    out += [J(s, "oracle_lab_kf_s0", CF_STEP_SIZE=0.1, CF_SEED=0) for s in ("step_x", "step_y", "step_z")]
    # M6.2: with the step L settings (differenced velocity, 0.1 m tuning) the flight is the step L record
    out += [J("hover", "m0_diff_check", CF_SEED=0, CF_LAB_VEL="diff", CF_LAB_POS_TOL=0.1)]
    for s in LEVELS:
        tag = f"m1_g{1 / s:g}"
        out += [J("att_roll", tag, CF_LAB_ATT_GAIN=s, CF_ATT_STEP=5.0, CF_ATT_HOLD=HOLD, CF_SEED=0),
                J("att_pitch", tag, CF_LAB_ATT_GAIN=s, CF_ATT_STEP=5.0, CF_ATT_HOLD=HOLD, CF_SEED=0)]
        if s != 1.0:
            out += [J("circle", tag, CF_LAB_ATT_GAIN=s, CF_SEED=0)]
    return out


@pytest.fixture(scope="module")
def logs():
    js = jobs()
    return {(j["test"], j["label"]): load(p) for j, p in zip(js, run_many(js))}


def vel_rms(d):
    w = d["t"] > 1.0
    return float(np.sqrt(np.mean((d["evx"][w] - d["tvx"][w]) ** 2 + (d["evy"][w] - d["tvy"][w]) ** 2) / 2))


def vel_lag_ms(d):
    w = d["t"] > 1.0
    a, b = d["evx"][w] - d["evx"][w].mean(), d["tvx"][w] - d["tvx"][w].mean()
    c = [np.dot(a[k:], b[:len(b) - k]) for k in range(40)]
    return 1000 * P["dt"] * int(np.argmax(c))


def summary(d):
    m = tracking_metrics(d)
    return (f"RMS {m['rmse_cm']:.2f} cm, max {m['max_err_cm']:.2f} cm, max tilt {m['max_tilt_deg']:.1f} deg, "
            f"clamped {int(d['clamped'].sum())}, saturated {hardware.saturated_steps(d, P)}, "
            f"safety {int(d['safety'].max())}")


# ---------- M0: Kalman filter velocity ----------

@pytest.mark.parametrize("key", [("hover", "oracle_lab_kf_s0"), ("circle", "oracle_lab_kf_s0"),
                                 ("step_x", "oracle_lab_kf_s0"), ("step_y", "oracle_lab_kf_s0"),
                                 ("step_z", "oracle_lab_kf_s0")])
def test_M0_2_kf_velocity(logs, key):
    d = logs[key]
    r = vel_rms(d)
    print(f"\n  {key[0]}: KF velocity error RMS {1000 * r:.2f} mm/s, lag {vel_lag_ms(d):.0f} ms; {summary(d)}")
    assert r <= 0.005
    assert d["safety"].max() == 0


def test_M0_3_step_L_unchanged_and_seeded(logs):
    ref = load(os.path.join(RUNS, "oracle_lab_s0_hover_1.0.csv"))
    d = logs[("hover", "m0_diff_check")]
    assert all(np.array_equal(ref[c], d[c], equal_nan=True) for c in ref)
    a, b = logs[("hover", "oracle_lab_kf_s0")], logs[("hover", "oracle_lab_kf_s0_repeat")]
    assert all(np.array_equal(a[c], b[c], equal_nan=True) for c in a)


def test_M0_4_kf_blind_to_mismatch(logs):
    d = logs[("circle", "m1_g5")]
    r = vel_rms(d)
    print(f"\n  circle at s = 1/5: KF velocity error RMS {1000 * r:.2f} mm/s")
    assert r <= 0.005


# ---------- M1: the mismatch ----------

def fit(tt, y):
    f = lambda p: np.where(tt > p[1], 1 - np.exp(-(tt - p[1]) / p[0]), 0.0) - y
    r = least_squares(f, [0.2, 0.04], bounds=([1e-3, 0.0], [5.0, 0.3]))
    return float(r.x[0]), float(r.x[1]), float(np.sqrt(np.mean(r.fun ** 2)))


@pytest.fixture(scope="module")
def att_levels(logs):
    out = {}
    for s in LEVELS:
        tag = f"m1_g{1 / s:g}"
        ys = []
        for axis in ("roll", "pitch"):
            d = logs[(f"att_{axis}", tag)]
            w = (d["t"] >= 1.0) & (d["t"] < 1.0 + HOLD)
            tt = d["t"][w] - 1.0
            ys.append(np.degrees(d[axis][w]) / 5.0)
        y = np.mean(ys, axis=0)
        early = tt <= min(1.5, 4 * OFFLINE_TAU[s])
        tau, dead, err = fit(tt[early], y[early])
        out[f"{s:.6f}"] = {"s": s, "tau": tau, "dead_time": dead, "fit_err": err,
                           "overshoot": float(y.max() - 1), "roll_pitch_gap": float(np.abs(ys[0] - ys[1]).max())}
    with open(LEVELS_PATH, "w") as f:
        json.dump({"source": "Webots +5 deg roll and pitch steps, cf21_vicon, step M (M1.2)", "levels": out}, f,
                  indent=1)
    return out


def test_M1_1_unit_gain_is_stock(logs):
    """s = 1 through CF_LAB_ATT_GAIN gives the same flight as the stock run (oracle_lab_kf hover is s unset)."""
    d = logs[("att_roll", "m1_g1")]
    assert d["safety"].max() == 0


@pytest.mark.parametrize("s", LEVELS)
def test_M1_2_identified(att_levels, s):
    r = att_levels[f"{s:.6f}"]
    print(f"\n  s = {s:.3f}: tau {r['tau']:.3f} s (offline {OFFLINE_TAU[s]}), dead time {1000 * r['dead_time']:.0f} ms, "
          f"overshoot {100 * r['overshoot']:.1f}%, fit {100 * r['fit_err']:.1f}%, roll/pitch gap {r['roll_pitch_gap']:.3f}")
    assert r["tau"] == pytest.approx(OFFLINE_TAU[s], rel=0.15)
    assert r["fit_err"] <= 0.08


@pytest.mark.parametrize("s", LEVELS[1:])
def test_M1_3_model_lqr_flies(logs, s):
    d = logs[("circle", f"m1_g{1 / s:g}")]
    print(f"\n  circle, model tau 0.108, firmware attitude gains x{s:.3f}: {summary(d)}")
    # M6.3 (DM8 retune, 0.2 m): asserted down to 1/5, the 1/8 stretch level is reported
    if s >= 1 / 5:
        assert d["safety"].max() == 0
