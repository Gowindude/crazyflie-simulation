"""Webots requirements for step M addendum 5 (claude/REQUIREMENTS.md M10.1 to M10.7, M10.9): paper steps 2 and 3 on
the att2 model. Needs claude/runs/lab_att2_id.json and lab_att2_levels.json (test_webots_step_m9.py). Opt-in:
    CF_PROFILE=cf21_vicon CF_WORKERS=2 CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_step_m10.py -s

Phase 1 (5 s step flights unless stated, learning off): eta floor (s = 1, x/y/z 0.05, 0.1, 0.2 m, circle, seed 0),
calibration C (s = 1, x/y +-0.15 m, seeds 0 to 2), held-out H (s = 1, x/y +-0.12, +-0.2 m, seed 10), detection
(s = 1/2, 1/3, 1/5, 1/8, x/y +-0.15 m, seed 0), gusts (s = 1 hover, the step L half gust, seeds 0, 1).
xi from C is written to claude/runs/stepM9_xi.json; phase 2: switch mode on step_seq_lab_att2 at s = 1 and 1/3.
"""
import json
import os

import numpy as np
import pytest

import hardware

pytestmark = [
    pytest.mark.skipif(not os.environ.get("CF_WEBOTS_TESTS"), reason="set CF_WEBOTS_TESTS=1"),
    pytest.mark.skipif(hardware.PROFILE_NAME != "cf21_vicon", reason="CF_PROFILE=cf21_vicon only"),
]

import lab_learning as ll
import lab_lqr
import switching as sw
from learning import MODEL
from mismatch import MismatchMonitor
from run_tests import RUNS, load, run_many

P = hardware.PROFILES["cf21_vicon"]
M = P["mass"]
X_MIN = ll.X_MIN
FORCE, DUR = P["gust"]
CLEAN = {"CF_STEP_SIZE": None, "CF_ATT_STEP": None, "CF_ATT_STEP2": None, "CF_ATT_TAU": None, "CF_ATT_HOLD": None,
         "CF_LAB_ONBOARD_NOISE": None, "CF_LAB_DELAY_SCALE": None, "CF_LAB_JITTER": None, "CF_LAB_LOSS": None,
         "CF_LAB_OUTAGE": None, "CF_LAB_MASS_SCALE": None, "CF_GUST": None, "CF_SEED": None,
         "CF_LAB_VEL": None, "CF_LAB_ATT_GAIN": None, "CF_LAB_POS_TOL": None, "CF_LEARN": None,
         "CF_KF_THRUST_PATH": None, "CF_LEARN_CORR": None, "CF_LEARN_TPE": None, "CF_LAB_MODEL": "att2",
         "CF_LAB_SYSID": None, "CF_ATT2_WN": None, "CF_ATT2_ZETA": None}
DET_LEVELS = [1 / 2, 1 / 3, 1 / 5, 1 / 8]
STEPS = [(t, z) for t in ("step_x", "step_y") for z in (0.15, -0.15)]


def J(test, label, **env):
    return {"test": test, "label": label, "env": dict(CLEAN, **{k: str(v) for k, v in env.items()})}


def phase1_jobs():
    out = []
    for t in ("step_x", "step_y", "step_z"):
        out += [J(t, f"m10_floor_{z}", CF_STEP_SIZE=z, CF_SEED=0) for z in (0.05, 0.1, 0.2)]
    out.append(J("circle", "m10_floor", CF_SEED=0))
    out += [J(t, f"m10_C_{z}_s{sd}", CF_STEP_SIZE=z, CF_SEED=sd) for t, z in STEPS for sd in (0, 1, 2)]
    out += [J(t, f"m10_H_{z}", CF_STEP_SIZE=z, CF_SEED=10) for t in ("step_x", "step_y")
            for z in (0.12, -0.12, 0.2, -0.2)]
    out += [J(t, f"m10_det_g{1 / s:g}_{z}", CF_STEP_SIZE=z, CF_SEED=0, CF_LAB_ATT_GAIN=repr(s))
            for s in DET_LEVELS for t, z in STEPS]
    f = ",".join(str(0.5 * v) for v in FORCE)
    out += [J("hover", f"m10_gust_s{sd}", CF_GUST=f"{f},3.0,{DUR}", CF_SEED=sd) for sd in (0, 1)]
    return out


def with_side(p):
    d = load(p)
    side = dict(np.load(p + ".side.npz"))
    return {"csv": d, "side": side}


@pytest.fixture(scope="module")
def runs():
    js = phase1_jobs()
    out = {}
    for j, p in zip(js, run_many(js)):
        out[(j["test"], j["label"])] = with_side(p)
    C = [v["side"] for (t, lab), v in out.items() if lab.startswith("m10_C_")]
    floors = [float(sw.xi_crit_series(d, X_MIN).min()) for d in C]
    xi = sw.calibrate_xi(C, 2.0, X_MIN)
    with open(os.path.join(RUNS, "stepM9_xi.json"), "w") as f:
        json.dump({"xi": xi, "margin": 2.0, "x_min": X_MIN, "floors": floors,
                   "source": "Webots, att2 model, s = 1, x/y +-0.15 m steps, seeds 0 to 2 (DM32)"}, f, indent=1)
    out["xi"], out["floors"] = xi, floors
    js2 = [J("step_seq_lab_att2", f"m10_switch_g{1 / s:g}", CF_LEARN="switch", CF_SEED=0, CF_LAB_ATT_GAIN=repr(s),
             CF_LEARN_TPE=64.0) for s in (1.0, 1 / 3)]
    for j, p in zip(js2, run_many(js2)):
        r = {"csv": load(p), "npz": dict(np.load(p + ".learn.npz"))}
        with open(p + ".learn.json") as f:
            r["json"] = json.load(f)
        out[j["label"]] = r
    return out


def levels():
    with open(os.path.join(RUNS, "lab_att2_levels.json")) as f:
        return json.load(f)["levels"]


def model_of(side):
    """The design the controller flew (saved in the side file), tied to design2 to roundoff."""
    c = {k: side["ctrl_" + k] for k in ("K", "Ad", "Bd", "Q", "R")}
    ref = lab_lqr.design2(P, float(side["wn"]), float(side["zeta"]))
    assert np.array_equal(c["Q"], ref["Q"]) and np.array_equal(c["R"], ref["R"])
    assert all(np.abs(c[k] - ref[k]).max() <= 1e-12 * np.abs(ref[k]).max() for k in ("K", "Ad", "Bd"))
    return c


def keys(prefix):
    return [k for k in phase1_jobs() if k["label"].startswith(prefix)]


# ---------- M10.1: eta-tracking recompute ----------

def test_M10_1_monitor_recompute_every_flight(runs):
    n = 0
    for j in phase1_jobs():
        r = runs[(j["test"], j["label"])]
        lab = j["label"]
        d, c = r["side"], model_of(r["side"])
        mon = MismatchMonitor(x_min=X_MIN, Ad=c["Ad"], Bd=c["Bd"], qh=np.sqrt(np.diag(c["Q"])),
                              rh=np.sqrt(np.diag(c["R"])), yaw_index=None)
        out = np.array([mon.update(x, du) for x, du in zip(d["x"], d["du_m"])], float)
        for i, k in enumerate(("eta2", "den", "x_norm", "anchored")):
            assert np.array_equal(out[:, i], d[k]), (lab, k)
        assert all(np.array_equal(du, -(c["K"] @ x)) for x, du in zip(d["x"], d["du_m"])), lab
        n += 1
    assert n == len(phase1_jobs())


def summary(r):
    d, c = r["side"], r["csv"]
    xc = sw.xi_crit_series(d, X_MIN)
    anch = float((d["anchored"] > 0).sum() * P["lab"]["outer_dt"])
    return f"min xi_crit {xc.min():.3f}, anchored {anch:.2f} s, clamped steps {int(c['clamped'].sum())}, safety {int(c['safety'].max())}"


# ---------- M10.2: eta floor (report) ----------

def test_M10_2_eta_floor_report(runs):
    for j in keys("m10_floor"):
        print(f"\n  {j['test']} {j['label']}: {summary(runs[(j['test'], j['label'])])}")


# ---------- M10.3: xi ----------

def test_M10_3_xi(runs):
    C = [runs[(j["test"], j["label"])]["side"] for j in keys("m10_C_")]
    want = min(float(sw.xi_crit_series(d, X_MIN).min()) for d in C) / 2.0
    assert np.isfinite(want) and runs["xi"] == want
    with open(os.path.join(RUNS, "stepM9_xi.json")) as f:
        assert json.load(f)["xi"] == want
    print(f"\n  xi = {want:.4f} (floors {np.round(runs['floors'], 3)})")


# ---------- M10.4: held-out false alarms (report) ----------

def test_M10_4_held_out_report(runs):
    xi = runs["xi"]
    hits = []
    for j in keys("m10_H_"):
        d = runs[(j["test"], j["label"])]["side"]
        i = sw.switch_index(d, xi, X_MIN)
        hits.append(i is not None)
        print(f"\n  {j['test']} {j['label']}: switch {'at %.3f s' % d['t'][i] if i is not None else 'none'}; "
              f"min xi_crit {sw.xi_crit_series(d, X_MIN).min():.3f}")
    print(f"\n  held-out false alarms: {sum(hits)} of {len(hits)}")


# ---------- M10.5 / M10.6: detection, C2, C4 (report) ----------

def test_M10_5_6_detection_report(runs):
    xi = runs["xi"]
    lv = levels()
    for s in DET_LEVELS:
        o = lv[f"{s:.6f}"]
        ora = lab_lqr.design2(P, o["wn"], o["zeta"])
        W = ora["R"] + ora["Bd"].T @ ora["P"] @ ora["Bd"]
        delays, ratios = [], []
        for t, z in STEPS:
            d = runs[(t, f"m10_det_g{1 / s:g}_{z}")]["side"]
            i = sw.switch_index(d, xi, X_MIN)
            delays.append(None if i is None else float(d["t"][i] - d["t"][sw.anchor_index(d, i)]))
            a = d["anchored"] > 0
            r = sw.definition2_ratio(d["x"][a], d["du_m"][a], d["eta2"][a], ora["K"], W)
            ratios.append(float(np.median(r[np.isfinite(r)])) if np.isfinite(r).any() else float("nan"))
        print(f"\n  s = {s:.3f}: switch delays {delays} (s from anchor), Definition 2 median ratio "
              f"{np.round(ratios, 3)} vs xi {xi:.3f}")


# ---------- M10.7: switch mode ----------

def test_M10_7_switch_mode(runs):
    xi = runs["xi"]
    r1, r3 = runs["m10_switch_g1"], runs["m10_switch_g3"]
    assert r3["json"]["xi"] == xi and r1["json"]["xi"] == xi
    d = r3["npz"]
    i_off = sw.switch_index({k: d[k] for k in ("eta2", "den", "x_norm", "anchored")}, xi, X_MIN)
    i_on = int(np.flatnonzero(d["phase"] != MODEL)[0]) if (d["phase"] != MODEL).any() else None
    print(f"\n  s = 1/3: online switch step {i_on}, offline {i_off}; s = 1: phases seen {sorted(set(r1['npz']['phase']))}")
    assert i_on == i_off and i_on is not None
    print(f"\n  s = 1 switch mode: {'never switched' if (r1['npz']['phase'] == MODEL).all() else 'SWITCHED at %.3f s' % r1['json']['t_switch']}")


# ---------- M10.9: gusts (report) ----------

def test_M10_9_gust_report(runs):
    xi = runs["xi"]
    for j in keys("m10_gust"):
        r = runs[(j["test"], j["label"])]
        i = sw.switch_index(r["side"], xi, X_MIN)
        print(f"\n  {j['label']}: switch {'at %.3f s' % r['side']['t'][i] if i is not None else 'none'}; peak ||x||_Q "
              f"{r['side']['x_norm'].max():.2f}; {summary(r)}")
