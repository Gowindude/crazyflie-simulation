"""Webots requirements for the step L addendum, robustness of the lab baseline (claude/REQUIREMENTS.md L5.2 to
L5.6). Opt-in, slow (about 20 runs, mostly 32 s circles):
    CF_PROFILE=cf21_vicon CF_WORKERS=1 CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_lab_robust.py -s
Uses the identified attitude time constant in claude/runs/lab_att_id.json (test_webots_lab.py writes it).
"""
import os

import numpy as np
import pytest

import hardware

pytestmark = [
    pytest.mark.skipif(not os.environ.get("CF_WEBOTS_TESTS"), reason="set CF_WEBOTS_TESTS=1"),
    pytest.mark.skipif(hardware.PROFILE_NAME != "cf21_vicon", reason="CF_PROFILE=cf21_vicon only"),
]

import lab_lqr
from run_tests import load, run_many, tracking_metrics

P = hardware.PROFILES["cf21_vicon"]
SEEDS = [0, 1, 2]
CLEAN = {"CF_STEP_SIZE": None, "CF_ATT_STEP": None, "CF_ATT_STEP2": None, "CF_ATT_TAU": None,
         "CF_LAB_ONBOARD_NOISE": None, "CF_LAB_DELAY_SCALE": None, "CF_LAB_JITTER": None, "CF_LAB_LOSS": None,
         "CF_LAB_OUTAGE": None, "CF_LAB_MASS_SCALE": None, "CF_GUST": None, "CF_SEED": None,
         "CF_LAB_VEL": "diff", "CF_LAB_ATT_GAIN": None,
         "CF_LAB_POS_TOL": "0.1"}  # step L records: differenced velocity (DM2), 0.1 m tuning (DM8)
OUT_START = 12.0
GUST_HOVER, GUST_CIRCLE = 3.0, 12.0
FORCE, DUR = P["gust"]
MASS_E = [-0.10, -0.05, 0.05, 0.10]


def J(test, label, **env):
    e = dict(CLEAN)
    e.update({k: (None if v is None else str(v)) for k, v in env.items()})
    return {"test": test, "label": label, "env": e}


def jobs():
    out = []
    for scale in (2, 3):
        out += [J("circle", f"lab_rb_delay{scale}_s{s}", CF_LAB_DELAY_SCALE=scale, CF_LAB_JITTER=0.01,
                  CF_LAB_LOSS=0.05, CF_SEED=s) for s in SEEDS]
    out += [J("circle", f"lab_rb_outage{int(g * 1000)}", CF_LAB_OUTAGE=f"{OUT_START},{g}", CF_SEED=0) for g in (0.3, 0.6)]
    for e in MASS_E:
        out += [J("hover", f"lab_rb_mass{e:+.2f}", CF_LAB_MASS_SCALE=1 + e, CF_SEED=0),
                J("step_z", f"lab_rb_mass{e:+.2f}", CF_LAB_MASS_SCALE=1 + e, CF_STEP_SIZE=0.1, CF_SEED=0)]
    for name, k in (("half", 0.5), ("full", 1.0)):
        f = ",".join(str(k * v) for v in FORCE)
        out += [J("hover", f"lab_rb_gust{name}", CF_GUST=f"{f},{GUST_HOVER},{DUR}", CF_SEED=0),
                J("circle", f"lab_rb_gust{name}", CF_GUST=f"{f},{GUST_CIRCLE},{DUR}", CF_SEED=0)]
    return out


@pytest.fixture(scope="module")
def logs():
    js = jobs()
    return {(j["test"], j["label"]): load(p) for j, p in zip(js, run_many(js))}


def err(d):
    return np.sqrt((d["x"] - d["x_ref"])**2 + (d["y"] - d["y_ref"])**2 + (d["z"] - d["z_ref"])**2)


def window(d, a, b):
    return (d["t"] >= a) & (d["t"] < b)


def summary(d):
    m = tracking_metrics(d)
    return (f"RMS {m['rmse_cm']:.2f} cm, max {m['max_err_cm']:.2f} cm, max tilt {m['max_tilt_deg']:.1f} deg, "
            f"clamped {int(d['clamped'].sum())}, saturated {hardware.saturated_steps(d, P)}, "
            f"safety {int(d['safety'].max())}")


@pytest.mark.parametrize("seed", SEEDS)
def test_L5_2_delay_x2_jitter_loss(logs, seed):
    d = logs[("circle", f"lab_rb_delay2_s{seed}")]
    print(f"\n  delay x2 + jitter + 5% loss, seed {seed}: {summary(d)}")
    assert tracking_metrics(d)["rmse_cm"] < 2.0
    assert d["safety"].max() == 0 and hardware.saturated_steps(d, P) == 0


@pytest.mark.parametrize("seed", SEEDS)
def test_L5_3_delay_x3_jitter_loss(logs, seed):
    d = logs[("circle", f"lab_rb_delay3_s{seed}")]
    print(f"\n  delay x3 + jitter + 5% loss, seed {seed}: {summary(d)}")
    assert d["safety"].max() == 0


@pytest.mark.parametrize("gap", [0.3, 0.6])
def test_L5_4_outage(logs, gap):
    d = logs[("circle", f"lab_rb_outage{int(gap * 1000)}")]
    e = err(d)
    end = OUT_START + gap
    after = window(d, end, end + 5)
    back = d["t"][after][np.argmax(e[after] < 0.02)] - end if np.any(e[after] < 0.02) else np.nan
    late = e[window(d, end + 2, end + 5)].max()
    print(f"\n  outage {gap * 1000:.0f} ms at {OUT_START} s: peak error {100 * e[window(d, OUT_START, end + 5)].max():.2f} cm, "
          f"back within 2 cm {back:.2f} s after the gap, max error 2 to 5 s after {100 * late:.2f} cm; {summary(d)}")
    assert d["safety"].max() == 0
    if gap < 0.5:
        assert late < 0.02


@pytest.mark.parametrize("e", MASS_E)
def test_L5_5_trim_offset(logs, e):
    pred = lab_lqr.trim_offset(P, float(logs[("hover", f"lab_rb_mass{e:+.2f}")]["tau_att"][0]), e, pos_tol=0.1)
    h = logs[("hover", f"lab_rb_mass{e:+.2f}")]
    s = logs[("step_z", f"lab_rb_mass{e:+.2f}")]
    off_h = h["z"][window(h, 5, 10)].mean()
    off_s = (s["z"] - s["z_ref"])[window(s, 3.5, 5)].mean()
    print(f"\n  model mass {100 * e:+.0f}%: offset hover {1000 * off_h:+.2f} mm, after z step {1000 * off_s:+.2f} mm, "
          f"predicted {1000 * pred:+.2f} mm; {summary(h)}")
    assert off_h == pytest.approx(pred, rel=0.2)
    assert off_s == pytest.approx(pred, rel=0.2)
    assert h["safety"].max() == 0


@pytest.mark.parametrize("where,t0", [("hover", GUST_HOVER), ("circle", GUST_CIRCLE)])
@pytest.mark.parametrize("size", ["half", "full"])
def test_L5_6_gust(logs, where, t0, size):
    d = logs[(where, f"lab_rb_gust{size}")]
    e = err(d)
    end = t0 + DUR
    base = e[window(d, t0 - 2, t0)].max()
    after = window(d, end, end + 6)
    rec = d["t"][after][np.argmax(e[after] < base + 0.01)] - end if np.any(e[after] < base + 0.01) else np.nan
    late = e[window(d, end + 3, end + 6)].max()
    print(f"\n  {size} gust at {where} {t0} s: peak error {100 * e[after].max():.2f} cm (before {100 * base:.2f}), "
          f"back within 1 cm of before {rec:.2f} s after, max error 3 to 6 s after {100 * late:.2f} cm; {summary(d)}")
    assert d["safety"].max() == 0
    if size == "half":
        # Revised 2026-12-12 (Taran): a half gust needs about 10 deg of lean, so brief
        # clamping is the safety working; clamped steps are reported, not asserted.
        assert not np.isnan(rec) and rec <= 3.0
        assert late < base + 0.01
