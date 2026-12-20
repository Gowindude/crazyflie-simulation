"""Webots requirements for step L, the paper's lab setup (claude/REQUIREMENTS.md L1.3 to L4.5). Opt-in, slow:
    CF_PROFILE=cf21_vicon CF_WORKERS=1 CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_lab.py -s
L0.1 is the existing W1 (CF_PROFILE=ideal, test_webots.py) and RR0_1b (test_webots_rerun.py).

Order matters: the attitude steps (L1.3) feed the identification (L3.1), which writes
claude/runs/lab_att_id.json; the closed-loop flights (L4) read the time constant from it.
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

from firmware import StockFirmware
from lab_link import pack, to_cflib
from run_tests import RUNS, load, run_many, step_metrics, tracking_metrics

P = hardware.PROFILES["cf21_vicon"]
LAB = P["lab"]
DT = P["dt"]
G = 9.81
CLEAN = {"CF_STEP_SIZE": None, "CF_ATT_STEP": None, "CF_ATT_STEP2": None, "CF_ATT_TAU": None,
         "CF_LAB_ONBOARD_NOISE": None, "CF_SEED": None,
         "CF_LAB_VEL": "diff", "CF_LAB_ATT_GAIN": None,
         "CF_LAB_POS_TOL": "0.1"}  # step L records: differenced velocity (DM2), 0.1 m tuning (DM8)
SIZES = [2.0, 5.0, 10.0]
RNG = np.random.default_rng(11)
COMBINED = [tuple(np.round(RNG.uniform(-10, 10, 2), 1)) for _ in range(3)]
ID_PATH = os.path.join(RUNS, "lab_att_id.json")
HOLD = 3.0          # s the attitude setpoint is held; steady state is scored over its last 0.5 s


def steady_error(d, col, deg):
    t = d["t"]
    w = (t >= 1.0 + HOLD - 0.5) & (t < 1.0 + HOLD)
    return abs(np.mean(np.degrees(d[col][w])) - deg)


def att_job(axis, deg, deg2=0.0):
    env = dict(CLEAN, CF_ATT_STEP=deg, CF_ATT_STEP2=deg2, CF_ATT_HOLD=HOLD)
    return {"test": f"att_{axis}", "label": f"lab_att{HOLD:g}_{axis}_{deg:g}_{deg2:g}", "env": env}


def att_jobs():
    jobs = [att_job(a, s * d) for a in ("roll", "pitch") for d in SIZES for s in (1, -1)]
    jobs += [att_job("both", r, p) for r, p in COMBINED]
    return jobs


@pytest.fixture(scope="module")
def att_logs():
    jobs = att_jobs()
    return {j["label"]: load(p) for j, p in zip(jobs, run_many(jobs))}


def response(d, col, deg):
    """Normalised attitude response to the setpoint step at 1 s, while the setpoint is held."""
    t = d["t"]
    w = (t >= 1.0) & (t < 2.0)
    return t[w] - 1.0, np.degrees(d[col][w]) / deg


def rise(tt, y):
    return tt[np.argmax(y >= 0.9)] if np.any(y >= 0.9) else np.nan


def offline_loop(axis, deg):
    """The same firmware port on a linear rigid body with the profile's motor lag, the step arriving after
    the radio delay: the 'offline linear model of the same loop' L1.3 compares Webots against."""
    fw = StockFirmware(P, unlocked_hover=True)
    I = np.array(P["inertia"])
    Mx = hardware.mixer(P)
    a = np.exp(-DT / P["motor_tau"])
    w = np.full(4, hardware.hover_speed(P))
    att, rates, out = np.zeros(3), np.zeros(3), []
    phi = np.radians(deg) if axis == "roll" else 0.0
    th = np.radians(deg) if axis == "pitch" else 0.0
    for k in range(int(2.0 / DT)):
        t = k * DT
        if abs(t - (1.0 + LAB["radio_delay"])) < DT / 2:
            fw.receive(*pack(*to_cflib(phi, th, P["mass"] * G, P)[:4]), t=t)
        elif k % 5 == 0 and t < 1.0:
            fw.receive(*pack(*to_cflib(0, 0, P["mass"] * G, P)[:4]), t=t)
        F = fw.step(t, att, rates)
        w = a * w + (1 - a) * np.sqrt(F / P["k_f"])
        tau = (Mx @ (P["k_f"] * w**2))[1:]
        rates = rates + tau / I * DT
        att = att + rates * DT
        out.append(att.copy())
    out = np.array(out)
    tt = np.arange(len(out)) * DT
    col = 0 if axis == "roll" else 1
    w_ = (tt >= 1.0)
    return tt[w_] - 1.0, np.degrees(out[w_, col]) / deg


# ---------- L1.3: stock attitude loop ----------

@pytest.mark.parametrize("axis", ["roll", "pitch"])
@pytest.mark.parametrize("deg", [s * d for d in SIZES for s in (1, -1)])
def test_L1_3_attitude_steps_tracked(att_logs, axis, deg):
    d = att_logs[att_job(axis, deg)["label"]]
    tt, y = response(d, axis, deg)
    r_w = rise(tt, y)
    r_o = rise(*offline_loop(axis, deg))
    ss = steady_error(d, axis, deg)
    print(f"\n  {axis} {deg:+g} deg: rise {r_w:.3f} s (offline {r_o:.3f}), overshoot {100 * (y.max() - 1):.1f}%, "
          f"steady error {ss:.3f} deg")
    assert ss < 0.5
    assert abs(r_w - r_o) / r_o < 0.2


@pytest.mark.parametrize("rp", COMBINED)
def test_L1_3_combined_steps(att_logs, rp):
    d = att_logs[att_job("both", *rp)["label"]]
    for col, deg in zip(("roll", "pitch"), rp):
        if abs(deg) < 0.5:
            continue
        tt, y = response(d, col, deg)
        ss = steady_error(d, col, deg)
        print(f"\n  combined {rp}: {col} steady error {ss:.3f} deg, rise {rise(tt, y):.3f} s")
        assert ss < 0.5


# ---------- L1.4: signs ----------

def test_L1_4_signs(att_logs):
    dr = att_logs[att_job("roll", 5.0)["label"]]
    dp = att_logs[att_job("pitch", 5.0)["label"]]
    i = np.argmin(abs(dr["t"] - 2.0))
    print(f"\n  +5 deg roll: vy {dr['tvy'][i]:+.3f} m/s; +5 deg pitch: vx {dp['tvx'][i]:+.3f} m/s")
    assert dr["tvy"][i] < -0.05 and abs(dr["tvx"][i]) < 0.02
    assert dp["tvx"][i] > 0.05 and abs(dp["tvy"][i]) < 0.02


# ---------- L1.5: hover thrust (criterion revised 2026-12-11, see REQUIREMENTS) ----------

def test_L1_5_open_loop_hover_trim():
    d = load(run_many([{"test": "hover_open", "label": "lab_hover_open", "env": dict(CLEAN)}])[0])
    t, vz = d["t"], d["tvz"]
    w = t > 0.5
    a = np.polyfit(t[w], vz[w], 1)[0]
    print(f"\n  open-loop hover: mean vertical acceleration {a:+.4f} m/s^2 after 0.5 s, "
          f"sink {100 * d['z'][-1]:.1f} cm over 5 s (start-up drop included)")
    assert abs(a) < 0.05


# ---------- L3.1: identify the attitude loop ----------

def fit_first_order(tt, y):
    """y = 1 - exp(-(t - d)/tau) for t > d: grid over dead time d and tau."""
    best = (np.inf, None, None)
    for d in np.arange(0.0, 0.06, 0.002):
        for tau in np.arange(0.02, 0.5, 0.002):
            m = np.where(tt > d, 1 - np.exp(-(tt - d) / tau), 0.0)
            e = np.sqrt(np.mean((y - m) ** 2))
            if e < best[0]:
                best = (e, d, tau)
    return best


def fit_second_order(tt, y):
    best = (np.inf, None, None)
    for wn in np.arange(4.0, 40.0, 0.25):
        for z in np.arange(0.3, 1.5, 0.02):
            if z < 1:
                wd = wn * np.sqrt(1 - z**2)
                m = 1 - np.exp(-z * wn * tt) * (np.cos(wd * tt) + z / np.sqrt(1 - z**2) * np.sin(wd * tt))
            else:
                r1, r2 = -wn * (z - np.sqrt(z**2 - 1)), -wn * (z + np.sqrt(z**2 - 1))
                m = 1 + (r2 * np.exp(r1 * tt) - r1 * np.exp(r2 * tt)) / (r1 - r2) if r1 != r2 else 1 - (1 + wn * tt) * np.exp(-wn * tt)
            e = np.sqrt(np.mean((y - m) ** 2))
            if e < best[0]:
                best = (e, wn, z)
    return best


@pytest.fixture(scope="module")
def att_id(att_logs):
    rows = []
    for axis in ("roll", "pitch"):
        for deg in (5.0, -5.0):
            tt, y = response(att_logs[att_job(axis, deg)["label"]], axis, deg)
            rows.append((tt, y))
    tt = rows[0][0]
    y = np.mean([r[1] for r in rows], axis=0)
    e1, d1, tau = fit_first_order(tt, y)
    e2, wn, z = fit_second_order(tt, y)
    order = 1 if e1 < 0.10 else 2
    out = {"order": order, "tau": float(tau), "dead_time": float(d1), "fit_err_1": float(e1),
           "wn": float(wn), "zeta": float(z), "fit_err_2": float(e2),
           "source": "mean of roll/pitch +-5 deg steps, Webots, cf21_vicon"}
    with open(ID_PATH, "w") as f:
        json.dump(out, f, indent=1)
    return out


def test_L3_1_identified(att_id):
    print(f"\n  first order: tau {att_id['tau']:.3f} s, dead time {att_id['dead_time']:.3f} s, "
          f"fit error {100 * att_id['fit_err_1']:.1f}%; second order: wn {att_id['wn']:.2f} rad/s, "
          f"zeta {att_id['zeta']:.2f}, fit error {100 * att_id['fit_err_2']:.1f}% -> order {att_id['order']}")
    assert att_id["order"] == 1, "second order needed: lab_lqr supports first order only, extend before L4"


# ---------- L4: closed-loop flights under the outer LQR ----------

def flight_jobs():
    jobs = [{"test": "hover", "label": "oracle_lab_s0", "env": dict(CLEAN, CF_SEED=0)},
            {"test": "hover", "label": "oracle_lab_s0_repeat", "env": dict(CLEAN, CF_SEED=0)}]
    jobs += [{"test": s, "label": "oracle_lab_s0", "env": dict(CLEAN, CF_STEP_SIZE=0.1, CF_SEED=0)}
             for s in ("step_x", "step_y", "step_z")]
    jobs += [{"test": "circle", "label": f"oracle_lab_s{s}", "env": dict(CLEAN, CF_SEED=s)} for s in (0, 1, 2)]
    return jobs


@pytest.fixture(scope="module")
def flights(att_id):
    jobs = flight_jobs()
    return {(j["test"], j["label"]): load(p) for j, p in zip(jobs, run_many(jobs))}


def tilt(d):
    return np.degrees(np.maximum(np.abs(d["roll"]), np.abs(d["pitch"])))


def test_L4_1_hover(flights, att_id):
    d = flights[("hover", "oracle_lab_s0")]
    e = np.sqrt(d["x"]**2 + d["y"]**2 + d["z"]**2)
    sat = hardware.saturated_steps(d)
    print(f"\n  hover (tau_att {d['tau_att'][0]:.3f}): position RMS {1000 * np.sqrt(np.mean(e[d['t'] > 1]**2)):.2f} mm, "
          f"max tilt {tilt(d).max():.2f} deg, saturated {sat}")
    assert d["tau_att"][0] == pytest.approx(att_id["tau"])
    assert tilt(d).max() < 5 and sat == 0 and d["safety"].max() == 0


@pytest.mark.parametrize("test,axis", [("step_x", "x"), ("step_y", "y"), ("step_z", "z")])
def test_L4_2_steps(flights, test, axis):
    d = flights[(test, "oracle_lab_s0")]
    m = step_metrics(d, axis)
    sat = hardware.saturated_steps(d)
    print(f"\n  {test} 0.1 m: rise {m['rise_s']:.2f} s, settle {m['settle_s']:.2f} s, overshoot {m['overshoot_pct']:.1f}%, "
          f"max tilt {tilt(d).max():.1f} deg, saturated {sat}")
    assert m["settle_s"] < 3.0 and sat == 0 and d["safety"].max() == 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_L4_3_circle(flights, seed):
    d = flights[("circle", f"oracle_lab_s{seed}")]
    m = tracking_metrics(d)
    print(f"\n  circle seed {seed}: RMS {m['rmse_cm']:.2f} cm, max {m['max_err_cm']:.2f} cm, max tilt {m['max_tilt_deg']:.1f} deg, "
          f"clamped steps {int(d['clamped'].sum())}, saturated {hardware.saturated_steps(d)}")
    assert d["safety"].max() == 0


# ---------- L2: sensing and radio, measured in flight ----------

def test_L2_1_vicon_noise_and_seed(flights):
    d = flights[("hover", "oracle_lab_s0")]
    lag = int(round(LAB["vicon_latency"] / DT))
    e = d["vic_x"][lag + 50:] - d["x"][50:-lag]
    print(f"\n  Vicon x error RMS {1000 * e.std():.3f} mm (setting {1000 * LAB['vicon_pos_std']:.3f})")
    assert e.std() == pytest.approx(LAB["vicon_pos_std"], rel=0.1)
    r = flights[("hover", "oracle_lab_s0_repeat")]
    assert all(np.array_equal(d[c], r[c], equal_nan=True) for c in d)


@pytest.mark.parametrize("key", [("hover", "oracle_lab_s0"), ("circle", "oracle_lab_s0")])
def test_L2_2_velocity_estimate(flights, key):
    d = flights[key]
    w = d["t"] > 1.0
    e = d["evx"][w] - d["tvx"][w]
    lags = range(0, 40)
    c = [np.dot(d["evx"][w][k:], d["tvx"][w][:len(d["tvx"][w]) - k]) for k in lags]
    print(f"\n  {key[0]}: velocity RMS error {100 * e.std():.2f} cm/s, lag {DT * lags[int(np.argmax(c))] * 1000:.0f} ms")


def test_L2_3_radio_delay(flights):
    d = flights[("hover", "oracle_lab_s0")]
    dl = d["delay"][d["t"] > 0.05]
    assert np.allclose(dl, LAB["radio_delay"], atol=1e-6)


def test_L4_4_no_safety_trigger(flights):
    for k, d in flights.items():
        assert d["safety"].max() == 0, k


def test_L4_5_oracle_logs_saved(flights):
    for test, label in flights:
        assert os.path.exists(os.path.join(RUNS, f"{label}_{test}_1.0.csv"))
