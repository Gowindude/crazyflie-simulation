"""Webots requirements for step M5.2 (claude/REQUIREMENTS.md, step M addendum: M5.2a plumbing, M5.2b paper value;
addendum 2: M7.6 and M7.7, the noise-corrected learner and the KF thrust path, graded at 1/3 and 1/5 on fresh seeds;
addendum 3: flown on `step_seq_lab_long` with 64 s of probing, DM21, DM22, and the M8.4 probe-length recompute).
Opt-in:
    CF_PROFILE=cf21_vicon CF_WORKERS=1 CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_step_m5.py -s

18 runs of `step_seq_lab_long` (78 s, CF_LEARN_TPE=64): levels 1/3 and 1/5 (both graded, DM17), seeds 3 to 5 (DM18; seeds 0 to 2 were
the batch-1 diagnosis data), each flown with the model
LQR (learning off), the level's oracle (LQR on the M1.2 tau, learning off) and the learner (`always`, DM12).
M5.2a recomputes everything the controller did online from the float64 side file it writes, so a failure means
the online code does not do the math it claims.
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

import algorithm1 as a1
import lab_learning as ll
import lab_lqr
from lab_link import sent_command, to_cflib
from learning import MODEL, PROBE, COMPOSITE, FALLBACK
from mismatch import MismatchMonitor
from run_tests import RUNS, load, run_many
from trajectories import SEQ_LAB_SCORE, SEQ_LONG_STEPS

FLIGHT, STEPS, T_PE = "step_seq_lab_long", SEQ_LONG_STEPS, 64.0     # addendum 3 (DM21, DM22)

P = hardware.PROFILES["cf21_vicon"]
M, G = P["mass"], 9.81
CLEAN = {"CF_STEP_SIZE": None, "CF_ATT_STEP": None, "CF_ATT_STEP2": None, "CF_ATT_TAU": None,
         "CF_LAB_ONBOARD_NOISE": None, "CF_LAB_DELAY_SCALE": None, "CF_LAB_JITTER": None, "CF_LAB_LOSS": None,
         "CF_LAB_OUTAGE": None, "CF_LAB_MASS_SCALE": None, "CF_GUST": None, "CF_SEED": None,
         "CF_LAB_VEL": None, "CF_LAB_ATT_GAIN": None, "CF_LAB_POS_TOL": None, "CF_LEARN": None,
         "CF_KF_THRUST_PATH": None, "CF_LEARN_CORR": None, "CF_LEARN_TPE": None}
LEVELS = [1 / 3, 1 / 5]
SEEDS = [3, 4, 5]
KINDS = ["model", "oracle", "learn"]


def level_tau(s):
    with open(os.path.join(RUNS, "lab_att_levels.json")) as f:
        return float(json.load(f)["levels"][f"{s:.6f}"]["tau"])


def label(s, kind, seed):
    return f"m5_g{1 / s:g}_{kind}_s{seed}"


def jobs():
    out = []
    for s in LEVELS:
        for seed in SEEDS:
            for kind in KINDS:
                env = dict(CLEAN, CF_LAB_ATT_GAIN=str(s), CF_SEED=str(seed), CF_LEARN_TPE=repr(T_PE))
                if kind == "oracle":
                    env["CF_ATT_TAU"] = repr(level_tau(s))
                if kind == "learn":
                    env["CF_LEARN"] = "always"
                out.append({"test": FLIGHT, "label": label(s, kind, seed), "env": env})
    return out


@pytest.fixture(scope="module")
def runs():
    js = jobs()
    out = {}
    for j, p in zip(js, run_many(js)):
        r = {"csv": load(p)}
        if j["env"].get("CF_LEARN") == "always":
            r["npz"] = dict(np.load(p + ".learn.npz"))
            with open(p + ".learn.json") as f:
                r["json"] = json.load(f)
        out[j["label"]] = r
    return out


CASES = [(s, seed) for s in LEVELS for seed in SEEDS]


# ---------- M5.2a: online plumbing, recomputed ----------

def ctrl_of(r):
    return lab_lqr.design(P, r["json"]["tau_att"], pos_tol=r["json"]["pos_tol"])


@pytest.mark.parametrize("s,seed", CASES)
def test_M5_2a_monitor_recompute(runs, s, seed):
    r = runs[label(s, "learn", seed)]
    d, c = r["npz"], ctrl_of(r)
    mon = MismatchMonitor(x_min=ll.X_MIN, Ad=c["Ad"], Bd=c["Bd"], qh=np.sqrt(np.diag(c["Q"])),
                          rh=np.sqrt(np.diag(c["R"])), yaw_index=None)
    out = np.array([mon.update(x, du) for x, du in zip(d["x"], d["du_m"])], float)
    for i, k in enumerate(("eta2", "den", "x_norm", "anchored")):
        assert np.array_equal(out[:, i], d[k]), k
    assert all(np.array_equal(du, -(c["K"] @ x)) for x, du in zip(d["x"], d["du_m"]))


@pytest.mark.parametrize("s,seed", CASES)
def test_M5_2a_switch_step(runs, s, seed):
    r = runs[label(s, "learn", seed)]
    d = r["npz"]
    first = int(np.flatnonzero((d["anchored"] > 0) & (d["x_norm"] > ll.X_MIN))[0])
    assert int(np.flatnonzero(d["phase"] != MODEL)[0]) == first
    assert r["json"]["t_switch"] == d["t"][first]
    print(f"\n  s = {s:.3f} seed {seed}: learning starts at {d['t'][first]:.2f} s")


@pytest.mark.parametrize("s,seed", CASES)
def test_M5_2a_probe_and_sent_command(runs, s, seed):
    r = runs[label(s, "learn", seed)]
    d = r["npz"]
    _, u_tol = ll.tolerances(M, r["json"]["pos_tol"])
    probe = a1.Probe(seed=seed, amp=ll.AMP, input_tol=u_tol)
    t_sw = r["json"]["t_switch"]
    rows = np.flatnonzero(d["phase"] == PROBE)
    # M8.4: exactly T_PE / outer_dt probing steps, contiguous from the switch step, ending before the first scored step
    assert r["json"]["t_pe"] == T_PE
    assert len(rows) == len(d["U_rec"]) == int(round(T_PE / P["lab"]["outer_dt"]))
    assert rows[0] == int(np.flatnonzero(d["phase"] != MODEL)[0]) and np.all(np.diff(rows) == 1)
    assert d["t"][rows[-1]] < STEPS[1][0]
    assert np.array_equal(d["X_rec"], d["x"][rows])
    for j, i in enumerate(rows):
        du = d["du_m"][i] + probe(d["t"][i] - t_sw)
        assert np.array_equal(du, d["du"][i])
        ph, th, T = sent_command(to_cflib(du[0], du[1], M * G + du[2], P), P)
        assert np.array_equal(np.array([ph, th, T - M * G]), d["u_sent"][i])
        assert np.array_equal(d["U_rec"][j], d["u_sent"][i] - d["du_m"][i])


@pytest.mark.parametrize("s,seed", CASES)
def test_M5_2a_learned_gain_recompute(runs, s, seed):
    r = runs[label(s, "learn", seed)]
    d, c = r["npz"], ctrl_of(r)
    s_tol, u_tol = ll.tolerances(M, r["json"]["pos_tol"])
    assert r["json"]["noise_corrected"] and r["json"]["kf_thrust_path"]
    noise = ll.noise_model(P, c["K"], s_tol, u_tol)
    Kt, _ = ll.learn_chains(d["X_rec"], d["U_rec"], c["Q"], c["R"], c["dt"], s_tol, u_tol, noise=noise)
    Kt_online = np.array(r["json"]["K_tilde"])
    assert np.allclose(Kt, Kt_online, rtol=1e-12, atol=0)
    rows = np.flatnonzero(d["phase"] == COMPOSITE)
    assert len(rows) > 0
    for i in rows:
        assert np.array_equal(d["du"][i], d["du_m"][i] - Kt_online @ d["x"][i])
    fb = np.flatnonzero(d["phase"] == FALLBACK)
    if r["json"]["fell_back"] == "safety":
        # the trip is exact: at the first fallback step the Vicon tilt or ||x||_Q is past its threshold, and from
        # then on the command is the model's
        i = fb[0]
        att = np.abs(d["x"][i, 6:8] + 0.0)              # att_ref is 0 on the step flights, so x[6:8] is the tilt
        assert att.max() > ll.TILT_MAX or d["x_norm"][i] > ll.XQ_MAX
        assert all(np.array_equal(d["du"][j], d["du_m"][j]) for j in fb)
        assert (d["phase"][i:] == FALLBACK).all()
    else:
        assert r["json"]["fell_back"] is None and len(fb) == 0


@pytest.mark.parametrize("s,seed", CASES)
def test_M5_2a_true_state_matches_log(runs, s, seed):
    """The scoring state in the side file is the CSV's truth at the same instant (to CSV precision)."""
    r = runs[label(s, "learn", seed)]
    d, c = r["npz"], r["csv"]
    idx = np.searchsorted(c["t"], d["t"] - 1e-9)
    truth = np.column_stack([c["x"] - c["x_ref"], c["y"] - c["y_ref"], c["z"] - c["z_ref"], c["tvx"], c["tvy"],
                             c["tvz"], c["roll"], c["pitch"]])[idx]
    assert np.allclose(d["x_true"][:, [2, 5, 6, 7]], truth[:, [2, 5, 6, 7]], atol=2e-6)
    # x, y and their velocities are rotated into the heading frame in the side file, not in the CSV: a rotation
    # preserves the length of each (x, y) pair
    for a, b in ((0, 1), (3, 4)):
        assert np.allclose(np.hypot(d["x_true"][:, a], d["x_true"][:, b]), np.hypot(truth[:, a], truth[:, b]),
                           atol=3e-6)


@pytest.mark.parametrize("s,seed", CASES)
def test_M7_6_kf_velocity_while_probing(runs, s, seed):
    """Reported against the M0.2 5 mm/s bound: KF velocity error RMS per axis over the probing phase."""
    r = runs[label(s, "learn", seed)]
    d = r["npz"]
    rows = d["phase"] == PROBE
    err = d["x"][rows, 3:6] - d["x_true"][rows, 3:6]
    rms = 1000 * np.sqrt((err ** 2).mean(0))
    print(f"\n  s = {s:.3f} seed {seed}: KF velocity error while probing (mm/s RMS, heading frame) {np.round(rms, 2)}")


# ---------- M5.2b / M7.7: it helps at 1/3 and 1/5 ----------

def step_costs(r):
    """J per scored step from the CSV with the same formula for every run: sum of x'Qx + du'R du over the
    3 s after each later step, true state, 2 ms rows."""
    d = r["csv"]
    m = lab_lqr.design(P, 0.108)
    Q, R = m["Q"], m["R"]
    x = np.column_stack([d["x"] - d["x_ref"], d["y"] - d["y_ref"], d["z"] - d["z_ref"], d["tvx"], d["tvy"],
                         d["tvz"], d["roll"], d["pitch"]])
    du = np.column_stack([d["du_phi"], d["du_theta"], d["du_T"]])
    inst = np.einsum("ti,ij,tj->t", x, Q, x) + np.einsum("ti,ij,tj->t", du, R, du)
    dt = P["dt"]
    out = []
    for ts, _, _ in STEPS[1:]:
        w = (d["t"] >= ts) & (d["t"] < ts + SEQ_LAB_SCORE)
        out.append(float(inst[w].sum() * dt))
    return np.array(out)


@pytest.mark.parametrize("s,seed", CASES)
def test_M5_2b_composite_helps(runs, s, seed):
    rs = {k: runs[label(s, k, seed)] for k in KINDS}
    for k, r in rs.items():
        assert r["csv"]["safety"].max() == 0, k
    Jm, Jo, Jc = (step_costs(rs[k]) for k in KINDS)
    t_comp = rs["learn"]["npz"]["t"][np.flatnonzero(rs["learn"]["npz"]["phase"] == COMPOSITE)[0]]
    closed = (Jm.sum() - Jc.sum()) / (Jm.sum() - Jo.sum())
    print(f"\n  s = {s:.3f} seed {seed}: composite from {t_comp:.2f} s; per scored step J/J_oracle: "
          f"model {np.round(Jm / Jo, 3)}, composite {np.round(Jc / Jo, 3)}; total model {Jm.sum() / Jo.sum():.3f}, "
          f"composite {Jc.sum() / Jo.sum():.3f}, gap closed {100 * closed:.0f}%, "
          f"K~ {np.round(np.array(rs['learn']['json']['K_tilde'])[ll_mask()], 3)}")
    assert rs["learn"]["json"]["fell_back"] is None           # DM17: a fallback fails M5.2b
    assert t_comp < STEPS[1][0]
    assert (Jc < Jm).all()
    assert closed >= 0.5


def ll_mask():
    m = np.zeros((3, 8), bool)
    for idx, inp in ll.CHAINS.values():
        m[inp, idx] = True
    return m
