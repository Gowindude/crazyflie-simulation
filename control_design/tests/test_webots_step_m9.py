"""Webots requirements for step M addendum 4 (claude/REQUIREMENTS.md M9.6 to M9.10): the second-order attitude model
with the gyro rate. Opt-in:
    CF_PROFILE=cf21_vicon CF_WORKERS=2 CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_step_m9.py -s

Phase 1: +5 deg roll and pitch steps in att2 mode (M9.7 sign), identification flights at s = 1, 1/2, 1/3, 1/5, 1/8
(seed 40, `step_seq_lab_att2`, 8-state LQR with the probe, M9.8), which write claude/runs/lab_att2_id.json and
lab_att2_levels.json, and a default-mode hover (M9.6, compared against the same flight from the checkpoint commit,
`claude/runs/m9_ref_default_hover_1.0.csv`, flown from a git worktree of 6cf7c8d).
Phase 2: levels 1/3 and 1/5, seeds 3 to 5 (never used before), each flown with the 10-state model LQR, the level's
second-order oracle and the learner (`always`), 64 s of probing (M9.9 plumbing recompute, M9.10 report).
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
import lab_sysid
from lab_link import sent_command, to_cflib
from learning import MODEL, PROBE, COMPOSITE, FALLBACK
from mismatch import MismatchMonitor
from run_tests import RUNS, load, run_many
from trajectories import SEQ_LAB_SCORE, SEQ_STEPS

FLIGHT = "step_seq_lab_att2"
STEPS = SEQ_STEPS[FLIGHT]
T_PE = 64.0
P = hardware.PROFILES["cf21_vicon"]
M, G = P["mass"], 9.81
ODT = P["lab"]["outer_dt"]
CLEAN = {"CF_STEP_SIZE": None, "CF_ATT_STEP": None, "CF_ATT_STEP2": None, "CF_ATT_TAU": None, "CF_ATT_HOLD": None,
         "CF_LAB_ONBOARD_NOISE": None, "CF_LAB_DELAY_SCALE": None, "CF_LAB_JITTER": None, "CF_LAB_LOSS": None,
         "CF_LAB_OUTAGE": None, "CF_LAB_MASS_SCALE": None, "CF_GUST": None, "CF_SEED": None,
         "CF_LAB_VEL": None, "CF_LAB_ATT_GAIN": None, "CF_LAB_POS_TOL": None, "CF_LEARN": None,
         "CF_KF_THRUST_PATH": None, "CF_LEARN_CORR": None, "CF_LEARN_TPE": None, "CF_LAB_MODEL": None,
         "CF_LAB_SYSID": None, "CF_ATT2_WN": None, "CF_ATT2_ZETA": None}
ID_LEVELS = [1.0, 1 / 2, 1 / 3, 1 / 5, 1 / 8]
# held-out seeds 3 to 5 by default; CF_M9_SEEDS / CF_M9_LEVELS select a dev-seed dry run (e.g. "20" and "3" for 1/3)
LEVELS = [1 / int(g) for g in os.environ.get("CF_M9_LEVELS", "3,5").split(",")]
SEEDS = [int(x) for x in os.environ.get("CF_M9_SEEDS", "3,4,5").split(",")]
KINDS = ["model", "oracle", "oracle8", "learn"]
ATT2 = {"CF_LAB_MODEL": "att2"}


def label(s, kind, seed):
    return f"m9_g{1 / s:g}_{kind}_s{seed}"


def phase1_jobs():
    out = [{"test": t, "label": "m9_sign", "env": dict(CLEAN, **ATT2, CF_ATT_STEP="5.0", CF_ATT_HOLD="1.0", CF_SEED="0")}
           for t in ("att_roll", "att_pitch")]
    for s in ID_LEVELS:
        out.append({"test": FLIGHT, "label": f"m9_sysid_g{1 / s:g}",
                    "env": dict(CLEAN, **ATT2, CF_LAB_SYSID="1", CF_LAB_ATT_GAIN=repr(s), CF_SEED="40",
                                CF_LEARN_TPE=repr(T_PE))})
    out.append({"test": "hover", "label": "m9_default", "env": dict(CLEAN, CF_SEED="0")})
    return out


def identify_from(path):
    d = dict(np.load(path + ".sysid.npz"))
    rows = d["phase"] == PROBE
    return lab_sysid.identify(d["vicon_att"][rows, :2], d["gyro_log"][rows, :2], d["u_sent"][rows, :2],
                              float(d["dt"]), int(d["d"])), d


def att_levels():
    with open(os.path.join(RUNS, "lab_att_levels.json")) as f:
        return json.load(f)["levels"]


def phase2_jobs(levels_id):
    out = []
    lv8 = att_levels()
    for s in LEVELS:
        lv = levels_id[f"{s:.6f}"]
        for seed in SEEDS:
            for kind in KINDS:
                env = dict(CLEAN, **ATT2, CF_LAB_ATT_GAIN=repr(s), CF_SEED=str(seed), CF_LEARN_TPE=repr(T_PE))
                if kind == "oracle":
                    env.update(CF_ATT2_WN=repr(float(lv["wn"])), CF_ATT2_ZETA=repr(float(lv["zeta"])))
                if kind == "oracle8":            # step M 8-state oracle: first-order tau of this level, default estimator
                    env.update(CF_LAB_MODEL=None, CF_ATT_TAU=repr(float(lv8[f"{s:.6f}"]["tau"])))
                if kind == "learn":
                    env["CF_LEARN"] = "always"
                out.append({"test": FLIGHT, "label": label(s, kind, seed), "env": env})
    return out


@pytest.fixture(scope="module")
def runs():
    js = phase1_jobs()
    paths = dict(zip([(j["test"], j["label"]) for j in js], run_many(js)))
    out = {"sign": {t: load(paths[(t, "m9_sign")]) for t in ("att_roll", "att_pitch")},
           "default": load(paths[("hover", "m9_default")]), "sysid": {}}
    levels_id = {}
    for s in ID_LEVELS:
        res, d = identify_from(paths[(FLIGHT, f"m9_sysid_g{1 / s:g}")])
        out["sysid"][s] = (res, d)
        levels_id[f"{s:.6f}"] = dict(res, s=s)
    src = "Webots probing flight, 8-state LQR, att2 estimator chain, seed 40, step M addendum 4 (M9.8)"
    with open(os.path.join(RUNS, "lab_att2_id.json"), "w") as f:
        json.dump(dict(levels_id[f"{1.0:.6f}"], source=src), f, indent=1)
    with open(os.path.join(RUNS, "lab_att2_levels.json"), "w") as f:
        json.dump({"source": src, "levels": levels_id}, f, indent=1)
    out["levels_id"] = levels_id
    js2 = phase2_jobs(levels_id)
    for j, p in zip(js2, run_many(js2)):
        r = {"csv": load(p)}
        if j["env"].get("CF_LEARN") == "always":
            r["npz"] = dict(np.load(p + ".learn.npz"))
            with open(p + ".learn.json") as f:
                r["json"] = json.load(f)
        out[j["label"]] = r
    return out


CASES = [(s, seed) for s in LEVELS for seed in SEEDS]


# ---------- M9.6: defaults unchanged ----------

def test_M9_6_default_hover_bit_identical(runs):
    ref = load(os.path.join(RUNS, "m9_ref_default_hover_1.0.csv"))
    d = runs["default"]
    assert list(ref) == list(d)
    assert all(np.array_equal(ref[c], d[c], equal_nan=True) for c in ref)


# ---------- M9.7: rate sign and kinematics ----------

@pytest.mark.parametrize("test,ang,rate", [("att_roll", "roll", "gyro_x"), ("att_pitch", "pitch", "gyro_y")])
def test_M9_7_gyro_is_the_euler_rate(runs, test, ang, rate):
    """Small-angle Euler kinematics: d(angle)/dt = (signed) body rate. Central difference over +-5 rows (20 ms) of
    the true angle against the logged true gyro (RATE_SIGN applied), through the origin."""
    d = runs["sign"][test]
    t, a, g = d["t"], d[ang], d[rate]
    h = 5
    da = (a[2 * h:] - a[:-2 * h]) / (t[2 * h:] - t[:-2 * h])
    gm = g[h:-h]
    slope = float(da @ gm / (gm @ gm))
    print(f"\n  {test}: d{ang}/dt vs {rate}: slope {slope:.4f}, peak rate {np.abs(gm).max():.3f} rad/s")
    assert abs(slope - 1) <= 0.01


# ---------- M9.8: identification (report) ----------

def test_M9_8_identification_report(runs):
    for s in ID_LEVELS:
        res, d = runs["sysid"][s]
        rows = d["phase"] == PROBE
        true = lab_sysid.identify(d["att_true"][rows, :2], d["rates_true"][rows, :2], d["u_sent"][rows, :2],
                                  float(d["dt"]), 0, measured=False)
        c = lab_lqr.design2(P, runs["levels_id"][f"{1.0:.6f}"]["wn"], runs["levels_id"][f"{1.0:.6f}"]["zeta"])
        Ac, Bc = lab_lqr.continuous_model2(M, res["wn"], res["zeta"])
        Ad, Bd = lab_lqr.zoh(Ac, Bc, ODT)
        rho = np.abs(np.linalg.eigvals(Ad - Bd @ c["K"])).max()
        print(f"\n  s = {s:.3f}: measured wn {res['wn']:.3f} zeta {res['zeta']:.3f} "
              f"(axes {[(round(a['wn'], 2), round(a['zeta'], 3), round(a['a01'], 3), round(a['resid'], 3)) for a in res['axes']]}); "
              f"true-state wn {true['wn']:.3f} zeta {true['zeta']:.3f}; model LQR on this level's identified model rho {rho:.5f}; "
              f"probing rows {int(rows.sum())} of {int(round(T_PE / ODT))}")
        if s == 1.0:                 # the model's identification must have the full probing window
            assert int(rows.sum()) == int(round(T_PE / ODT))


# ---------- M9.9: online plumbing, recomputed ----------

def ctrl_of(r):
    """The design the controller flew (saved by it); test_M9_9_design_recompute ties it to design2."""
    return {k: r["npz"]["ctrl_" + k] for k in ("K", "Ad", "Bd", "Q", "R")} | {"dt": ODT}


@pytest.mark.parametrize("s,seed", CASES)
def test_M9_9_design_recompute(runs, s, seed):
    """The saved design equals design2 at the logged wn, zeta to LAPACK roundoff (Q, R exactly)."""
    r = runs[label(s, "learn", seed)]
    c, ref = ctrl_of(r), lab_lqr.design2(P, r["json"]["wn"], r["json"]["zeta"], pos_tol=r["json"]["pos_tol"])
    assert np.array_equal(c["Q"], ref["Q"]) and np.array_equal(c["R"], ref["R"])
    for k in ("K", "Ad", "Bd"):
        assert np.abs(c[k] - ref[k]).max() <= 1e-12 * np.abs(ref[k]).max(), k


@pytest.mark.parametrize("s,seed", CASES)
def test_M9_9_model_is_the_identified_one(runs, s, seed):
    r = runs[label(s, "learn", seed)]
    idf = runs["levels_id"][f"{1.0:.6f}"]
    assert r["json"]["model"] == "att2" and not r["json"]["sysid"] and not r["json"]["noise_corrected"]
    assert r["json"]["wn"] == idf["wn"] and r["json"]["zeta"] == idf["zeta"]
    assert np.array_equal(np.array(r["json"]["K_tilde"]).shape, (3, 10))


@pytest.mark.parametrize("s,seed", CASES)
def test_M9_9_monitor_recompute(runs, s, seed):
    r = runs[label(s, "learn", seed)]
    d, c = r["npz"], ctrl_of(r)
    mon = MismatchMonitor(x_min=ll.X_MIN, Ad=c["Ad"], Bd=c["Bd"], qh=np.sqrt(np.diag(c["Q"])),
                          rh=np.sqrt(np.diag(c["R"])), yaw_index=None)
    out = np.array([mon.update(x, du) for x, du in zip(d["x"], d["du_m"])], float)
    for i, k in enumerate(("eta2", "den", "x_norm", "anchored")):
        assert np.array_equal(out[:, i], d[k]), k
    assert all(np.array_equal(du, -(c["K"] @ x)) for x, du in zip(d["x"], d["du_m"]))


@pytest.mark.parametrize("s,seed", CASES)
def test_M9_9_switch_step(runs, s, seed):
    r = runs[label(s, "learn", seed)]
    d = r["npz"]
    first = int(np.flatnonzero((d["anchored"] > 0) & (d["x_norm"] > ll.X_MIN))[0])
    assert int(np.flatnonzero(d["phase"] != MODEL)[0]) == first
    assert r["json"]["t_switch"] == d["t"][first]
    assert abs(d["t"][first] - STEPS[0][0]) < 0.02          # DM30: the 0.15 m anchor step anchors at once
    print(f"\n  s = {s:.3f} seed {seed}: learning starts at {d['t'][first]:.3f} s")


@pytest.mark.parametrize("s,seed", CASES)
def test_M9_9_probe_and_sent_command(runs, s, seed):
    r = runs[label(s, "learn", seed)]
    d = r["npz"]
    _, u_tol = ll.tolerances(M, r["json"]["pos_tol"], n=10)
    probe = a1.Probe(seed=seed, amp=ll.AMP, input_tol=u_tol)
    t_sw = r["json"]["t_switch"]
    rows = np.flatnonzero(d["phase"] == PROBE)
    assert len(rows) == len(d["U_rec"]) == int(round(T_PE / ODT))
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
def test_M9_9_learned_gain_and_composite(runs, s, seed):
    r = runs[label(s, "learn", seed)]
    d, c = r["npz"], ctrl_of(r)
    s_tol, u_tol = ll.tolerances(M, r["json"]["pos_tol"], n=10)
    Kt, _ = ll.learn_chains(d["X_rec"], d["U_rec"], c["Q"], c["R"], c["dt"], s_tol, u_tol)
    Kt_online = np.array(r["json"]["K_tilde"])
    assert np.allclose(Kt, Kt_online, rtol=1e-12, atol=0)
    rows = np.flatnonzero(d["phase"] == COMPOSITE)
    for i in rows:
        assert np.array_equal(d["du"][i], d["du_m"][i] - Kt_online @ d["x"][i])
    fb = np.flatnonzero(d["phase"] == FALLBACK)
    if r["json"]["fell_back"] == "safety":
        i = fb[0]
        assert np.abs(d["x"][i, 6:8]).max() > ll.TILT_MAX or d["x_norm"][i] > ll.XQ_MAX
        assert all(np.array_equal(d["du"][j], d["du_m"][j]) for j in fb)
        assert (d["phase"][i:] == FALLBACK).all()
    else:
        assert r["json"]["fell_back"] is None and len(fb) == 0 and len(rows) > 0


@pytest.mark.parametrize("s,seed", CASES)
def test_M9_9_true_state_matches_log(runs, s, seed):
    r = runs[label(s, "learn", seed)]
    d, c = r["npz"], r["csv"]
    idx = np.searchsorted(c["t"], d["t"] - 1e-9)
    truth = np.column_stack([c["x"] - c["x_ref"], c["y"] - c["y_ref"], c["z"] - c["z_ref"], c["tvx"], c["tvy"],
                             c["tvz"], c["roll"], c["pitch"], c["gyro_x"], c["gyro_y"]])[idx]
    assert np.allclose(d["x_true"][:, [2, 5, 6, 7, 8, 9]], truth[:, [2, 5, 6, 7, 8, 9]], atol=2e-6)
    for a, b in ((0, 1), (3, 4)):
        assert np.allclose(np.hypot(d["x_true"][:, a], d["x_true"][:, b]), np.hypot(truth[:, a], truth[:, b]),
                           atol=3e-6)


@pytest.mark.parametrize("s,seed", CASES)
def test_M9_9_estimates_while_probing(runs, s, seed):
    """Reported: estimate error RMS over the probing phase (velocity mm/s, attitude mrad, rate mrad/s)."""
    d = runs[label(s, "learn", seed)]["npz"]
    rows = d["phase"] == PROBE
    err = d["x"][rows] - d["x_true"][rows]
    rms = np.sqrt((err ** 2).mean(0))
    print(f"\n  s = {s:.3f} seed {seed}: velocity {np.round(1000 * rms[3:6], 2)} mm/s, attitude "
          f"{np.round(1000 * rms[6:8], 2)} mrad, rate {np.round(1000 * rms[8:10], 2)} mrad/s")


# ---------- M9.10: paper value (report) ----------

def step_costs(r):
    d = r["csv"]
    m = lab_lqr.design(P, 0.108)
    Q, R = m["Q"], m["R"]
    x = np.column_stack([d["x"] - d["x_ref"], d["y"] - d["y_ref"], d["z"] - d["z_ref"], d["tvx"], d["tvy"],
                         d["tvz"], d["roll"], d["pitch"]])
    du = np.column_stack([d["du_phi"], d["du_theta"], d["du_T"]])
    inst = np.einsum("ti,ij,tj->t", x, Q, x) + np.einsum("ti,ij,tj->t", du, R, du)
    out = []
    for ts, _, _ in STEPS[1:]:
        w = (d["t"] >= ts) & (d["t"] < ts + SEQ_LAB_SCORE)
        out.append(float(inst[w].sum() * P["dt"]))
    return np.array(out)


@pytest.mark.parametrize("s,seed", CASES)
def test_M9_10_paper_value_report(runs, s, seed):
    rs = {k: runs[label(s, k, seed)] for k in KINDS}
    Jm, Jo, Jo8, Jc = (step_costs(rs[k]) for k in KINDS)
    closed = (Jm.sum() - Jc.sum()) / (Jm.sum() - Jo.sum())
    safety = {k: int(r["csv"]["safety"].max()) for k, r in rs.items()}
    print(f"\n  s = {s:.3f} seed {seed}: per scored step J/J_oracle2 model {np.round(Jm / Jo, 3)}, composite "
          f"{np.round(Jc / Jo, 3)}; total model {Jm.sum() / Jo.sum():.3f}, composite {Jc.sum() / Jo.sum():.3f}, "
          f"oracle8 {Jo8.sum() / Jo.sum():.3f}, gap closed {100 * closed:.0f}%, better on {(Jc < Jm).sum()}/4 steps; fallback "
          f"{rs['learn']['json']['fell_back']}; safety trips {safety}")
