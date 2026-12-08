"""Webots requirements for step RR part 4, the step 4 rerun on the realistic profile (claude/REQUIREMENTS.md RR4).
Opt-in, slow (about 160 runs; use CF_WORKERS=2 on a busy machine, CF_REUSE_LOGS=1 to re-score existing logs):
    CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_rr4.py -s

Same claims as step 4 (C1 no false alarms from a healthy-only xi, C2 switching scales with the mismatch,
C4 Definition 2), with sensing noise: xi from set C at seeds 0 to 2 (DR3), held-out steps at seeds 10 to 12,
mismatch runs at seed 0 (DR4), trimmed levels (DR6). Definition 2 uses u* = -K* x_hat on the estimate for the
reported ratio (deviation #15); the true-state version is reported alongside.
"""
import os

import numpy as np
import pytest

import hardware
from design_lqr import R, TRUE_INERTIA, design
from switching import cost, definition2_ratio, states, switch_delay, switch_index, xi_crit_series
import step4_sweep as sw

pytestmark = [
    pytest.mark.skipif(not os.environ.get("CF_WEBOTS_TESTS"), reason="set CF_WEBOTS_TESTS=1"),
    pytest.mark.skipif(hardware.PROFILE_NAME != "cf21_lighthouse", reason="realistic profile only"),
]

P = hardware.PROFILE
MATCHED = (1.0, 1.0, 1.0)
LEVELS = sw.levels()
DETECTION = sw.detection_cases()
SWEEP_TYPES = ["rollpitch", "roll", "yaw", "rollpitch_inv"]
J_TOL = 1.02
YAW_SAT_BURST = 0.010  # s: a 0.5 rad yaw step saturates 3 to 4 steps right at the step (0 to 6 ms); allowed
#                        because yaw never sets xi (its min xi_crit is 9 to 16 vs about 2.4 on x/y). Taran 2026-12-08
# Mismatch types whose R4.1b / R4.3 delay criteria are reported, not asserted (Taran 2026-12-08, claude/c2_checks/):
# model overestimates inertia -> eta is bounded by the true motion, so the switch does not speed up with k (a C2
# finding that reproduces on the paper's own MSD), and the 0.05 m steps sit too close to x_min = 1.0 to switch.
REPORTED_ONLY = {"rollpitch_inv"}


def needed_runs():
    """Every (case, mismatch, seed) this file uses, so they can be flown up front on the pool."""
    runs = [(c, MATCHED, s) for c in sw.calibration_cases() for s in sw.CAL_SEEDS]
    runs += [(c, MATCHED, s) for c in sw.heldout_cases() for s in sw.HELDOUT_NOISE_SEEDS]
    runs += [(c, MATCHED, 0) for c in sw.heldout_cases()]
    for type_ in SWEEP_TYPES:
        runs += [(c, sw.TYPES[type_](k), 0) for c in DETECTION if sw.relevant(c, type_) for k in LEVELS[1:]]
    runs += [(c, MATCHED, 0) for c in sw.gust_cases() + sw.stress_cases()]
    return runs


@pytest.fixture(scope="module")
def xi():
    sw.prefetch(needed_runs())
    sw.calibrate(seeds=sw.CAL_SEEDS)
    return sw.load_xi()["xi"]


def run(c, k, seed=0):
    return sw.run_case(c, k, seed)


def anchors(d):
    return bool((d["anchored"] > 0).any())


# ---------- R4.0 ----------

def test_R4_0c_controller_uses_the_mismatched_model(xi):
    """Logged du is -K_model x on the 16-state x (x12 plus lag estimate), not -K_true x."""
    k = (2.0, 2.0, 1.0)
    x, du = states(run(sw.calibration_cases()[0], k))
    K_m = design(TRUE_INERTIA / np.array(k))[3]
    K_t = design(TRUE_INERTIA)[3]
    tol = 5e-7 * (np.abs(K_m).sum(1) + 1) * 1.01
    assert np.all(np.abs(du - (-x @ K_m.T)) <= tol)
    assert np.any(np.abs(du - (-x @ K_t.T)) > 10 * tol)


def saturated_times(d):
    """Times (s) of the steps where any rotor command hit zero or the limit."""
    lim = hardware.w_limit(P)
    return d["t"][(d["w_min"] <= 0) | (d["w_max"] >= lim - 1e-5)]


def test_R4_0f_saturation(xi):
    """Saturation must not touch xi or x/y detection; yaw steps may saturate only in a burst at the step."""
    print("\n  saturated steps per detection run (only nonzero shown)")
    for type_ in SWEEP_TYPES:
        for c in DETECTION:
            if sw.relevant(c, type_):
                for k in LEVELS[1:]:
                    n = sw.saturated_steps(run(c, sw.TYPES[type_](k)))
                    if n:
                        print(f"    {type_:14s} {c['name']:10s} k={k:5}: {n}")
                    if c["axis"] != "yaw":
                        assert n == 0, (type_, c["name"], k)
    for c, _, s in [r for r in needed_runs() if r[1] == MATCHED and r[0]["axis"]]:
        ts = saturated_times(run(c, MATCHED, s)) - c["start"]
        if len(ts):
            print(f"    matched {c['name']} seed {s}: {len(ts)} at {np.round(1000 * ts, 1)} ms after the step")
        if c["axis"] == "yaw":
            assert np.all((ts >= 0) & (ts < YAW_SAT_BURST)), (c["name"], s)
        else:
            assert len(ts) == 0, (c["name"], s)
    # the run that sets xi is unsaturated
    cal = [(c, s) for c in sw.calibration_cases() for s in sw.CAL_SEEDS]
    c, s = min(cal, key=lambda r: xi_crit_series(run(r[0], MATCHED, r[1])).min())
    print(f"    xi is set by {c['name']} seed {s}")
    assert sw.saturated_steps(run(c, MATCHED, s)) == 0


# ---------- R4.2 / RR4.2: one xi from healthy flights, several seeds ----------

def test_R4_2_xi_provenance(xi):
    info = sw.load_xi()
    assert info["runs"] == [c["name"] for c in sw.calibration_cases()]
    assert info["seeds"] == list(sw.CAL_SEEDS)
    assert info["mismatch"] == [1.0, 1.0, 1.0]
    assert info["margin"] == sw.MARGIN and info["x_min"] == sw.X_MIN
    assert info["xi"] == sw.calibrate(write=False, seeds=sw.CAL_SEEDS)["xi"]
    assert sw.xi_file().endswith("stepRR_xi.json")


@pytest.mark.parametrize("seed", sw.HELDOUT_NOISE_SEEDS)
@pytest.mark.parametrize("case", sw.heldout_cases(), ids=lambda c: c["name"])
def test_R4_1a_no_false_alarms_on_heldout_steps(xi, case, seed):
    d = run(case, MATCHED, seed)
    print(f"\n  {case['name']} seed {seed}: min xi_crit {xi_crit_series(d).min():.3g} vs xi {xi:.3g}")
    assert switch_index(d, xi) is None


def switch_table(xi, type_, cases):
    table = {}
    for c in cases:
        row = []
        for k in LEVELS:
            d = run(c, sw.TYPES[type_](k))
            row.append(switch_delay(d, xi) if anchors(d) else "no anchor")
        table[c["name"]] = row
    return table


def print_table(title, table):
    print(f"\n  {title}  levels {LEVELS}")
    for name, row in table.items():
        print(f"    {name:10s} " + "  ".join("  -   " if v is None else (f"{v:6.3f}" if isinstance(v, float) else " n/a  ")
                                         for v in row))


def separation_level(table):
    for i, k in enumerate(LEVELS):
        col = [row[i] for row in table.values() if row[i] != "no anchor"]
        if col and all(v is not None for v in col):
            return k
    return None


def test_RR4_2_per_seed_xi_report(xi):
    """What each single calibration seed would have given, next to the 3-seed minimum (DR3)."""
    print(f"\n  xi (min over seeds {list(sw.CAL_SEEDS)}) = {xi:.3g}")
    for s in sw.CAL_SEEDS:
        xs = sw.calibrate(write=False, seeds=[s])["xi"]
        fa = sum(switch_index(run(c, MATCHED, h), xs) is not None
                 for c in sw.heldout_cases() for h in sw.HELDOUT_NOISE_SEEDS)
        ks = {t: separation_level(switch_table(xs, t, [c for c in DETECTION if sw.relevant(c, t)])) for t in SWEEP_TYPES}
        print(f"    seed {s}: xi {xs:.3g}, held-out false alarms {fa}/18, k* {ks}")


@pytest.mark.parametrize("type_", SWEEP_TYPES)
def test_R4_1b_separation_level_exists(xi, type_):
    table = switch_table(xi, type_, [c for c in DETECTION if sw.relevant(c, type_)])
    print_table(f"{type_} switch delay (s), relevant steps", table)
    k_star = separation_level(table)
    print(f"  k* = {k_star}")
    if type_ in REPORTED_ONLY:
        print(f"  reported only: the 0.05 m steps start at |x|_Q 1.67, just above x_min, see REPORTED_ONLY")
        return
    assert k_star is not None, f"FINDING: no level up to {LEVELS[-1]} separates {type_} mismatch at this xi"


def test_R4_1c_gust_false_alarm_report(xi):
    print(f"\n  gusts on the matched plant, xi = {xi:.3g} (from steps)")
    n = 0
    cases = sw.gust_cases() + sw.stress_cases()
    for c in cases:
        d = run(c, MATCHED)
        i = switch_index(d, xi)
        n += i is not None
        print(f"    {c['name']:12s} min xi_crit {xi_crit_series(d).min():8.3g}  "
              f"{'SWITCHES at %.3f s' % d['t'][i] if i is not None else 'no switch'}")
    print(f"  false alarms: {n} / {len(cases)}")


# ---------- R4.3: scales with error (relevant steps only, DR6) ----------

@pytest.mark.parametrize("type_", SWEEP_TYPES)
def test_R4_3ab_switch_is_monotone_in_mismatch(xi, type_):
    table = switch_table(xi, type_, [c for c in DETECTION if sw.relevant(c, type_)])
    for name, row in table.items():
        seen = [(k, v) for k, v in zip(LEVELS, row) if v != "no anchor"]
        switched = [v is not None for _, v in seen]
        first = switched.index(True) if True in switched else len(switched)
        assert all(switched[first:]), f"{name}: switched then stopped switching as k grew ({seen})"
        delays = [v for _, v in seen if v is not None]
        if type_ in REPORTED_ONLY:
            print(f"\n  {type_} {name} delays (reported only, C2 finding): {np.round(delays, 3)}")
            continue
        assert all(b <= a + sw.DT * (1 + 1e-9) for a, b in zip(delays, delays[1:])), f"{name}: delay grew ({seen})"


def test_R4_3c_matched_plant_never_switches(xi):
    for c, _, s in [r for r in needed_runs() if r[1] == MATCHED and r[0]["axis"]]:
        assert switch_index(run(c, MATCHED, s), xi) is None, (c["name"], s)


# ---------- R4.5b: oracle cost ----------

def test_R4_5b_oracle_cost_never_worse_and_table(xi):
    print("\n  J over [step, +3 s]: LQR-only at each level / oracle (true-inertia LQR), same noise seed")
    for type_ in SWEEP_TYPES:
        for c in DETECTION:
            if not sw.relevant(c, type_):
                continue
            J_oracle = cost(run(c, MATCHED), c["start"])
            ratios = []
            for k in LEVELS[1:]:
                J = cost(run(c, sw.TYPES[type_](k)), c["start"])
                ratios.append(J / J_oracle)
                assert J_oracle <= J * J_TOL, f"{type_} {c['name']} k={k}: oracle {J_oracle:.4g} vs nominal {J:.4g}"
            print(f"    {type_:14s} {c['name']:10s} J_oracle {J_oracle:8.4g}  ratios " + " ".join(f"{r:5.3f}" for r in ratios))


# ---------- RR4.4: Definition 2 on the estimate, true state alongside ----------

def test_RR4_4_definition2_report(xi):
    Ad_t, Bd_t, P_t, K_t = design(TRUE_INERTIA)
    W = R + Bd_t.T @ P_t @ Bd_t
    print(f"\n  Definition 2 ratio |u* - u_m|_W / |eta|_Q while anchored, xi = {xi:.3g}")
    print("  u* on the estimate (pass/fail basis) | u* on the true state (estimator included)")
    for type_ in SWEEP_TYPES:
        for k in LEVELS[1:]:
            r_est, r_true, up_before, up_after, n_before, n_after = [], [], 0, 0, 0, 0
            for c in DETECTION:
                if not sw.relevant(c, type_):
                    continue
                d = run(c, sw.TYPES[type_](k))
                x, du = states(d)
                xt = sw.true_states(d)
                a = d["anchored"] > 0
                re = definition2_ratio(x, du, d["eta2"], K_t, W)
                rt = definition2_ratio(xt, du, d["eta2"], K_t, W)
                r_est.extend(re[a & np.isfinite(re)])
                r_true.extend(rt[a & np.isfinite(rt)])
                V = np.einsum("ti,ij,tj->t", x, P_t, x)
                up = np.append(V[1:] > V[:-1], False) & a
                i = switch_index(d, xi)
                split = len(V) if i is None else i
                up_before += up[:split].sum()
                n_before += a[:split].sum()
                up_after += up[split:].sum()
                n_after += a[split:].sum()
            me = np.median(r_est) if r_est else np.nan
            mt = np.median(r_true) if r_true else np.nan
            print(f"    {type_:14s} k={k:5.2f}: median ratio {me:8.3g} | {mt:8.3g}   V* rising before switch "
                  f"{up_before}/{n_before}, after {up_after}/{n_after}")
