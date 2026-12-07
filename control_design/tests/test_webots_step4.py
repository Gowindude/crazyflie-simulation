"""Webots requirements for build step 4 (claude/REQUIREMENTS.md, R4.0 to R4.6). Opt-in, slow:
    CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_step4.py -s
-s prints the reported tables. Logs land in claude/runs/ with a step4_ prefix.
Runs are memoised per pytest session, so each (case, mismatch) flies once.

Detection uses gust-free setpoint steps (sets C and H). Gusts (G, S) are the false-alarm report.
Pass/fail on R4.1b and R4.3 is a finding about the method, not a code bug: if one fails, it is
reported as such, not tuned away (R4.1 and R4.2 forbid changing xi per level).
"""
import os

import numpy as np
import pytest

from design_lqr import design, TRUE_INERTIA, R
from switching import cost, definition2_ratio, switch_delay, switch_index, xi_crit_series
import step4_sweep as sw

pytestmark = [
    pytest.mark.skipif(not os.environ.get("CF_WEBOTS_TESTS"), reason="set CF_WEBOTS_TESTS=1"),
    # these results are tied to the ideal sim (steps 1 to 4, DH7)
    pytest.mark.skipif(os.environ.get("CF_PROFILE") != "ideal", reason="set CF_PROFILE=ideal"),
]

MATCHED = (1.0, 1.0, 1.0)
DETECTION = sw.detection_cases()
SWEEP_TYPES = ["rollpitch", "roll", "yaw", "rollpitch_inv"]
J_TOL = 1.02  # the true-inertia LQR is a u* stand-in to about 1 to 2% in Webots (first run, CLAUDE.md)


@pytest.fixture(scope="module")
def xi():
    sw.calibrate()                     # flies set C on the matched plant, writes the xi file
    return sw.load_xi()["xi"]


def anchors(d):
    return bool((d["anchored"] > 0).any())


# ---------- R4.0 ----------

def test_R4_0c_controller_uses_the_mismatched_model():
    """Logged du is -K_model x (from the logged x), not -K_true x."""
    k = (2.0, 2.0, 1.0)
    d = sw.run_case(sw.calibration_cases()[0], k)
    x = np.stack([d[c] for c in sw.STATE_COLS], 1)
    du = np.stack([d[c] for c in sw.DU_COLS], 1)
    K_m = design(TRUE_INERTIA / np.array(k))[3]
    K_t = design(TRUE_INERTIA)[3]
    # the log has 6 decimals, so x and du are each rounded by up to 5e-7
    tol = 5e-7 * (np.abs(K_m).sum(1) + 1) * 1.01
    assert np.all(np.abs(du - (-x @ K_m.T)) <= tol)
    assert np.any(np.abs(du - (-x @ K_t.T)) > 10 * tol)


def test_R4_0f_saturation_report():
    """Saturation is an assumption gap: report every detection run that clips, do not hide it."""
    print("\n  saturated steps per detection run (only nonzero shown)")
    for type_ in SWEEP_TYPES:
        for c in DETECTION:
            if not sw.relevant(c, type_):
                continue
            for k in sw.LEVELS:
                n = sw.saturated_steps(sw.run_case(c, sw.TYPES[type_](k)))
                if n:
                    print(f"    {type_:14s} {c['name']:10s} k={k:5}: {n}")
    for c in DETECTION:
        assert sw.saturated_steps(sw.run_case(c, MATCHED)) == 0, c["name"]


# ---------- R4.1 / R4.2: one xi, from healthy flights ----------

def test_R4_2_xi_provenance(xi):
    info = sw.load_xi()
    assert info["runs"] == [c["name"] for c in sw.calibration_cases()]
    assert info["mismatch"] == [1.0, 1.0, 1.0]
    assert info["margin"] == sw.MARGIN
    assert info["x_min"] == sw.X_MIN
    assert info["xi"] == sw.calibrate(write=False)["xi"]  # deterministic


@pytest.mark.parametrize("case", sw.heldout_cases(), ids=lambda c: c["name"])
def test_R4_1a_no_false_alarms_on_heldout_steps(xi, case):
    d = sw.run_case(case, MATCHED)
    print(f"\n  {case['name']}: min xi_crit {xi_crit_series(d).min():.3g} vs xi {xi:.3g}")
    assert switch_index(d, xi) is None


def switch_table(xi, type_, cases):
    """{case name: [switch delay, None (no switch) or 'no anchor', per level]}."""
    table = {}
    for c in cases:
        row = []
        for k in sw.LEVELS:
            d = sw.run_case(c, sw.TYPES[type_](k))
            row.append(switch_delay(d, xi) if anchors(d) else "no anchor")
        table[c["name"]] = row
    return table


def print_table(title, table):
    print(f"\n  {title}  levels {sw.LEVELS}")
    for name, row in table.items():
        print(f"    {name:10s} " + "  ".join("  -   " if v is None else (f"{v:6.3f}" if isinstance(v, float) else " n/a  ")
                                         for v in row))


def separation_level(table):
    for i, k in enumerate(sw.LEVELS):
        col = [row[i] for row in table.values() if row[i] != "no anchor"]
        if col and all(v is not None for v in col):
            return k
    return None


@pytest.mark.parametrize("type_", SWEEP_TYPES)
def test_R4_1b_separation_level_exists(xi, type_):
    """Some level at which every detection run on an axis this mismatch acts on switches."""
    table = switch_table(xi, type_, [c for c in DETECTION if sw.relevant(c, type_)])
    print_table(f"{type_} switch delay (s), relevant steps", table)
    k_star = separation_level(table)
    print(f"  k* = {k_star}")
    assert k_star is not None, f"FINDING: no level up to {sw.LEVELS[-1]} separates {type_} mismatch at this xi"


def test_R4_1c_gust_false_alarm_report(xi):
    """With xi from steps, how many healthy gusts would switch (deviation #11)."""
    print(f"\n  gusts on the matched plant, xi = {xi:.3g} (from steps)")
    n = 0
    for c in sw.gust_cases() + sw.stress_cases():
        d = sw.run_case(c, MATCHED)
        i = switch_index(d, xi)
        n += i is not None
        print(f"    {c['name']:12s} min xi_crit {xi_crit_series(d).min():8.3g}  "
              f"{'SWITCHES at %.3f s' % d['t'][i] if i is not None else 'no switch'}")
    print(f"  false alarms: {n} / {len(sw.gust_cases()) + len(sw.stress_cases())}")


# ---------- R4.3: scales with error ----------

def monotone_checks(table):
    for name, row in table.items():
        seen = [(k, v) for k, v in zip(sw.LEVELS, row) if v != "no anchor"]
        switched = [v is not None for _, v in seen]
        first = switched.index(True) if True in switched else len(switched)
        assert all(switched[first:]), f"{name}: switched then stopped switching as k grew ({seen})"
        delays = [v for _, v in seen if v is not None]
        assert all(b <= a + sw.DT for a, b in zip(delays, delays[1:])), f"{name}: delay grew ({seen})"


@pytest.mark.parametrize("type_", SWEEP_TYPES)
def test_R4_3ab_switch_is_monotone_in_mismatch(xi, type_):
    table = switch_table(xi, type_, DETECTION)
    print_table(f"{type_} switch delay (s), all steps", table)
    monotone_checks(table)


def test_R4_3c_matched_plant_never_switches(xi):
    for c in DETECTION:
        assert switch_index(sw.run_case(c, MATCHED), xi) is None, c["name"]


# ---------- R4.5: baselines (LQR-only vs oracle) ----------

def test_R4_5b_oracle_cost_never_worse_and_table():
    print("\n  J over [step, +3 s]: LQR-only at each level / oracle (true-inertia LQR)")
    for type_ in SWEEP_TYPES:
        for c in DETECTION:
            if not sw.relevant(c, type_):
                continue
            J_oracle = cost(sw.run_case(c, MATCHED), c["start"])
            ratios = []
            for k in sw.LEVELS[1:]:
                J = cost(sw.run_case(c, sw.TYPES[type_](k)), c["start"])
                ratios.append(J / J_oracle)
                assert J_oracle <= J * J_TOL, f"{type_} {c['name']} k={k}: oracle {J_oracle:.4g} vs nominal {J:.4g}"
            print(f"    {type_:14s} {c['name']:10s} J_oracle {J_oracle:8.4g}  ratios "
                  + " ".join(f"{r:5.3f}" for r in ratios))


# ---------- R4.6b: Definition 2 ratio, report ----------

def test_R4_6b_definition2_report(xi):
    Ad_t, Bd_t, P_t, K_t = design(TRUE_INERTIA)
    W = R + Bd_t.T @ P_t @ Bd_t
    print(f"\n  Definition 2 ratio |u* - u_m|_W / |eta|_Q while anchored, xi = {xi:.3g}")
    for type_ in SWEEP_TYPES:
        for k in sw.LEVELS[1:]:
            ratios, up_before, up_after, n_before, n_after = [], 0, 0, 0, 0
            for c in DETECTION:
                if not sw.relevant(c, type_):
                    continue
                d = sw.run_case(c, sw.TYPES[type_](k))
                x = np.stack([d[col] for col in sw.STATE_COLS], 1)
                du = np.stack([d[col] for col in sw.DU_COLS], 1)
                r = definition2_ratio(x, du, d["eta2"], K_t, W)
                a = (d["anchored"] > 0) & np.isfinite(r)
                ratios.extend(r[a])
                V = np.einsum("ti,ij,tj->t", x, P_t, x)
                up = np.append(V[1:] > V[:-1], False) & (d["anchored"] > 0)
                i = switch_index(d, xi)
                split = len(V) if i is None else i
                up_before += up[:split].sum()
                n_before += (d["anchored"][:split] > 0).sum()
                up_after += up[split:].sum()
                n_after += (d["anchored"][split:] > 0).sum()
            med = np.median(ratios) if ratios else np.nan
            print(f"    {type_:14s} k={k:5.2f}: median ratio {med:8.3g}  V* rising before switch "
                  f"{up_before}/{n_before}, after {up_after}/{n_after}")
