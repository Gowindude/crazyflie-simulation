"""Webots requirements for step RR part 2, the eta floor rerun on the realistic profile (claude/REQUIREMENTS.md
RR2). Opt-in:  CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_rr2.py -s
Ideal-sim numbers for comparison are read from the committed step 2 logs (label floor) when present.
"""
import os

import numpy as np
import pytest

import hardware
from eta_floor import eta_metrics, floor_jobs, seed_jobs
from run_tests import RUNS, load, run_many

pytestmark = [
    pytest.mark.skipif(not os.environ.get("CF_WEBOTS_TESTS"), reason="set CF_WEBOTS_TESTS=1"),
    pytest.mark.skipif(hardware.PROFILE_NAME != "cf21_lighthouse", reason="realistic profile only"),
]


def fly(jobs):
    paths = run_many(list(jobs.values()))
    return {k: eta_metrics(load(p)) for k, p in zip(jobs, paths)}


@pytest.fixture(scope="module")
def floor():
    return fly(floor_jobs("rr2floor"))


def ideal(job):
    """The same case from the ideal sim's step 2 logs, if they exist."""
    path = os.path.join(RUNS, f"{job['label'].replace('rr2floor', 'floor')}_{job['test']}_{job.get('speed', 1.0)}.csv")
    return eta_metrics(load(path)) if os.path.exists(path) else None


def test_RR2_1_floor_table(floor):
    jobs = floor_jobs("rr2floor")
    print("\n  case                 anchored  max|x|_Q  min xi_crit (realistic)  sat   | ideal min xi_crit")
    for name, m in floor.items():
        i = ideal(jobs[name])
        print(f"  {name:20s} {m['anchored_s']:6.2f}s  {m['max_x_norm']:7.2f}  {m['min_xi_crit']:12.3g}  "
              f"{m['sat_steps']:9d}   | {i['min_xi_crit']:.3g}" if i else
              f"  {name:20s} {m['anchored_s']:6.2f}s  {m['max_x_norm']:7.2f}  {m['min_xi_crit']:12.3g}  {m['sat_steps']:9d}   | -")
    clean = {k: v for k, v in floor.items() if v["sat_steps"] == 0}
    worst = min(clean, key=lambda k: clean[k]["min_xi_crit"])
    print(f"  unsaturated floor: xi_crit {clean[worst]['min_xi_crit']:.3g}, set by {worst}")


@pytest.mark.parametrize("name", [f"fig8 {s} m/s" for s in [0.25, 0.5, 1.0]])
def test_RR2_2_envelope_never_anchors(floor, name):
    """Realistic envelope is fig8 <= 1.0 m/s (deviation #10): 1.5 m/s anchors 7.4 s at xi_crit 0.04 here."""
    m = floor[name]
    print(f"\n  {name}: anchored {m['anchored_s']:.2f} s, max |x|_Q {m['max_x_norm']:.2f}")
    assert m["anchored_s"] == 0


def test_RR2_2_waypoints_anchor_but_stay_above_the_step_floor(floor):
    """Finding: the waypoint course anchors briefly on the realistic drone, but its xi_crit stays above the
    calibration steps' floor, so it cannot switch before a healthy step would."""
    m, step = floor["waypoints"], min(floor["step_x 0.1 m"]["min_xi_crit"], floor["step_y 0.1 m"]["min_xi_crit"])
    print(f"\n  waypoints: anchored {m['anchored_s']:.2f} s, min xi_crit {m['min_xi_crit']:.3g} vs step floor {step:.3g}")
    assert m["min_xi_crit"] > step


def test_RR2_3_noise_floor_across_seeds():
    res = fly(seed_jobs("rr2"))
    for case in ["step_x 0.1 m", "step_yaw 0.5 rad"]:
        v = np.array([m["min_xi_crit"] for k, m in res.items() if k.startswith(case)])
        print(f"\n  {case}: min xi_crit per seed {np.round(v, 3)}, spread (max/min) {v.max() / v.min():.3f}")
        assert np.all(np.isfinite(v)), f"{case}: some seed never reached the Eq. 40 guard"
