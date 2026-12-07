"""Build step 2: the eta floor on the matched plant.

Runs the matched (oracle) plant through steps of several sizes, the waypoint course and the
figure-8 sweep, and reports how close each run comes to tripping Eq. 40. Nothing here switches.

xi_crit = sqrt(den / eta2), taken only while anchored and ||x||_Q > x_min (the Eq. 40 guard).
A run trips for any xi above its minimum xi_crit, so the matched plant never trips as long as
xi stays below the smallest xi_crit over every run in this sweep.

Usage: python control_design/eta_floor.py [label]
"""
import os
import sys

import numpy as np

from hardware import saturated_steps
from mismatch import X_MIN
from run_tests import run, load, FIG8_SPEEDS

STEP_SIZES = [0.05, 0.1, 0.2, 0.5]
YAW_SIZES = [0.1, 0.25, 0.5]


def eta_metrics(d, x_min=X_MIN):
    anchored = d["anchored"] > 0
    guard = anchored & (d["x_norm"] > x_min) & (d["eta2"] > 0)
    xi_crit = np.sqrt(d["den"][guard] / d["eta2"][guard])
    i = np.argmin(xi_crit) if len(xi_crit) else None
    return {
        "anchored_s": anchored.sum() * (d["t"][1] - d["t"][0]),
        "max_x_norm": d["x_norm"].max(),
        "max_eta2": d["eta2"].max(),
        "min_xi_crit": xi_crit[i] if i is not None else np.inf,
        "t_min_xi": d["t"][guard][i] if i is not None else np.nan,
        "sat_steps": saturated_steps(d),
    }


def show(name, m):
    print(f"{name:22s} anchored {m['anchored_s']:5.2f}s  max|x| {m['max_x_norm']:6.2f}  "
          f"max eta2 {m['max_eta2']:9.3g}  min xi_crit {m['min_xi_crit']:7.3g} "
          f"at t={m['t_min_xi']:5.2f}  sat steps {m['sat_steps']}")


if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "floor"
    results = {}

    for size in STEP_SIZES:
        os.environ["CF_STEP_SIZE"] = str(size)
        for test in ["step_x", "step_y", "step_z"]:
            name = f"{test} {size} m"
            results[name] = eta_metrics(load(run(test, label=f"{label}{size}")))
            show(name, results[name])
    os.environ["CF_STEP_SIZE"] = "0.5"

    for size in YAW_SIZES:
        os.environ["CF_YAW_STEP"] = str(size)
        name = f"step_yaw {size} rad"
        results[name] = eta_metrics(load(run("step_yaw", label=f"{label}{size}")))
        show(name, results[name])
    os.environ["CF_YAW_STEP"] = "0.5"

    results["waypoints"] = eta_metrics(load(run("waypoints", label=label)))
    show("waypoints", results["waypoints"])
    for speed in FIG8_SPEEDS:
        name = f"fig8 {speed} m/s"
        results[name] = eta_metrics(load(run("fig8", speed, label)))
        show(name, results[name])

    clean = {k: v for k, v in results.items() if v["sat_steps"] == 0}
    worst = min(clean, key=lambda k: clean[k]["min_xi_crit"])
    print(f"\nx_min = {X_MIN}. Over unsaturated runs the matched plant never trips for "
          f"xi < {clean[worst]['min_xi_crit']:.3g} (set by {worst}).")
