"""Gust sizing table (R3.3): peak ||x||_Q, saturation and min xi_crit for gusts at hover.

Usage: python control_design/gust_sweep.py
"""
import os

from design_lqr import m, g
from eta_floor import eta_metrics
from run_tests import load, run

MAGNITUDES = [0.02, 0.05, 0.1, 0.15]  # N, along +x
DURATIONS = [0.05, 0.1, 0.25, 0.5]  # s
START = 1.0

if __name__ == "__main__":
    print(f"weight = {m * g:.3f} N")
    for f in MAGNITUDES:
        for dur in DURATIONS:
            os.environ["CF_GUST"] = f"{f},0,0,{START},{dur}"
            r = eta_metrics(load(run("hover", label=f"gustsize_{f}_{dur}")))
            print(f"{f:6.3f} N ({100 * f / (m * g):4.1f}% weight) for {dur:4.2f} s: "
                  f"peak |x|_Q {r['max_x_norm']:5.2f}  min xi_crit {r['min_xi_crit']:8.3g}  "
                  f"sat steps {r['sat_steps']}")
    os.environ.pop("CF_GUST")
