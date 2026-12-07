"""Build step 4: excursion sets, mismatch sweep and xi calibration (claude/REQUIREMENTS.md R4.0 to R4.6).

Mismatch is injected in the model: CF_MISMATCH="kx,ky,kz" makes the controller and monitor believe the
inertia is true / k. The Webots plant is untouched, so the k = 1 run is the oracle.

Detection uses gust-free setpoint steps, the closest match to the paper's x0 (the push is over before
the monitor anchors). Gusts are kept as the false-alarm set: on a matched plant a gust enters eta
directly, so they show what one xi costs in false alarms (deviation #11).

xi is fixed once from healthy flights only (set C, matched plant) and written with its provenance to
claude/runs/step4_xi.json. Everything else reads it from there (R4.2).

Usage: python control_design/step4_sweep.py      calibrate xi and print the main switch table
"""
import json
import os

import numpy as np

from design_lqr import DT
from gusts import DEFAULT_FORCE, DEFAULT_DURATION
from mismatch import X_MIN
from run_tests import RUNS, load, run
from switching import DU_COLS, STATE_COLS, calibrate_xi, switch_delay
from trajectories import STEP_TIME

LEVELS = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 5.0, 7.0, 10.0]
TYPES = {
    "rollpitch": lambda k: (k, k, 1.0),
    "roll": lambda k: (k, 1.0, 1.0),
    "yaw": lambda k: (1.0, 1.0, k),
    "rollpitch_inv": lambda k: (1 / k, 1 / k, 1.0),  # model overestimates inertia
}
MARGIN = 2.0
XI_FILE = os.path.join(RUNS, "step4_xi.json")
HELDOUT_SEEDS = range(100, 110)  # R3.6 used 0 to 4
STRESS_FORCE = 0.05              # N, 18% of weight; peak |x|_Q 2.3 / 3.3 at 0.25 / 0.5 s (step 3 sweep)


def gust_case(name, test, force, start, duration):
    gust = ",".join(str(float(v)) for v in [*force, start, duration])
    return {"name": name, "test": test, "env": {"CF_GUST": gust}, "start": start, "axis": None}


def step_case(name, test, size):
    var = "CF_YAW_STEP" if test == "step_yaw" else "CF_STEP_SIZE"
    axis = {"step_x": "pitch", "step_y": "roll", "step_yaw": "yaw"}[test]
    return {"name": name, "test": test, "env": {var: str(size)}, "start": STEP_TIME, "axis": axis}


def calibration_cases():
    """Set C: healthy steps that pick xi. 0.1 m keeps the matched plant unsaturated (W4)."""
    return [step_case("c_x0.1", "step_x", 0.1), step_case("c_y0.1", "step_y", 0.1),
            step_case("c_yaw0.5", "step_yaw", 0.5)]


def heldout_cases():
    """Set H: steps xi was not calibrated on (other sign and size)."""
    return [step_case("h_x-0.1", "step_x", -0.1), step_case("h_y-0.1", "step_y", -0.1),
            step_case("h_x0.05", "step_x", 0.05), step_case("h_y0.05", "step_y", 0.05),
            step_case("h_yaw-0.5", "step_yaw", -0.5), step_case("h_yaw0.25", "step_yaw", 0.25)]


def detection_cases():
    return calibration_cases() + heldout_cases()


def gust_cases():
    """Set G (false alarms, report): the step 3 default gusts and the random held-out gusts."""
    f = np.linalg.norm(DEFAULT_FORCE)
    out = [gust_case("g_hover", "hover", DEFAULT_FORCE, 1.0, DEFAULT_DURATION)]
    for direction in ["+x", "-x", "+y", "+z"]:
        v = np.zeros(3)
        v["xyz".index(direction[1])] = f if direction[0] == "+" else -f
        out.append(gust_case("g_wp" + direction, "waypoints", v, 4.0, DEFAULT_DURATION))
    for seed in HELDOUT_SEEDS:
        rng = np.random.default_rng(seed)
        d = rng.standard_normal(3)
        v = d / np.linalg.norm(d) * f * rng.uniform(0.5, 1.0)
        out.append(gust_case(f"g_{seed}", "waypoints", v, round(float(rng.uniform(1.0, 11.0)), 3), DEFAULT_DURATION))
    return out


def stress_cases():
    """Set S: longer gusts, report only."""
    out = []
    for dur in [0.25, 0.5]:
        out.append(gust_case(f"s_hover_{dur}", "hover", (STRESS_FORCE, 0, 0), 1.0, dur))
        out.append(gust_case(f"s_wp_{dur}", "waypoints", (STRESS_FORCE, 0, 0), 4.0, dur))
    return out


def relevant(case, type_):
    """Does this mismatch type act on the axis this case excites?"""
    axes = {"rollpitch": {"roll", "pitch"}, "rollpitch_inv": {"roll", "pitch"}, "roll": {"roll"}, "yaw": {"yaw"}}
    return case["axis"] in axes[type_]


_memo = {}


def run_case(c, mismatch):
    """Fly one case with the model wrong by `mismatch` (kx, ky, kz). Memoised per process."""
    k = tuple(float(v) for v in mismatch)
    key = (c["name"], c["test"], tuple(sorted(c["env"].items())), k)
    if key not in _memo:
        env = dict(c["env"], CF_MISMATCH=None if k == (1.0, 1.0, 1.0) else ",".join(map(str, k)))
        for n in ("CF_GUST", "CF_STEP_SIZE", "CF_YAW_STEP"):
            env.setdefault(n, None)
        saved = {n: os.environ.get(n) for n in env}
        try:
            for n, v in env.items():
                if v is None:
                    os.environ.pop(n, None)
                else:
                    os.environ[n] = v
            label = "step4_" + c["name"] + "_k" + "_".join(f"{v:g}" for v in k)
            _memo[key] = load(run(c["test"], label=label))
        finally:
            for n, v in saved.items():
                if v is None:
                    os.environ.pop(n, None)
                else:
                    os.environ[n] = v
    return _memo[key]


def saturated_steps(d):
    return int(np.sum((d["w_min"] <= 0) | (d["w_max"] >= 600)))


def calibrate(write=True):
    """xi from set C on the matched plant (D3, deviation #13)."""
    cases = calibration_cases()
    logs = [run_case(c, (1.0, 1.0, 1.0)) for c in cases]
    info = {"xi": calibrate_xi(logs, MARGIN), "margin": MARGIN, "x_min": X_MIN,
            "rule": "min xi_crit over set C on the matched plant, divided by margin",
            "runs": [c["name"] for c in cases], "mismatch": [1.0, 1.0, 1.0]}
    info["floor"] = info["xi"] * MARGIN
    if write:
        os.makedirs(RUNS, exist_ok=True)
        with open(XI_FILE, "w") as f:
            json.dump(info, f, indent=2)
    return info


def load_xi():
    with open(XI_FILE) as f:
        return json.load(f)


if __name__ == "__main__":
    info = calibrate()
    print(f"xi = {info['xi']:.4g} (floor {info['floor']:.4g} / {MARGIN})")
    print("rollpitch switch delay (s) per level", LEVELS)
    for c in detection_cases():
        row = [switch_delay(run_case(c, TYPES["rollpitch"](k)), info["xi"]) for k in LEVELS]
        print(f"  {c['name']:10s} " + "  ".join("  -   " if v is None else f"{v:6.3f}" for v in row))
