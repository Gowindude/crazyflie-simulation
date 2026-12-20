import csv
import os
import subprocess
import sys

import numpy as np

import hardware
from trajectories import duration

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORLDS = os.path.join(ROOT, "simulator_files", "webots", "worlds")
WEBOTS = r"C:\Program Files\Webots\msys64\mingw64\bin\webots.exe"
RUNS = os.path.join(ROOT, "claude", "runs")
TIMEOUT = 120
# CF_REUSE_LOGS=1: return an existing log for the same label instead of flying again (re-scoring a sweep)
REUSE = os.environ.get("CF_REUSE_LOGS") == "1"

STEPS = ["step_x", "step_y", "step_z", "step_yaw"]
FIG8_SPEEDS = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


SIDE_FILES = (".learn.npz", ".learn.json", ".sysid.npz", ".side.npz")   # step M addenda 4, 5


def run(test, speed=1.0, label="base", env=None, port=1240):
    """Runs one test headless against the real world file, returns the log path.
    env: extra variables for this run on top of os.environ; a value of None removes that variable."""
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, f"{label}_{test}_{speed}.csv")
    if os.path.exists(path):
        if REUSE:
            return path
        os.remove(path)

    full = dict(os.environ)
    for k, v in (env or {}).items():
        if v is None:
            full.pop(k, None)
        else:
            full[k] = str(v)
    # fly into a .part file and rename only once Webots exits, so a killed or timed-out run never leaves a
    # partial log that CF_REUSE_LOGS would later take as finished
    part = path + ".part"
    for f in [part] + [b + x for b in (part, path) for x in SIDE_FILES]:
        if os.path.exists(f):
            os.remove(f)
    full.update(CF_TEST=test, CF_SPEED=str(speed), CF_LOG=part)
    world = os.path.join(WORLDS, hardware.get(full.get("CF_PROFILE", hardware.DEFAULT))["world"])
    subprocess.run([WEBOTS, "--batch", "--mode=fast", "--no-rendering", "--minimize", f"--port={port}", world],
                   env=full, timeout=TIMEOUT + 30 * duration(test, speed), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.replace(part, path)
    for x in SIDE_FILES:                     # controller side files written next to the log (step M5.2)
        if os.path.exists(part + x):
            os.replace(part + x, path + x)
    return path


WORKERS = int(os.environ.get("CF_WORKERS", 3))


def run_many(jobs, workers=WORKERS):
    """Runs independent jobs ({"test", "label", optional "speed", "env"}) on a pool of headless Webots
    instances, each on its own port. Returns the log paths in job order. Keep `workers` small when the
    machine is shared: each instance is one Webots process plus one Python controller."""
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue
    ports = Queue()
    for i in range(workers):
        ports.put(1241 + i)

    def one(j):
        port = ports.get()
        try:
            return run(j["test"], j.get("speed", 1.0), j["label"], j.get("env"), port)
        finally:
            ports.put(port)

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, jobs))


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def step_metrics(d, axis):
    """Overshoot, rise and settling time of a step, measured from the step instant."""
    y, ref = d[axis], d[axis + "_ref"]
    start = np.argmax(ref != 0)
    size = ref[-1]
    t, y = d["t"][start:] - d["t"][start], y[start:] / size

    rise = t[np.argmax(y >= 0.9)] if np.any(y >= 0.9) else np.nan
    outside = np.nonzero(np.abs(y - 1) > 0.02)[0]
    settle = t[outside[-1]] if len(outside) else 0.0
    return {"overshoot_pct": 100 * (y.max() - 1), "rise_s": rise, "settle_s": settle,
            "final_err": abs(y[-1] - 1) * abs(size)}


def tracking_metrics(d):
    e = np.sqrt((d["x"] - d["x_ref"])**2 + (d["y"] - d["y_ref"])**2 + (d["z"] - d["z_ref"])**2)
    tilt = np.degrees(np.maximum(np.abs(d["roll"]), np.abs(d["pitch"])))
    return {"rmse_cm": 100 * np.sqrt(np.mean(e**2)), "max_err_cm": 100 * e.max(),
            "max_tilt_deg": tilt.max(), "w_max": d["w_max"].max(), "w_min": d["w_min"].min()}


if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "base"

    for test in STEPS:
        d = load(run(test, label=label))
        axis = {"step_x": "x", "step_y": "y", "step_z": "z", "step_yaw": "yaw"}[test]
        row = step_metrics(d, axis)
        row.update({k: v for k, v in tracking_metrics(d).items() if k in ("max_tilt_deg", "w_max")})
        print(test, {k: round(float(v), 3) for k, v in row.items()})

    d = load(run("waypoints", label=label))
    print("waypoints", {k: round(float(v), 2) for k, v in tracking_metrics(d).items()})

    for speed in FIG8_SPEEDS:
        d = load(run("fig8", speed, label))
        print(f"fig8 {speed} m/s", {k: round(float(v), 2) for k, v in tracking_metrics(d).items()})
