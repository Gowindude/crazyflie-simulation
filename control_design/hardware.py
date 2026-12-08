"""Hardware profiles (step R, claude/REQUIREMENTS.md). One source of truth for the plant constants the
controller's model is built from, the world/proto the plant runs in, and the control rate.

CF_PROFILE selects one; the default is the conservative realistic case. Each profile's proto must match
it exactly (tests/test_hardware.py parses the Webots files), so plant and model only differ on purpose.

- ideal: the original sim (Webots-scale motors, 125 Hz). Kept so steps 1 to 4 stay reproducible (DH7).
- cf21_lighthouse: Crazyflie 2.1 brushed + Lighthouse deck. Sources: firmware platform_defaults_cf2.h
  (THRUST2TORQUE, THRUST_MAX), Bitcraze product pages (mass, deck), kidyco (k_f, max rotor speed),
  Forster 2015 (inertia).
"""
import os

import numpy as np

G = 9.81
FORSTER_INERTIA = (1.65717e-05, 1.66556e-05, 2.92617e-05)

PROFILES = {
    "ideal": {
        "mass": 0.0282, "arm": 0.031, "inertia": FORSTER_INERTIA,
        "k_f": 4e-05, "k_m": 2.4e-06, "w_max": 600, "thrust_cap": None,
        "motor_tau": 0.0, "dt": 0.008, "sensing": None,
        "world": "crazyflie_world_ideal.wbt", "proto": "CrazyflieIdeal.proto",
        # default gust (force N, duration s): peak |x|_Q 2.14 at hover (step 3, R3.3)
        "gust": ((0.15, 0.0, 0.0), 0.05),
    },
    "cf21_lighthouse": {
        "mass": 0.0317,                 # 29 g + 2.7 g Lighthouse deck (DH2)
        "arm": 0.0325,                  # 0.046 m centre to motor, X layout
        "inertia": FORSTER_INERTIA,     # no deck-corrected values published
        "k_f": 2.02e-08,                # N/(rad/s)^2
        "k_m": 1.4847e-10,              # 0.00735 * k_f (firmware THRUST2TORQUE)
        "w_max": 2760,                  # rad/s, physical
        "thrust_cap": 0.12,             # N per motor, firmware THRUST_MAX under battery compensation (DH1)
        "motor_tau": 0.070,             # s, first-order rotor lag (65 to 73 ms measured, arXiv 2404.07837)
        "dt": 0.002,                    # 500 Hz control (DH3)
        # Sensing (RH4). Controller sees only the estimator's output. None = perfect state (ideal profile).
        "sensing": {
            "gyro_nd": 0.014,           # deg/s/sqrt(Hz), BMI088 datasheet
            "gyro_lpf": 80.0,           # Hz, firmware 2nd-order low-pass
            "acc_nd": 175e-6,           # g/sqrt(Hz), BMI088 datasheet
            "acc_lpf": 30.0,            # Hz, firmware 2nd-order low-pass
            "pos_rate": 50.0,           # Hz, Lighthouse v2 (measured 34 +- 18)
            "pos_std": 0.0007,          # m per axis, Lighthouse v2 EKF jitter (arXiv 2104.11523)
            "pos_latency": 0.010,       # s, NOT published, assumed (DH5); measure on hardware
            "att_ref_std": 0.01,        # rad, attitude reference noise, assumed (low confidence)
            "att_crossover": 1.0,       # Hz, complementary filter crossover, assumed (low confidence)
        },
        "world": "crazyflie_world.wbt", "proto": "Crazyflie.proto",
        # default gust re-sized at T/W 1.54 (step RR, RR3.1): peak |x|_Q 3.04 at hover, no saturation
        "gust": ((0.15, 0.0, 0.0), 0.1),
    },
}
DEFAULT = "cf21_lighthouse"


def get(name):
    if name not in PROFILES:
        raise ValueError(f"unknown CF_PROFILE {name!r}, choose from {list(PROFILES)}")
    return PROFILES[name]


PROFILE_NAME = os.environ.get("CF_PROFILE", DEFAULT)
PROFILE = get(PROFILE_NAME)


def mixer(p):
    """[F, taux, tauy, tauz] = M @ [F1..F4] for this motor layout."""
    d, ratio = p["arm"], p["k_m"] / p["k_f"]
    M = np.zeros((4, 4))
    M[0, :] = 1
    M[1] = [-d, -d, d, d]
    M[2] = [-d, d, d, -d]
    M[3] = [ratio, -ratio, ratio, -ratio]
    return M


def allocator(p):
    """allocate(F, taux, tauy, tauz) -> (rotor speeds w, unclipped motor thrusts F_i).
    Thrusts are clipped to [0, thrust_cap] (or rotor speed to w_max when there is no cap)."""
    Minv = np.linalg.inv(mixer(p))
    k_f, w_max, cap = p["k_f"], p["w_max"], p["thrust_cap"]

    def allocate(F, taux, tauy, tauz):
        F_i = Minv @ np.array([F, taux, tauy, tauz])
        w_i = np.sqrt(np.clip(F_i, 0, cap) / k_f)
        return np.clip(w_i, 0, w_max), F_i

    return allocate


def thrust_to_weight(p):
    per_motor = p["thrust_cap"] if p["thrust_cap"] else p["k_f"] * p["w_max"] ** 2
    return 4 * per_motor / (p["mass"] * G)


def hover_speed(p):
    """Rotor speed at trim: each rotor carries a quarter of the weight."""
    return (p["mass"] * G / (4 * p["k_f"])) ** 0.5


def w_limit(p):
    """Highest rotor speed the allocation can command: the thrust cap if there is one, else w_max."""
    return (p["thrust_cap"] / p["k_f"]) ** 0.5 if p["thrust_cap"] else float(p["w_max"])


def saturated_steps(d, p=None):
    """Steps in a log where any rotor command hit zero or the limit (log has 6 decimals, hence the margin)."""
    import numpy as np
    lim = w_limit(PROFILE if p is None else p)
    return int(np.sum((d["w_min"] <= 0) | (d["w_max"] >= lim - 1e-5)))
