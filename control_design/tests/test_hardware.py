"""Offline requirements for step R, hardware-realistic sim (claude/REQUIREMENTS.md RH1, RH3).

Profiles live in control_design/hardware.py. Each names its own world and proto; these tests parse
the Webots files and check they agree with the profile, so the plant and the controller's model can
only differ on purpose (CF_MISMATCH), never by a stale constant.
"""
import os
import re
from math import sqrt

import numpy as np
import pytest

import hardware
from design_lqr import design

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WEBOTS = os.path.join(ROOT, "simulator_files", "webots")
G = 9.81


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def proto_values(p):
    text = read(os.path.join(WEBOTS, "protos", p["proto"]))
    physics = text[text.index("physics Physics"):]
    mass = float(re.search(r"mass\s+([-\d.e]+)", physics).group(1))
    inertia = [float(v) for v in re.search(r"inertiaMatrix\s*\[\s*([-\d.e]+)\s+([-\d.e]+)\s+([-\d.e]+)", physics).groups()]
    centers = [tuple(float(v) for v in m) for m in re.findall(r"centerOfThrust\s+([-\d.e]+)\s+([-\d.e]+)\s+([-\d.e]+)", text)]
    k_f = [abs(float(v)) for v in re.findall(r"thrustConstants\s+([-\d.e]+)", text)]
    k_m = [abs(float(v)) for v in re.findall(r"torqueConstants\s+([-\d.e]+)", text)]
    w_max = [float(v) for v in re.findall(r"maxVelocity\s+([-\d.e]+)", text)]
    return mass, inertia, centers, k_f, k_m, w_max


@pytest.mark.parametrize("name", hardware.PROFILES)
def test_RH1_1_proto_matches_profile(name):
    p = hardware.PROFILES[name]
    mass, inertia, centers, k_f, k_m, w_max = proto_values(p)
    assert mass == p["mass"]
    assert inertia == list(p["inertia"])
    assert len(centers) == 4 and all(abs(cx) == p["arm"] and abs(cy) == p["arm"] for cx, cy, _ in centers)
    assert k_f == [p["k_f"]] * 4
    assert k_m == [p["k_m"]] * 4
    assert w_max == [p["w_max"]] * 4


@pytest.mark.parametrize("name", hardware.PROFILES)
def test_RH3_1_world_timestep_and_proto_match_profile(name):
    p = hardware.PROFILES[name]
    text = read(os.path.join(WEBOTS, "worlds", p["world"]))
    assert int(re.search(r"basicTimeStep\s+(\d+)", text).group(1)) == round(p["dt"] * 1000)
    assert f'EXTERNPROTO "../protos/{p["proto"]}"' in text
    node = p["proto"].removesuffix(".proto")
    assert re.search(rf"^{node} \{{", text, re.M), f"world must instantiate {node}"


def test_RH1_1_default_profile_is_realistic_and_selectable():
    assert hardware.DEFAULT == "cf21_lighthouse"
    assert hardware.PROFILE is hardware.PROFILES[os.environ.get("CF_PROFILE", hardware.DEFAULT)]
    with pytest.raises(ValueError):
        hardware.get("no_such_profile")


def test_RH1_1_realistic_values_from_sources():
    p = hardware.PROFILES["cf21_lighthouse"]
    assert p["mass"] == pytest.approx(0.0317)               # 29 g + 2.7 g Lighthouse deck (DH2)
    assert p["arm"] == pytest.approx(0.0325)                 # 0.046 m arm, X layout
    assert p["k_f"] == pytest.approx(2.02e-8)
    assert p["k_m"] / p["k_f"] == pytest.approx(0.00735)    # firmware THRUST2TORQUE
    assert p["w_max"] == 2760
    assert p["thrust_cap"] == pytest.approx(0.12)            # firmware THRUST_MAX (DH1)
    assert p["dt"] == pytest.approx(0.002)                   # 500 Hz (DH3)


@pytest.mark.parametrize("name", hardware.PROFILES)
@pytest.mark.parametrize("seed", range(10))
def test_RH1_2_allocation_round_trip(name, seed):
    p = hardware.PROFILES[name]
    allocate = hardware.allocator(p)
    rng = np.random.default_rng(seed)
    hover = p["mass"] * G
    # inside the limits: thrust near hover, small torques
    F = hover * rng.uniform(0.8, 1.2)
    tau = rng.uniform(-1, 1, 3) * 0.05 * p["arm"] * hover
    w, F_i = allocate(F, *tau)
    assert np.all(F_i > 0) and np.all(w <= p["w_max"])
    M = hardware.mixer(p)
    assert np.allclose(M @ (p["k_f"] * w ** 2), [F, *tau], rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize("name", hardware.PROFILES)
def test_RH1_4_thrust_authority(name):
    p = hardware.PROFILES[name]
    allocate = hardware.allocator(p)
    w, _ = allocate(100.0, 0, 0, 0)                          # ask for far too much thrust
    delivered = 4 * p["k_f"] * w[0] ** 2
    expected = 4 * (p["thrust_cap"] if p["thrust_cap"] else p["k_f"] * p["w_max"] ** 2)
    assert delivered == pytest.approx(expected, rel=1e-9)
    assert hardware.thrust_to_weight(p) == pytest.approx(expected / (p["mass"] * G), rel=1e-12)
    if name == "cf21_lighthouse":
        assert hardware.thrust_to_weight(p) == pytest.approx(1.54, abs=0.01)


def test_RH1_3_hover_rotor_speed_formula():
    p = hardware.PROFILES["cf21_lighthouse"]
    w, _ = hardware.allocator(p)(p["mass"] * G, 0, 0, 0)
    assert np.allclose(w, sqrt(p["mass"] * G / (4 * p["k_f"])), rtol=1e-12)


def test_RH4_5_ideal_profile_allocation_is_unchanged():
    """The ideal profile must reproduce the original allocation exactly (W1 bit-identity depends on it)."""
    p = hardware.PROFILES["ideal"]
    d, k_m, k_f = 0.031, 2.4e-6, 4e-5
    M = np.zeros((4, 4))
    M[0, :] = 1
    M[1] = [-d, -d, d, d]
    M[2] = [-d, d, d, -d]
    M[3] = [k_m / k_f, -k_m / k_f, k_m / k_f, -k_m / k_f]
    rng = np.random.default_rng(0)
    for _ in range(50):
        u = [p["mass"] * G * rng.uniform(0, 3), *rng.uniform(-0.02, 0.02, 3)]
        F_i = np.linalg.inv(M) @ np.array(u)
        w_old = np.clip(np.sqrt(np.clip(F_i, 0, None) / k_f), 0, 600)
        w_new, F_new = hardware.allocator(p)(*u)
        assert np.array_equal(w_new, w_old) and np.array_equal(F_new, F_i)


@pytest.mark.parametrize("name", hardware.PROFILES)
def test_RH3_2_lqr_stable_at_profile_rate(name):
    p = hardware.PROFILES[name]
    Ad, Bd, _, K = design(np.array(p["inertia"]), dt=p["dt"], mass=p["mass"], tau=p["motor_tau"])
    assert np.abs(np.linalg.eigvals(Ad - Bd @ K)).max() < 1


def test_saturation_limit_follows_the_profile():
    assert hardware.w_limit(hardware.PROFILES["ideal"]) == 600
    assert hardware.w_limit(hardware.PROFILES["cf21_lighthouse"]) == pytest.approx(sqrt(0.12 / 2.02e-8))  # about 2437
    p = hardware.PROFILES["cf21_lighthouse"]
    hover = sqrt(p["mass"] * G / (4 * p["k_f"]))
    log = {"w_min": np.array([hover, hover, 0.0]), "w_max": np.array([hover, hardware.w_limit(p), hover])}
    assert hardware.saturated_steps(log, p) == 2          # the hover step is not saturated
