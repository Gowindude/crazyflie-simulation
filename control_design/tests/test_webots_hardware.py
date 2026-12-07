"""Webots requirements for step R on the realistic profile (claude/REQUIREMENTS.md RH1.3, RH3.1). Opt-in:
    CF_WEBOTS_TESTS=1 python -m pytest control_design/tests/test_webots_hardware.py -s
Runs on the default (realistic) profile; skipped when CF_PROFILE selects another.
"""
import os
from math import sqrt

import numpy as np
import pytest

import hardware
from run_tests import load, run

pytestmark = [
    pytest.mark.skipif(not os.environ.get("CF_WEBOTS_TESTS"), reason="set CF_WEBOTS_TESTS=1"),
    pytest.mark.skipif(hardware.PROFILE_NAME != "cf21_lighthouse", reason="realistic profile only"),
]
P = hardware.PROFILE


@pytest.fixture(scope="module")
def hover():
    return load(run("hover", label="pytest_rh_hover"))


def test_RH3_1_control_period_is_profile_dt(hover):
    assert np.allclose(np.diff(hover["t"]), P["dt"], atol=1e-6)


def test_RH1_3_hover_rotor_speed_and_altitude(hover):
    settled = hover["t"] > 3.0
    w_hover = sqrt(P["mass"] * hardware.G / (4 * P["k_f"]))
    w = (hover["w_max"][settled] + hover["w_min"][settled]) / 2
    print(f"\n  hover rotor speed {w.mean():.1f} rad/s, expected {w_hover:.1f}; "
          f"altitude error {1000 * np.abs(hover['z'][settled]).max():.2f} mm")
    assert w.mean() == pytest.approx(w_hover, rel=0.01)
    assert np.abs(hover["z"][settled]).max() < 0.01
