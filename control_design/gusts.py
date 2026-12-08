"""Gust injection, build step 3.

A gust is a constant world-frame force on the drone body for a fixed window, given as
CF_GUST="fx,fy,fz,start,duration" (N, s). The controller applies it each step it is active
through the Supervisor's addForce. Empty or unset means no gust.
"""
import numpy as np

from hardware import PROFILE

# Per profile, chosen from a sizing sweep so peak ||x||_Q at hover is inside 2 to 4 with no saturation
# (R3.3 ideal, RR3.1 realistic)
DEFAULT_FORCE, DEFAULT_DURATION = PROFILE["gust"]


def parse(spec):
    """Returns {"force", "start", "duration"}, or None for no gust. Raises ValueError if malformed."""
    if spec is None or not spec.strip():
        return None
    try:
        values = [float(v) for v in spec.split(",")]
    except ValueError as e:
        raise ValueError(f"CF_GUST must be 5 numbers, got {spec!r}") from e
    if len(values) != 5:
        raise ValueError(f"CF_GUST must be 5 numbers, got {spec!r}")
    *force, start, duration = values
    if start < 0 or duration <= 0:
        raise ValueError(f"CF_GUST needs start >= 0 and duration > 0, got {spec!r}")
    return {"force": np.array(force), "start": start, "duration": duration}


def force_at(spec, t):
    """World-frame gust force at time t."""
    if spec is None or not spec["start"] <= t < spec["start"] + spec["duration"]:
        return np.zeros(3)
    return spec["force"].copy()
