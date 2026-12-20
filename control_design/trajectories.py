import os

import numpy as np

STEP_TIME = 1.0
# overridable so the eta floor sweep can use small, unsaturated steps
STEP_SIZE = float(os.environ.get("CF_STEP_SIZE", 0.5))
YAW_STEP = float(os.environ.get("CF_YAW_STEP", 0.5))

# Step M flight `step_seq_lab` (DM13): (time s, axis 0 x / 1 y, size m) setpoint steps. The first anchors the
# excursion and starts the 16 s of probing (always mode); the later ones are scored, 3 s each.
SEQ_LAB_STEPS = [(1.0, 0, 0.1), (18.0, 0, -0.1), (21.0, 1, 0.1), (24.0, 1, -0.1), (27.0, 0, 0.1)]
SEQ_LAB_END = 30.0
SEQ_LAB_SCORE = 3.0
# Step M addendum 3 flight `step_seq_lab_long` (DM22): the same anchor and scored steps, with room for 64 s of
# probing (CF_LEARN_TPE=64, DM21) before the first scored step.
SEQ_LONG_STEPS = [(1.0, 0, 0.1), (66.0, 0, -0.1), (69.0, 1, 0.1), (72.0, 1, -0.1), (75.0, 0, 0.1)]
SEQ_LONG_END = 78.0
# Step M addendum 4 flight `step_seq_lab_att2` (DM30): as step_seq_lab_long, but the anchor step is 0.15 m so its
# ||x||_Q (0.75) clears x_min = 0.5; at 0.1 m it equals x_min exactly and anchoring is decided by noise.
SEQ_ATT2_STEPS = [(1.0, 0, 0.15)] + SEQ_LONG_STEPS[1:]
SEQ_STEPS = {"step_seq_lab": SEQ_LAB_STEPS, "step_seq_lab_long": SEQ_LONG_STEPS, "step_seq_lab_att2": SEQ_ATT2_STEPS}

SEGMENT_TIME = 2.0
HOLD_TIME = 1.0
WAYPOINTS = [(0, 0, 0), (1, 0, 0), (1, 1, 0.5), (0, 1, 0.5), (0, 0, 0)]

FIG8_SIZE = 1.0
FIG8_RAMP = 2.0
FIG8_LAPS = 2

# the paper's hardware circle (step L, DL10): radius 0.8 m, 0.5 m/s, through the start point
CIRCLE_R = 0.8
CIRCLE_SPEED = 0.5
CIRCLE_RAMP = 2.0
CIRCLE_LAPS = 3


def min_jerk(s):
    s = np.clip(s, 0, 1)
    return 10*s**3 - 15*s**4 + 6*s**5


def waypoint_position(t):
    period = SEGMENT_TIME + HOLD_TIME
    for i in range(len(WAYPOINTS) - 1):
        if t < (i + 1) * period:
            a = np.array(WAYPOINTS[i], dtype=float)
            b = np.array(WAYPOINTS[i + 1], dtype=float)
            return a + (b - a) * min_jerk((t - i * period) / SEGMENT_TIME)
    return np.array(WAYPOINTS[-1], dtype=float)


def fig8_position(t, speed):
    # speed is the peak ground speed, reached at the crossing point
    w = speed / (np.sqrt(2) * FIG8_SIZE)

    # phase rate eases from 0 to w, so the drone starts from rest
    if t < FIG8_RAMP:
        s = t / FIG8_RAMP
        phase = w * FIG8_RAMP * (s**3 - s**4 / 2)
    else:
        phase = w * (FIG8_RAMP / 2 + t - FIG8_RAMP)

    return np.array([FIG8_SIZE * np.sin(phase), FIG8_SIZE / 2 * np.sin(2 * phase), 0])


def circle_position(t):
    w = CIRCLE_SPEED / CIRCLE_R
    if t < CIRCLE_RAMP:
        s = t / CIRCLE_RAMP
        phase = w * CIRCLE_RAMP * (s**3 - s**4 / 2)
    else:
        phase = w * (CIRCLE_RAMP / 2 + t - CIRCLE_RAMP)
    return np.array([CIRCLE_R * (np.cos(phase) - 1), CIRCLE_R * np.sin(phase), 0])


def position(test, t, speed):
    if test == "step_x":
        return np.array([STEP_SIZE * (t >= STEP_TIME), 0, 0])
    if test == "step_y":
        return np.array([0, STEP_SIZE * (t >= STEP_TIME), 0])
    if test == "step_z":
        return np.array([0, 0, STEP_SIZE * (t >= STEP_TIME)])
    if test in SEQ_STEPS:
        p = np.zeros(3)
        for ts, axis, size in SEQ_STEPS[test]:
            p[axis] += size * (t >= ts)
        return p
    if test == "waypoints":
        return waypoint_position(t)
    if test == "fig8":
        return fig8_position(t, speed)
    if test == "circle":
        return circle_position(t)
    return np.zeros(3)


def reference(test, t, speed=1.0, h=0.001):
    """Returns (position, velocity, acceleration, yaw), relative to the spawn pose."""
    yaw = YAW_STEP * (t >= STEP_TIME) if test == "step_yaw" else 0.0

    # steps have no usable derivative, they stay pure setpoint changes
    if test.startswith("step"):
        return position(test, t, speed), np.zeros(3), np.zeros(3), yaw

    before = position(test, t - h, speed)
    now = position(test, t, speed)
    after = position(test, t + h, speed)
    return now, (after - before) / (2 * h), (after - 2 * now + before) / h**2, yaw


def duration(test, speed=1.0):
    if test == "step_seq_lab":
        return SEQ_LAB_END
    if test in ("step_seq_lab_long", "step_seq_lab_att2"):
        return SEQ_LONG_END
    if test.startswith("step"):
        return 5.0
    if test == "waypoints":
        return (len(WAYPOINTS) - 1) * (SEGMENT_TIME + HOLD_TIME) + 1.0
    if test == "fig8":
        w = speed / (np.sqrt(2) * FIG8_SIZE)
        return FIG8_RAMP + FIG8_LAPS * 2 * np.pi / w
    if test == "circle":
        return CIRCLE_RAMP + CIRCLE_LAPS * 2 * np.pi * CIRCLE_R / CIRCLE_SPEED
    return 5.0
