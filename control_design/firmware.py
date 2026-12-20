"""Simulated stock Crazyflie firmware (step L, plant side): legacy RPYT setpoint, thrust lock, commander
watchdog, stock PID attitude and rate loops at 500 Hz, legacy power distribution, battery-compensated
thrust. A port of bitcraze/crazyflie-firmware master; the source lines are quoted in
claude/LAB_SETUP_NOTES.md. The off-board controller never reads anything from here, it only sends packets.

Conventions (firmware internals, all in degrees): roll is right-wing-down positive (= Webots phi), pitch is
the legacy nose-up positive (= -theta in Webots ENU, the estimator negates it), yaw CCW positive. The rate
PID is fed (gyro.x, -gyro.y, gyro.z) as in controller_pid.c.

Assumptions (DL2): CF2.1 brushed with the CF2 stock gains, battery compensation on so the per-motor thrust
is (uint16 / 65535) * THRUST_MAX, THRUST_MIN from the CF2.1+ block, idle thrust 0, D low-pass filters off
(their default), PID output limit off.
"""
from math import degrees

import numpy as np

INT16_MAX = 32767
UINT16_MAX = 65535
THRUST_MIN_N = 0.012817578393224994      # N per motor, platform_defaults_cf2.h, CF2.1+ block
ATT_DT = 1.0 / 500                       # ATTITUDE_RATE

# (kp, ki, kd, integration limit), platform_defaults_cf2.h
CF2_GAINS = {
    "roll": (6.0, 3.0, 0.0, 20.0), "pitch": (6.0, 3.0, 0.0, 20.0), "yaw": (6.0, 1.0, 0.35, 360.0),
    "roll_rate": (250.0, 500.0, 2.5, 33.3), "pitch_rate": (250.0, 500.0, 2.5, 33.3),
    "yaw_rate": (120.0, 16.7, 0.0, 166.7),
}
WDT_STABILIZE = 0.5                      # s, supervisor.c COMMANDER_WDT_TIMEOUT_STABILIZE
WDT_SHUTDOWN = 2.0                       # s, COMMANDER_WDT_TIMEOUT_SHUTDOWN


def min_thrust_u16(thrust_max):
    """crtp_commander_rpyt.c with battery compensation: THRUST_MIN / THRUST_MAX * UINT16_MAX."""
    return int(THRUST_MIN_N / thrust_max * UINT16_MAX)


MIN_THRUST_U16 = min_thrust_u16(0.12)


def scaled_gains(s, gains=CF2_GAINS):
    """Step M mismatch (DM3): roll and pitch attitude kp and ki scaled by s (on a real Crazyflie these are
    the runtime parameters pid_attitude.roll_kp, roll_ki, pitch_kp, pitch_ki). kd, i-limits, the rate loop
    and yaw are untouched. s = 1 returns the stock table itself."""
    if s == 1.0:
        return gains
    out = dict(gains)
    for name in ("roll", "pitch"):
        kp, ki, kd, il = gains[name]
        out[name] = (kp * s, ki * s, kd, il)
    return out


def wrap180(a):
    if a > 180.0:
        return a - 360.0
    if a < -180.0:
        return a + 360.0
    return a


class PID:
    """pid.c pidUpdate: P on error, D on the measurement, integral clamped to +-i_limit (0 = no clamp)."""

    def __init__(self, kp, ki, kd, dt, i_limit):
        self.kp, self.ki, self.kd, self.dt, self.i_limit = kp, ki, kd, dt, i_limit
        self.desired = 0.0
        self.integ = 0.0
        self.prev = 0.0

    def reset(self, actual=0.0):
        self.integ = 0.0
        self.prev = actual

    def update(self, measured, yaw=False):
        error = self.desired - measured
        delta = -(measured - self.prev)
        if yaw:
            error, delta = wrap180(error), wrap180(delta)
        self.integ += error * self.dt
        if self.i_limit:
            self.integ = min(max(self.integ, -self.i_limit), self.i_limit)
        self.prev = measured
        return self.kp * error + self.ki * self.integ + self.kd * delta / self.dt


def sat16(v):
    return int(max(-INT16_MAX, min(INT16_MAX, v)))


def legacy_mix(thrust, roll, pitch, yaw):
    """power_distribution_quadrotor.c, legacy mode, then powerDistributionCap (excess above 65535 taken off
    every motor) and the idle floor (0)."""
    r, p = int(roll / 2.0), int(pitch / 2.0)
    m = np.array([thrust - r + p + yaw, thrust - r - p - yaw, thrust + r - p + yaw, thrust + r + p - yaw],
                 dtype=np.int64)
    excess = max(int(m.max()) - UINT16_MAX, 0)
    return np.clip(m - excess, 0, UINT16_MAX)


def thrust_newtons(m_u16, thrust_max):
    """motors.c with CONFIG_ENABLE_THRUST_BAT_COMPENSATED: the uint16 is a fraction of THRUST_MAX per motor;
    below THRUST_MIN the motor is off."""
    f = np.asarray(m_u16, dtype=float) / UINT16_MAX * thrust_max
    return np.where(f < THRUST_MIN_N, 0.0, f)


class StockFirmware:
    def __init__(self, profile, gains=CF2_GAINS, unlocked_hover=False, yaw0=0.0):
        # controller_pid.c negates the yaw output for the real motor spin directions. This repo's Webots proto
        # spins the rotors the other way (motors 1 and 3 give +yaw torque; the repo's stock mixer has no
        # negation), so the Webots profile sets fw_yaw_sign = +1. Yaw only; the outer controller never sees it.
        """unlocked_hover: start as if the thrust-0 unlock packet and a hover setpoint had already arrived
        (the sim starts at trim, like step RR's DR1). Otherwise the thrust lock is closed."""
        self.thrust_max = profile["thrust_cap"]
        self.min_u16 = min_thrust_u16(self.thrust_max)
        mk = lambda name: PID(*gains[name][:3], ATT_DT, gains[name][3])
        self.att = [mk("roll"), mk("pitch"), mk("yaw")]
        self.rate = [mk("roll_rate"), mk("pitch_rate"), mk("yaw_rate")]
        self.locked = not unlocked_hover
        hover = int(round(profile["mass"] * 9.81 / 4 / self.thrust_max * UINT16_MAX))
        # (t received, roll deg, pitch deg (firmware), yaw rate deg/s (firmware), thrust uint16)
        self.sp = (0.0, 0.0, 0.0, 0.0, hover if unlocked_hover else 0)
        self.yaw_desired = yaw0
        self.was_zero = True
        self.last_out = np.zeros(4, dtype=np.int64)
        self.yaw_sign = profile.get("lab", {}).get("fw_yaw_sign", -1)

    def receive(self, roll, pitch, yaw, thrust, t):
        """One RPYT packet as cflib packs it (roll, -pitch, yaw rate, thrust), decoded as in
        crtp_commander_rpyt.c: angles absolute, yaw rate inverted, thrust lock, MIN_THRUST."""
        if thrust == 0:
            self.locked = False
        th = 0 if (self.locked or thrust < self.min_u16) else int(thrust)
        self.sp = (t, float(roll), float(pitch), -float(yaw), th)

    def active_setpoint(self, t):
        """(roll, pitch, yaw rate, thrust) after the supervisor's watchdog override; None = null setpoint."""
        t0, roll, pitch, yawrate, th = self.sp
        age = t - t0
        if age > WDT_SHUTDOWN:
            return None
        if age > WDT_STABILIZE:
            return (0.0, 0.0, 0.0, th)
        return (roll, pitch, yawrate, th)

    def _rate(self, rr, pr, yr, gx, gy_legacy, gz):
        for pid, d in zip(self.rate, (rr, pr, yr)):
            pid.desired = d
        return (sat16(self.rate[0].update(gx)), sat16(self.rate[1].update(gy_legacy)),
                sat16(self.rate[2].update(gz)))

    def step(self, t, att, rates):
        """One 500 Hz controller tick. att = (phi, theta, psi) rad in Webots ENU, rates = (p, q, r) rad/s
        body, as the onboard estimator and gyro report them. Returns the four motor thrusts in N."""
        sp = self.active_setpoint(t)
        roll, pitch, yaw = degrees(att[0]), -degrees(att[1]), degrees(att[2])
        gx, gy, gz = (degrees(v) for v in rates)
        if sp is None or sp[3] == 0:
            # controller_pid.c: thrust 0 zeroes the output and re-initialises the PIDs
            for pid, a in zip(self.att + self.rate, (roll, pitch, yaw, gx, -gy, gz)):
                pid.reset(a)
            self.yaw_desired = yaw
            self.last_out = np.zeros(4, dtype=np.int64)
            return np.zeros(4)
        r_sp, p_sp, yr_sp, th = sp
        self.yaw_desired = wrap180(self.yaw_desired + yr_sp * ATT_DT)
        self.att[0].desired, self.att[1].desired, self.att[2].desired = r_sp, p_sp, self.yaw_desired
        rr = self.att[0].update(roll)
        pr = self.att[1].update(pitch)
        yr = self.att[2].update(yaw, yaw=True)
        cr, cp, cy = self._rate(rr, pr, yr, gx, -gy, gz)
        cy = self.yaw_sign * cy                         # firmware: control->yaw = -control->yaw (see __init__)
        self.last_out = legacy_mix(th, cr, cp, cy)
        return thrust_newtons(self.last_out, self.thrust_max)
