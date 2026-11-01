"""
A small Crazyflie testbed: 6-DOF nonlinear plant plus a transcription of the
Webots LQR controller loop. Useful for settling control questions in a second
without booting a simulator, e.g. "can a thrust clip sustain a limit cycle?" or
"does this continuous gain survive sampling at 32 ms?"

This is not Webots. It shares no code with it and is not a validated model of
it, so a result here is never evidence about what Webots does. If the two
disagree, this file is just as likely to be the wrong one.

Not modelled: the ODE solver, real contact handling (the floor is a position
clamp), the actual Propeller node, sensor noise or sensor conventions (perfect
sensors are assumed; use sensor_signs to break that on purpose), motor lag
(Webots slews rotor speed at maxTorque rad/s^2 per motor, see DEBUG_LOG.md, real
hardware has 20-30 ms), drag, ground effect, battery sag.

Attitude uses ZYX Euler angles, so it goes singular near 90 deg pitch. Runs
stop and report DIVERGED past MAX_ANGLE_DEG. Trust the divergence, not any
angle much beyond 60 deg.

Constants, the mixer and the LQR are re-implemented here rather than imported
from design_lqr.py and allocation.py. A cross-check that shares code with the
thing it checks isn't one. If they ever disagree, that's a finding.

    python crazyflie_pysim.py              # everything
    python crazyflie_pysim.py e2 e4        # just these
    python crazyflie_pysim.py --list
    python crazyflie_pysim.py e2 --csv run.csv --plot run.png
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
from scipy.linalg import expm, solve_continuous_are, solve_discrete_are

# Constants from simulator_files/webots/protos/Crazyflie.proto
G = 9.81
MASS = 0.0282                      # kg, Physics.mass
IXX, IYY, IZZ = 16.5717e-6, 16.6556e-6, 29.2617e-6   # Physics.inertiaMatrix diag
ARM = 0.031                        # m, |centerOfThrust| x and y components
K_F = 4e-5                         # N s^2/rad^2, |thrustConstants[0]|
K_M = 2.4e-6                       # N m s^2/rad^2, torqueConstants[0]
W_MAX = 600.0                      # rad/s, RotationalMotor.maxVelocity

# Real off-diagonal terms (model.sdf / crazyflie_body.xacro). Not in the proto
# today; here for the deliberate-mismatch tier.
IXY, IXZ, IYZ = 0.83e-6, 0.72e-6, 1.80e-6

MAX_ANGLE_DEG = 80.0               # Euler singularity guard

I_DIAG = np.diag([IXX, IYY, IZZ])
I_FULL = np.array([[IXX, -IXY, -IXZ],
                   [-IXY, IYY, -IYZ],
                   [-IXZ, -IYZ, IZZ]])

# Mixer: [F, tau_x, tau_y, tau_z] from the four motor thrusts. From the
# centerOfThrust positions m1(+d,-d) m2(-d,-d) m3(-d,+d) m4(+d,+d), with
# tau_x = sum(y_i F_i) and tau_y = sum(-x_i F_i).
MIX = np.array([
    [1.0, 1.0, 1.0, 1.0],
    [-ARM, -ARM, ARM, ARM],
    [-ARM, ARM, ARM, -ARM],
    [K_M / K_F, -K_M / K_F, K_M / K_F, -K_M / K_F],
])
MIX_INV = np.linalg.inv(MIX)


def allocate(wrench):
    """Wrench -> (motor speeds, commanded per-motor thrust).

    Mirrors allocation.py: solve for per-motor thrust, clip negatives to zero
    since a rotor can't pull, invert F = k_f w^2, clip to the speed limit.
    """
    f_cmd = MIX_INV @ np.asarray(wrench, dtype=float)
    w = np.sqrt(np.clip(f_cmd, 0.0, None) / K_F)
    return np.clip(w, 0.0, W_MAX), f_cmd


# ---------------------------------------------------------------------------
# Hover linearisation and LQR
# ---------------------------------------------------------------------------
# State [x', y', z', vx, vy, vz, phi, theta, psi, p, q, r], input
# [F, tau_x, tau_y, tau_z]. Position and velocity are errors rotated into the
# heading frame, which is what makes one fixed K work at any yaw.
def hover_linearisation(inertia=None):
    inertia = I_DIAG if inertia is None else inertia
    A = np.zeros((12, 12))
    B = np.zeros((12, 4))
    A[0, 3] = A[1, 4] = A[2, 5] = 1.0
    A[3, 7] = G
    A[4, 6] = -G
    A[6, 9] = A[7, 10] = A[8, 11] = 1.0
    B[5, 0] = 1.0 / MASS
    B[9:12, 1:4] = np.linalg.inv(inertia)
    return A, B


def bryson_weights(tau_scale):
    """Bryson's rule. tau_scale is the torque the design calls "large", in N m.
    Worth knowing: only 2*(mg/4)*ARM = 4.3 mN m is actually available at hover
    before a motor floors, so anything above that is asking for authority that
    doesn't exist.
    """
    Q = np.diag([1 / 0.1**2] * 3 + [1 / 0.5**2] * 3
                + [1 / 0.2**2, 1 / 0.2**2, 1 / 0.5**2] + [1 / 1.0**2] * 3)
    R = np.diag([1 / (0.5 * MASS * G)**2] + [1 / tau_scale**2] * 3)
    return Q, R


def zoh(A, B, dt):
    """Exact ZOH discretisation via the matrix exponential."""
    n, m = B.shape
    blk = np.zeros((n + m, n + m))
    blk[:n, :n] = A
    blk[:n, n:] = B
    E = expm(blk * dt)
    return E[:n, :n], E[:n, n:]


def lqr_gain(tau_scale, dt, discrete=True, inertia=None):
    A, B = hover_linearisation(inertia)
    Q, R = bryson_weights(tau_scale)
    if not discrete:
        # Only valid if the loop is sampled fast enough. Check spectral_radius().
        P = solve_continuous_are(A, B, Q, R)
        return np.linalg.inv(R) @ B.T @ P
    Ad, Bd = zoh(A, B, dt)
    P = solve_discrete_are(Ad, Bd, Q, R)
    # Not inv(R) @ Bd.T @ P. That's the continuous formula and it's a plausible
    # looking wrong answer here.
    return np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)


def spectral_radius(K, dt, inertia=None):
    """Max |eig| of the ZOH closed loop. Below 1 is stable."""
    A, B = hover_linearisation(inertia)
    Ad, Bd = zoh(A, B, dt)
    return float(np.abs(np.linalg.eigvals(Ad - Bd @ K)).max())


def continuous_poles(K, inertia=None):
    """Only meaningful for a continuous-designed gain."""
    A, B = hover_linearisation(inertia)
    return np.linalg.eigvals(A - B @ K)


def equivalent_continuous_poles(K, dt, inertia=None):
    """log(z)/dt. Use this, not continuous_poles(), to read the bandwidth of a
    discrete design."""
    A, B = hover_linearisation(inertia)
    Ad, Bd = zoh(A, B, dt)
    z = np.linalg.eigvals(Ad - Bd @ K)
    return np.log(z.astype(complex)) / dt


# ---------------------------------------------------------------------------
# Nonlinear plant
# ---------------------------------------------------------------------------
def rotation_zyx(phi, theta, psi):
    """Body-to-world rotation, ZYX (yaw-pitch-roll) convention."""
    cf, sf = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(psi), np.sin(psi)
    return np.array([
        [cp * ct, cp * st * sf - sp * cf, cp * st * cf + sp * sf],
        [sp * ct, sp * st * sf + cp * cf, sp * st * cf - cp * sf],
        [-st, ct * sf, ct * cf],
    ])


def euler_rate_matrix(phi, theta):
    """Body rates -> Euler rates. Singular at 90 deg pitch."""
    return np.array([
        [1.0, np.sin(phi) * np.tan(theta), np.cos(phi) * np.tan(theta)],
        [0.0, np.cos(phi), -np.sin(phi)],
        [0.0, np.sin(phi) / np.cos(theta), np.cos(phi) / np.cos(theta)],
    ])


class Plant:
    """Rigid body driven by four rotor thrusts along body +z."""

    def __init__(self, pos=(0.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0),
                 euler=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0),
                 inertia=None, floor_z=0.015):
        self.pos = np.array(pos, dtype=float)
        self.vel = np.array(vel, dtype=float)
        self.euler = np.array(euler, dtype=float)   # phi, theta, psi
        self.omega = np.array(omega, dtype=float)   # body p, q, r
        self.inertia = I_DIAG if inertia is None else inertia
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.floor_z = floor_z

    def step(self, motor_thrusts, dt, substeps=64):
        """Advance dt holding the motor thrusts constant."""
        h = dt / substeps
        for _ in range(substeps):
            thrust = float(np.sum(motor_thrusts))
            torque = MIX[1:] @ motor_thrusts
            R = rotation_zyx(*self.euler)
            acc = R @ np.array([0.0, 0.0, thrust]) / MASS + np.array([0.0, 0.0, -G])
            omega_dot = self.inertia_inv @ (
                torque - np.cross(self.omega, self.inertia @ self.omega))
            self.euler = self.euler + h * (
                euler_rate_matrix(self.euler[0], self.euler[1]) @ self.omega)
            self.omega = self.omega + h * omega_dot
            self.vel = self.vel + h * acc
            self.pos = self.pos + h * self.vel
            if self.pos[2] < self.floor_z:      # crude floor, not real contact
                self.pos[2] = self.floor_z
                self.vel[2] = max(self.vel[2], 0.0)
                self.vel[0] *= 0.5
                self.vel[1] *= 0.5

    def diverged(self):
        return bool(np.any(np.abs(np.rad2deg(self.euler[:2])) > MAX_ANGLE_DEG)
                    or not np.all(np.isfinite(self.euler)))


# ---------------------------------------------------------------------------
# Controller: transcription of crazyflie_controller_lqr_py.py
# ---------------------------------------------------------------------------
class Controller:
    """Builds the 12-state vector the way the Webots controller does, including
    finite-differencing position for velocity, then applies u = [mg,0,0,0] - Kx.

    sensor_signs multiplies [phi, theta, psi, p, q, r] as read. Ones is a
    correct sensor map; change it to inject a sign error on purpose.
    """

    def __init__(self, K, dt, z_des=1.0, sensor_signs=None):
        self.K = K
        self.dt = dt
        self.z_des = z_des
        self.signs = np.ones(6) if sensor_signs is None else np.asarray(sensor_signs, float)
        self.first = True
        self.past_pos = None
        self.x_des = self.y_des = self.yaw_des = 0.0

    def __call__(self, pos, euler, omega):
        phi, theta, psi = self.signs[:3] * euler
        p, q, r = self.signs[3:] * omega
        if self.first:
            self.x_des, self.y_des = pos[0], pos[1]
            self.yaw_des = psi
            self.past_pos = pos.copy()
            self.first = False
        vel = (pos - self.past_pos) / self.dt
        self.past_pos = pos.copy()

        cy, sy = np.cos(psi), np.sin(psi)
        ex, ey = pos[0] - self.x_des, pos[1] - self.y_des
        state = np.array([
            ex * cy + ey * sy,
            -ex * sy + ey * cy,
            pos[2] - self.z_des,
            vel[0] * cy + vel[1] * sy,
            -vel[0] * sy + vel[1] * cy,
            vel[2],
            phi, theta, psi - self.yaw_des,
            p, q, r,
        ])
        wrench = np.array([MASS * G, 0.0, 0.0, 0.0]) - self.K @ state
        return wrench, state


def simulate(K, dt, duration=4.0, plant_kwargs=None, z_des=1.0,
             sensor_signs=None, substeps=64):
    """Run the closed loop. Returns per-step arrays plus a summary."""
    plant = Plant(**(plant_kwargs or {}))
    ctrl = Controller(K, dt, z_des=z_des, sensor_signs=sensor_signs)
    # The Webots controller sets the motors to +/-1 rad/s before its main loop,
    # so the first interval runs at essentially zero thrust. Kept for fidelity.
    thrusts = K_F * np.ones(4)
    rows, diverged_at = [], None

    for k in range(int(round(duration / dt))):
        plant.step(thrusts, dt, substeps)
        if plant.diverged():
            diverged_at = k + 1
            break
        wrench, state = ctrl(plant.pos, plant.euler, plant.omega)
        w, f_cmd = allocate(wrench)
        thrusts = K_F * w**2
        rows.append(dict(
            step=k + 1, t=(k + 1) * dt,
            x=plant.pos[0], y=plant.pos[1], z=plant.pos[2],
            vz=plant.vel[2],
            roll=np.rad2deg(plant.euler[0]), pitch=np.rad2deg(plant.euler[1]),
            yaw=np.rad2deg(plant.euler[2]),
            p=plant.omega[0], q=plant.omega[1], r=plant.omega[2],
            F_cmd=wrench[0], F_over_hover=wrench[0] / (MASS * G),
            tau_x=wrench[1], tau_y=wrench[2], tau_z=wrench[3],
            min_F_i=f_cmd.min(), max_w=w.max(),
            floored=int(np.any(f_cmd < 0.0)),
            R22=rotation_zyx(*plant.euler)[2, 2],
        ))

    out = {key: np.array([row[key] for row in rows]) for key in rows[0]} if rows else {}
    out["diverged_at"] = diverged_at
    out["settled"] = bool(rows) and diverged_at is None and abs(rows[-1]["z"] - z_des) < 0.01
    out["rows"] = rows
    return out


def show(res, keys=("step", "t", "z", "roll", "pitch", "F_over_hover", "min_F_i", "R22"),
         every=1, limit=25):
    hdr = {"step": "step", "t": "t[s]", "z": "z[m]", "roll": "roll[deg]",
           "pitch": "pitch[deg]", "F_over_hover": "F/hover", "min_F_i": "minFi[N]",
           "R22": "R[2,2]", "vz": "vz[m/s]", "max_w": "max w"}
    print("  " + "".join(f"{hdr.get(k, k):>12}" for k in keys))
    for row in res["rows"][::every][:limit]:
        print("  " + "".join(
            f"{row[k]:>12d}" if k == "step" else f"{row[k]:>12.4f}" for k in keys))
    if res["diverged_at"]:
        print(f"  ** DIVERGED at step {res['diverged_at']} "
              f"(|attitude| > {MAX_ANGLE_DEG:g} deg; Euler propagation invalid past here)")


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def e1_zoh_sweep():
    """Sampling rate vs designed bandwidth: where a continuous gain breaks."""
    print("Continuous LQR poles, then the ZOH spectral radius when a sampled")
    print("controller applies that same gain. rho >= 1 is unstable.\n")
    print(f"  {'tau_scale':>10} {'|lam|max':>10}" + "".join(
        f"{f'rho@{int(d*1000)}ms':>12}" for d in (0.032, 0.016, 0.008, 0.002)))
    for tau in (0.01, 0.005, 0.003, 0.0015, 0.0005):
        Kc = lqr_gain(tau, 0.0, discrete=False)
        lam = float(np.abs(continuous_poles(Kc)).max())
        rhos = [spectral_radius(Kc, d) for d in (0.032, 0.016, 0.008, 0.002)]
        print(f"  {tau:>10.4f} {lam:>10.1f}" + "".join(f"{r:>12.4f}" for r in rhos))
    print("\n  The original design used tau_scale=0.01, putting poles at -603 rad/s,")
    print("  against an empty WorldInfo where Webots defaults to 32 ms. rho = 22.")
    print(f"  It also asked for 0.01 N m of torque when only "
          f"{2 * (MASS * G / 4) * ARM * 1000:.2f} mN m")
    print("  is available at hover, so 2.3x the authority that exists.")


def e2_divergence_32ms():
    """The original failure: continuous gain, 32 ms sampling."""
    K = lqr_gain(0.01, 0.0, discrete=False)
    print(f"continuous K (tau=0.01), dt=32 ms, rho={spectral_radius(K, 0.032):.2f}")
    print("Spawns exactly at the setpoint. Roll and pitch grow out of floating-point")
    print("dust, flipping sign every step, which is what a real negative eigenvalue")
    print("pushed outside the unit circle looks like. Then it saturates.\n")
    res = simulate(K, 0.032, duration=1.0)
    show(res, limit=20)
    return res


def e3_hover_8ms():
    """Discrete design at 8 ms: the corrected baseline."""
    K = lqr_gain(0.0015, 0.008, discrete=True)
    print(f"discrete K (tau=0.0015), dt=8 ms, rho={spectral_radius(K, 0.008):.4f}")
    poles = sorted(equivalent_continuous_poles(K, 0.008), key=lambda s: s.real)[:3]
    print(f"equivalent attitude poles: "
          f"{', '.join(f'{p.real:.0f}' for p in poles)} rad/s\n")
    res = simulate(K, 0.008, duration=2.0)
    show(res, every=25, limit=10)
    print(f"  final z = {res['z'][-1]:.4f} m, settled = {res['settled']}")
    return res


def e4_saturation_benign():
    """Does the thrust floor sustain a limit cycle? No."""
    K = lqr_gain(0.0015, 0.008, discrete=True)
    Kz, Kvz = K[0, 2], K[0, 5]
    print("A rotor can't pull, so commanded thrust below zero is unachievable.")
    print(f"F_cmd < 0 requires {Kz:.4f}*e_z + {Kvz:.4f}*vz > mg = {MASS*G:.4f}, i.e.")
    print(f"  e_z > {MASS*G/Kz*100:.1f} cm above setpoint, or vz > {MASS*G/Kvz:.2f} m/s climbing.")
    print("So it can't create an overshoot, only follow one.\n")
    print("  At the floor the plant still decelerates at -g, which is all the")
    print("  braking it has anyway. A clip that only shrinks |u| adds no energy,")
    print("  and with no integrator there's no windup path, so it can't oscillate:\n")
    print(f"  {'initial condition':<26}{'floored':>9}{'max z':>9}{'min z':>9}{'final z':>10}  outcome")
    cases = [
        ("dropped in at -2 m/s", dict(vel=(0, 0, -2.0))),
        ("released 50 cm high", dict(pos=(0, 0, 1.5))),
        ("starting on the ground", dict(pos=(0, 0, 0.05))),
        ("1 m high, climbing 1 m/s", dict(pos=(0, 0, 2.0), vel=(0, 0, 1.0))),
    ]
    for name, kw in cases:
        res = simulate(K, 0.008, duration=6.0, plant_kwargs=kw)
        print(f"  {name:<26}{int(res['floored'].sum()):>4}/{len(res['z']):<4}"
              f"{res['z'].max():>9.3f}{res['z'].min():>9.3f}{res['z'][-1]:>10.4f}"
              f"  {'settles' if res['settled'] else 'DOES NOT SETTLE'}")


def e5_sensor_sign_error():
    """A negated roll/pitch feedback: monotonic divergence, no alternation."""
    K = lqr_gain(0.0015, 0.008, discrete=True)
    print("Same gain and sample rate as e3, but roll/pitch and p/q read with the")
    print("wrong sign. Compare the shape to e2: this grows monotonically instead of")
    print("alternating, and it fails at every dt, where a sampling problem only")
    print("fails above about 3 ms. That's the test that tells the two apart.\n")
    res = simulate(K, 0.008, duration=1.0, sensor_signs=(-1, -1, 1, -1, -1, 1))
    show(res, every=8, limit=16)
    return res


def e6_offdiagonal_inertia():
    """Deliberate model mismatch tier: real off-diagonal inertia in the plant."""
    K = lqr_gain(0.0015, 0.008, discrete=True)      # designed on diagonal I
    print("LQR designed on diagonal inertia, plant given the real tensor.")
    print(f"  Ixy/Ixx = {100*IXY/IXX:.1f}%   Ixz/Ixx = {100*IXZ/IXX:.1f}%"
          f"   Iyz/Iyy = {100*IYZ/IYY:.1f}%")
    leak = np.linalg.inv(I_FULL)[:, 0]
    print(f"  a pure tau_x command leaks {100*leak[1]/leak[0]:.1f}% into q, "
          f"{100*leak[2]/leak[0]:.1f}% into r\n")
    for label, inertia in (("diagonal (matched)", I_DIAG), ("full tensor", I_FULL)):
        rho = spectral_radius(K, 0.008, inertia=inertia)
        res = simulate(K, 0.008, duration=3.0, plant_kwargs=dict(inertia=inertia))
        print(f"  plant = {label:<20} rho = {rho:.4f}   final z = {res['z'][-1]:.4f} m"
              f"   {'settles' if res['settled'] else 'DOES NOT SETTLE'}")
    print("\n  Not destabilising. Probably too gentle to carry eta-tracking on its own.")


EXPERIMENTS = {
    "e1": e1_zoh_sweep,
    "e2": e2_divergence_32ms,
    "e3": e3_hover_8ms,
    "e4": e4_saturation_benign,
    "e5": e5_sensor_sign_error,
    "e6": e6_offdiagonal_inertia,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="*", help="experiment ids, e.g. e2 e4. default: all")
    ap.add_argument("--list", action="store_true", help="list experiments and exit")
    ap.add_argument("--csv", metavar="PATH", help="write the last run's trace to CSV")
    ap.add_argument("--plot", metavar="PATH", help="write a PNG of the last run's trace")
    args = ap.parse_args(argv)

    if args.list:
        for key, fn in EXPERIMENTS.items():
            print(f"  {key}  {(fn.__doc__ or '').strip().splitlines()[0]}")
        return 0

    chosen = args.which or list(EXPERIMENTS)
    unknown = [c for c in chosen if c not in EXPERIMENTS]
    if unknown:
        print(f"unknown experiment(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    last = None
    for key in chosen:
        print("=" * 78)
        print(f"{key}: {(EXPERIMENTS[key].__doc__ or '').strip().splitlines()[0]}")
        print("=" * 78)
        result = EXPERIMENTS[key]()
        last = result if isinstance(result, dict) else last
        print()

    if args.csv and last:
        import csv
        with open(args.csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(last["rows"][0]))
            writer.writeheader()
            writer.writerows(last["rows"])
        print(f"wrote {args.csv} ({len(last['rows'])} rows)")

    if args.plot and last:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
        axes[0].plot(last["t"], last["z"], lw=1.4)
        axes[0].axhline(1.0, ls="--", lw=0.8, color="0.6")
        axes[0].set_ylabel("z [m]")
        axes[1].plot(last["t"], last["roll"], lw=1.2, label="roll")
        axes[1].plot(last["t"], last["pitch"], lw=1.2, label="pitch")
        axes[1].set_ylabel("attitude [deg]")
        axes[1].legend(loc="best", fontsize=8)
        axes[2].plot(last["t"], last["F_over_hover"], lw=1.2)
        axes[2].axhline(1.0, ls="--", lw=0.8, color="0.6")
        axes[2].axhline(0.0, ls=":", lw=0.8, color="0.6")
        axes[2].set_ylabel("F / hover")
        axes[2].set_xlabel("t [s]")
        for ax in axes:
            ax.grid(alpha=0.25)
        fig.suptitle("crazyflie_pysim (NOT Webots)", fontsize=10)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=140)
        print(f"wrote {args.plot}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
