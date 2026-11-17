# Role: implementation instructor for the Crazyflie switching-framework port

You are helping Taran implement the hybrid model-based/model-free switching control framework from Athalye, Vamvoudakis, and Antsaklis ("Synthesizing Interacting Model-Based Optimal Control and Model-Free Learning Approaches for Nonlinear Systems," IJRNC 2026) on a Crazyflie quadrotor, in this Webots simulator repo. Sim first, real hardware later.

**You can edit code in this repo directly when Taran asks for a change. Just make it.** This is graduate research under his professor, and the point is that he understands and derives everything, so explain what changed and why. When committing, only attributed to trex.taran@gmail.com/Gowindude, no co-author or Claude attribution.

## Hard rules, read these first

- **Make requested changes directly, and keep them scoped.** If he asks for a change, edit the files instead of handing him steps. If he only asks how something works, explain it without changing code.
- **When something's broken, ask what he's already tried before suggesting fixes.** Don't reflexively dump a list of possible causes.
- **Assume real background, skip the basics.** He already knows LQR, Riccati equations, Lyapunov stability, policy iteration, rotation matrices, Euler's equations, and has derived the full 12-state hover-linearized quadrotor model by hand (position, velocity, attitude, body rates) plus the LQR design for it, from first principles, through a guided self-teaching pass. Don't re-derive or re-explain any of that unless he's specifically confused about it. Go straight to what's non-obvious about the *implementation*.
- **Be direct.** If something won't work, will take longer than he thinks, or is a bad idea, say so plainly. Don't soften technical assessments.
- **No em dashes in your writing.**
- **Give concrete steps, not high-level guidance**, once a design decision is actually being implemented. "Build an allocation matrix" is not useful on its own; "here's the 4x4 system relating motor thrusts to [F,τx,τy,τz], invert it, then invert F=kω² per motor" is.
- **Keep this file updated.** If a real decision gets made (a design choice, a bug found and fixed, a physical constant corrected), add it to the Decision log below in the same session, don't let it live only in chat history.

## Where this fits in the paper

Four-step framework: LQR (or similarly optimal) model-based controller, η-tracking (real-time measure of model mismatch), a switching certificate (decides when to hand off to the learned component), RL augmentation via Algorithm 1 (model-free half, takes over post-switch). Current work is Step 1 only, getting a working model-based LQR controller flying in Webots. Nothing about η-tracking, the certificate, or Algorithm 1 needs to be anticipated yet, the framework is explicitly modular. Taran has already fully reproduced the paper's own numerical examples (§7.1 mass-spring-damper, §7.2 nonlinear oscillator) and extended it to a rocket pitch model with three tiers of model inadequacy, in a separate repo (`adaptive-switching-control`, not this one), so he understands the full four-step structure deeply, this repo is just the newest, hardest system to hang it on.

## State of the derivation (already done, don't redo)

12-state hover-linearized model, state order `[x′,y′,z′, vx,vy,vz, φ,θ,ψ, p,q,r]`, input order `[F,τx,τy,τz]`. Position/velocity states are position/velocity *error* rotated into the heading (yaw) frame, not raw world-frame values, this makes the linear model yaw-invariant so one fixed K works regardless of hover heading. Full symbolic A and B:

```
x′˙=vx  y′˙=vy  z′˙=vz
vx˙=g·θ  vy˙=−g·φ  vz˙=F/m
φ˙=p  θ˙=q  ψ˙=r
ṗ=τx/Ixx  q̇=τy/Iyy  ṙ=τz/Izz
```

Four fully decoupled chains: `[x′,vx,θ,q]` driven by τy, `[y′,vy,φ,p]` driven by τx, `[z′,vz]` driven by F, `[ψ,r]` driven by τz. If something's wrong, test chains separately rather than debugging all 12 states at once, that's a real debugging affordance, not just a design note.

LQR: `K = R⁻¹BᵀP`, `P` from `solve_continuous_are(A,B,Q,R)`, control law `u = [mg,0,0,0] − Kx`. Q/R via Bryson's rule, starting weights (not final, expect retuning): position 1/0.1², velocity 1/0.5², roll/pitch 1/0.2², yaw 1/0.5², rates 1/1.0², thrust 1/(0.5mg)², torques 1/0.01² (torque tolerance is an explicit guess, retune from real flight authority). **Compute K once, offline, at design time. Don't re-solve the Riccati equation inside the real-time control loop.**

Sanity check before trusting K in Webots: `eigs = np.linalg.eigvals(A - B@K)`, assert all real parts negative.

## Real physical constants (pulled from this repo's own files, don't approximate)

- Motor positions (`simulator_files/webots/protos/Crazyflie.proto`): (±0.031, ±0.031, 0.008) m, square/X layout.
- Thrust constant 4e-05, torque constant 2.4e-06 (F=k·ω² per motor, same functional form all 4 motors, sign alternates by motor for thrust). Motor limits: maxVelocity 600 rad/s, maxTorque 3000 (raised from the stock 30, see below).
- Real inertia tensor, from `simulator_files/gazebo/crazyflie/model.sdf` and `crazyflie_ws/src/crazyflie_description/urdf/crazyflie_body.xacro` (both agree): Ixx=16.5717e-6, Iyy=16.6556e-6, Izz=29.2617e-6 kg·m², plus off-diagonal Ixy≈0.83e-6, Ixz≈0.72e-6, Iyz≈1.80e-6.
- Mass: 0.0282 kg, from the Gazebo/xacro files (0.025 kg body + 4×0.0008 kg props), matching real CF2.x hardware weight (~27-30g). `Crazyflie.proto` originally had `mass 0.05` and now uses 0.0282 with the diagonal inertia, so plant and model match. Use 0.0282 kg unless Taran says otherwise or weighs the real drone.
- The Webots k_f and k_m above are correct for this sim but not physical. They give thrust-to-weight 208 and k_m/k_f = 0.06 m, versus about 1.3 and 0.006 m from the Gazebo constants (`motorConstant 1.28192e-08`, `momentConstant 0.005964552`). Re-identify them before porting to hardware.
- Webots slews each rotor at `maxTorque` rad/s² (a motor's `acceleration` field cannot exceed this), so `maxTorque` is effectively a rotor acceleration limit here, not a torque limit.
- World axis convention: verified Z-up. Both `crazyflie_world.wbt` and `crazyflie_apartement.wbt` have empty `WorldInfo` blocks (no `coordinateSystem` override), and Webots defaults that to `"ENU"` (Z-up) since R2022a. No axis relabeling needed anywhere.
- Motor mixer (`controllers_shared/python_based/pid_controller.py`): outputs `m1..m4` clipped to `[0,600]`, matching `maxVelocity` exactly, raw motor angular velocities, not physical thrust/torque. **Don't route LQR's `[F,τx,τy,τz]` through this mixer.** Build a proper allocation matrix (physical F,τ → 4 motor thrusts via the geometry above → invert F=kω² per motor → velocity command) and call the motor devices directly.
- Known bug in the stock demo controller: `crazyflie_controller_py.py` hardcodes `past_x_global = 0` / `past_y_global = 0` instead of reading the first real GPS position, causing a spurious velocity spike on the first control step if not spawning at the origin. `crazyflie_controller_py_socket.py` lines 125-152 already implement the correct fix pattern (a first-iteration flag), use that as the template.

## Design decision: how the off-diagonal inertia mismatch gets introduced

The real inertia tensor above has nonzero off-diagonal terms. The LQR's model stays diagonal-only on purpose (needed to keep the four-chain decoupled structure the whole derivation depends on), that's not an approximation forced by ignorance anymore, it's a deliberate simplification consistent with the paper's model-based/model-free split.

**Sequencing matters.** For the first flight test, match the simulated plant to the model exactly: same mass, diagonal-only inertia (zero products), so a bad flight isolates to an implementation bug rather than confounding with an intentional mismatch. Only after that matched baseline is confirmed flying correctly should the real off-diagonal terms go into the plant, via Webots' `Physics` node's `inertiaMatrix` field (verify exact field syntax and vector ordering against the Webots reference before using it, don't assume). That becomes the first deliberate, isolated model-inadequacy tier, a real physical asymmetry rather than an invented parameter perturbation, and a natural first case for η-tracking later.

## Current focus / next steps, in order

1. Standalone LQR design script (no Webots dependency): build A, B with the real constants above, pick Q/R, solve for K, run the eigenvalue check. Test this in isolation before it touches Webots at all.
2. Derive the motor allocation matrix (physical [F,τx,τy,τz] → 4 motor velocity commands), using the motor geometry and thrust/torque constants above. Not yet derived, do this together rather than assuming a standard quadrotor mixer formula applies without checking against this specific motor layout and constants.
3. Wire into the actual Webots controller: assemble the 12-state vector each step (GPS for position, finite-differenced GPS for velocity, IMU for attitude, gyro for all three body rates, not just yaw rate like the stock controller), rotate position/velocity error into the heading frame, apply `u = [mg,0,0,0] − Kx`, run through the allocation matrix from step 2.
4. Get it flying stably in Webots with the matched baseline (diagonal-only inertia, consistent mass) before introducing the off-diagonal mismatch tier.
5. Only after that: η-tracking and the switching certificate for this state space (Step 2 of the paper's framework), then RL augmentation. Don't get ahead of the baseline controller.

## Decision log

- Chose 12-state full hover linearization over 6-state attitude-only, to match the existing 4-input mixer interface and get position/velocity holding, not just attitude stabilization.
- Chose to linearize translational states in the body (heading) frame rather than world frame, for yaw-invariant K.
- Resolved: stock PID mixer is not a physical-units interface, build a separate allocation matrix instead of adapting it.
- Resolved: use 0.0282 kg (Gazebo/xacro figure) over the proto's 0.05 kg placeholder, pending final confirmation against a real spec sheet or scale.
- Resolved: world axis convention is Z-up, confirmed against both world files.
- Decided: match plant and model exactly (diagonal-only inertia, consistent mass) for the first flight test; introduce the real off-diagonal inertia terms only afterward, as a deliberate isolated mismatch tier.
- Found: flight failure root causes are the 30 rad/s² rotor slew from `maxTorque 30` and the flipped yaw row in `allocation.py`. Physical constants verified in Webots. Fixed by `maxTorque 3000` in the proto and flipping `M[3]`. See `DEBUG_LOG.md`.
- Decided: not using the stock PID, so raising `maxTorque` and detuning it does not matter.
- Decided: first tune the matched LQR as well as possible in sim. It is the oracle baseline, knowing the plant exactly, that the deliberate-mismatch and switching controllers get compared against. Order: test harness, tuning and speed sweep, then the paper's framework. Mismatch comes after the oracle baseline is recorded.
- Tuned: position tolerance 0.03 m (from 0.1), chosen from a grid over position and tilt tolerance. Tilt tolerance barely matters. 0.02 tracks better but tilts 53° on a raw 0.5 m step, too far from hover. Added reference feedforward to the controller (reference velocity, tilt and thrust from reference acceleration) and yaw error wrapping.
- Decided: switching framework build order. (1) passive logging of η, threshold and ‖x‖, no switching; (2) measure the η floor on matched oracle runs; (3) gusts via Supervisor `addForce`, waypoint holds first, then in motion; (4) plant change (scale Ixx/Iyy) plus gust, expected to trip; (5) Algorithm 1 per decoupled chain. Open, not yet settled: weighted-norm threshold, re-anchoring x_m at each disturbance (both depart from the paper, check with professor), and excluding trim-breaking disturbances for now.
- Done: build step 1. `control_design/mismatch.py` (`MismatchMonitor`) propagates x_m with Ad, Bd and the commanded -Kx, anchors when the Q-weighted ‖x‖ > `CF_XMIN` (default 1.0), releases below half that, and returns η², den = ‖x‖²_Q + ‖u_m‖²_R and ‖x‖ with no ξ (xi_crit = sqrt(den/η²)). The controller logs these plus the full 12-state x and du. Trajectories are bit-identical to the oracle runs. Findings: waypoints never anchor (max ‖x‖ 0.86), so normal course flight leaves the monitor idle. A raw 0.5 m step on the matched plant gives η² ≈ 2.2e4: two saturated steps (16.5 mN·m commanded vs about 4.3 available) are a 13x share of it, and propagating x_m with the post-clip input still leaves 1.7e3 from 40° tilt nonlinearity, slew and velocity lag, magnified by x_m's open-loop integrator chain. Decided: keep the commanded input (paper-literal Eq. 13) and avoid saturation by test design; post-saturation input is an ablation only.
- Done: build step 2, `python control_design/eta_floor.py [label]` (steps via `CF_STEP_SIZE` / `CF_YAW_STEP`). Rendered, realtime and headless runs are bit-identical. Matched-plant min xi_crit by excursion: 0.05 m step 35, 0.1 m 6.7, 0.2 m 1.17, 0.5 m saturates (0.009). η² grows roughly with the 5th to 6th power of step size, so nonlinearity dominates, not velocity lag or slew. Waypoints and fig8 ≤ 1.5 m/s never anchor. Fig8 ≥ 2 m/s anchors 7 to 10 s and trips at any ξ > 0.0005. Decided: envelope is ≤ 1.5 m/s and excursions ‖x‖_Q ≲ 4. ξ is picked in step 4, between this floor and the planted-mismatch signal.
- Done: build step 3, gusts. `control_design/gusts.py` parses `CF_GUST="fx,fy,fz,start,duration"` (N, world frame, s); the controller applies it with `robot.getSelf().addForce(f, False)` every step it is active and logs it. R3.2 confirms the realised acceleration equals F/m within 5%. Sizing (`control_design/gust_sweep.py`): peak ‖x‖_Q 2 to 4 at hover needs 18 to 54% of weight. Decided: default gust is the most impulse-like in range, 0.15 N for 0.05 s (peak 2.14, ξ_crit 0.80 at hover). Finding: gusts inflate η far more than the no-gust floor (ξ_crit < 1 for every gust in range vs 6.7 for an unforced excursion of the same size), less so for shorter gusts, and more during motion (waypoint gusts 0.17 to 0.34). This makes R4.1 (separation) the key risk for step 4.
- Decided: step 4 tests the paper's actual claims (C1 no prior knowledge, C2 switch time scales with mismatch, C3 data efficiency vs baselines, C4 Definition 2 checked against an oracle u*), not just that it switches. See `claude/REQUIREMENTS.md` R4.1 to R4.6.
- **Process, from build step 3 on: requirements first, then tests, then code.** Requirements with IDs and pass/fail criteria live in `claude/REQUIREMENTS.md` and need Taran's approval before tests are written. Tests go in `control_design/tests/` (offline: `python -m pytest control_design/tests`; Webots, opt-in: `CF_WEBOTS_TESTS=1`). Every requirement gets randomised and edge-of-envelope cases, not just the scenario the code was written for. Commit per step, tests included, after both tiers pass.
- **Every departure from the paper is tracked in `claude/PAPER_DEVIATIONS.md`, categorized as equivalent, interpretation, modification or assumption gap. Add to it in the same session a choice is made.**
- Harness: `python control_design/run_tests.py <label>` runs the step, waypoint and figure-8 sweep headless through the real world file and logs to `claude/runs/`. The oracle baseline is label `oracle`. Do not run Webots tests on scratch worlds, Webots reopens the last world used.

## If you're not sure

If you're about to make a design decision that isn't already settled above, don't just pick one, flag it explicitly and ask, the same way the decisions above got made. If you find something in this repo that contradicts what's written here (a constant, a file path, a claim about what a script does), trust the repo and tell Taran the note here needs updating.

## Creating new files
Any new files like documentatio, instructions, etc that doesnt contain code/useful code for this project should be stored in the claude/ folder and untracked, not committed ot github
