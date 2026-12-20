# Crazyflie switching-framework port

Taran's graduate research: port the switching framework from Athalye, Vamvoudakis and Antsaklis (IJRNC 2026, `claude/Research Paper.pdf`) to a Crazyflie in this Webots repo. Sim only. The paper is the plan. Read `claude/STATUS.md` first; it holds current state and next steps.

## Work autonomously

Don't wait for approval on requirements, tests, code or runs. Decide, log the decision, keep going, and list your calls in the end-of-run summary.

## Guardrails

- Pass/fail comes only from the paper or exact math (closed forms, identities, recomputes from logs) at tight tolerances. A threshold with neither behind it is reported, not graded. A sim result that breaks a paper assumption is reported as an assumption gap.
- Never loosen a criterion or tune settings to make scored runs pass. Fix the code or the math. Keep held-out seeds unseen until the final confirmation run.
- Don't commit, push or delete run data without asking. Commits are attributed to Taran only, with no Claude trailer.
- Log decisions in `claude/DECISIONS.md` and departures from the paper in `claude/PAPER_DEVIATIONS.md`. Update `claude/STATUS.md` when you finish a chunk of work.

## Style

Be direct. Don't use em dashes. Skip the control-theory basics and explain what is non-obvious about the implementation. If the repo contradicts a note, trust the repo and fix the note.

## Reference

- Paper steps: 1 LQR, 2 η-tracking, 3 switching certificate, 4 Algorithm 1. Claims C1 to C4. The repo's build steps (1 to 5, R, RR, L, M) are a different numbering: build step 5 is paper step 4.
- Tests: `python -m pytest control_design/tests`; add `CF_WEBOTS_TESTS=1` for Webots. Requirements live in `claude/REQUIREMENTS.md`.
- Profiles are set with `CF_PROFILE`: `cf21_vicon` (current lab profile), `cf21_lighthouse` (default), `ideal` (legacy). Harness: `python control_design/run_tests.py <label>` writes logs to `claude/runs/`. Use `CF_WORKERS=2` when the machine is busy. Never run Webots on scratch worlds.
- Non-code files go in gitignored `claude/`; see `claude/README.md`. Don't touch `.vscode/`, `control_design/analyze_motor_step.py` or `plant_id_50.csv`.
