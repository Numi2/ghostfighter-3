# GhostFighter 3: Unitree G1 Population Self-Play

GhostFighter 3 is a raw-torque 3D humanoid robot-combat research stack built around the Unitree G1 29-DoF model. This upgraded version adds population-based adversarial self-play, large-scale vectorized rollout training, domain randomization, MuJoCo validation, and an Isaac Lab export bridge.

The generated duel model starts from the bundled `g1_29dof_rev_1_0.xml`, keeps the Unitree G1 kinematic tree, free-floating pelvis, inertial metadata, joint limits, official joint names, and actuator force ranges, then creates a two-robot combat arena with procedural collision primitives so the repository runs without shipping large STL mesh files.

## What is included

- Unitree G1 29-DoF model parser.
- Two-G1 MuJoCo duel MJCF generator.
- Raw motor-torque control interface: 29 torque commands per robot, 58 actuators total in the duel model.
- Behavior-cloning baseline from torque teachers retained from the previous version.
- New population-based self-play with five roles: `striker`, `defender`, `stabilizer`, `evasive_mover`, and `recovery_specialist`.
- PPO-style self-play updates over a vectorized Unitree-G1 torque backend.
- Elo-style league scoring, approximate exploitability, action diversity, entropy, and failure-mode reports.
- Domain randomization for mass, inertia, friction, floor compliance, latency, motor strength, actuator delay, joint damping, IMU noise, encoder noise, contact restitution, battery voltage sag, thermal limits, terrain, observation dropout, and external pushes.
- MuJoCo high-fidelity validation of the self-play champion, both raw and shielded.
- Runtime torque safety shield with joint-limit, torque-rate, fall-risk, and thermal derating logic.
- Isaac Lab export package for GPU PhysX-scale training in an Isaac Lab installation.
- Dashboards, CSV/JSON reports, trained policy files, Torch checkpoints, GIF rendering, tests, Makefile, and scripts.

## Install

```bash
pip install -r requirements.txt
```

For headless rendering, the CLI sets `MUJOCO_GL=egl` by default.

## Run the upgraded self-play reference pipeline

```bash
python -m ghostfighter3.cli selfplay-all \
  --out reference_run_selfplay \
  --generations 2 \
  --num-envs 64 \
  --horizon 32 \
  --ppo-epochs 1 \
  --eval-envs 16 \
  --eval-steps 20 \
  --steps 60 \
  --eval-episodes 3 \
  --selfplay-hidden 64 \
  --seed 17 \
  --stress
```

This produces:

```text
reference_run_selfplay/generated/g1_duel_primitive.xml
reference_run_selfplay/generated/domain_randomization.json
reference_run_selfplay/models/selfplay_best.pt
reference_run_selfplay/models/selfplay_population/
reference_run_selfplay/reports/selfplay_training.csv
reference_run_selfplay/reports/league_history.csv
reference_run_selfplay/reports/elo_table.csv
reference_run_selfplay/reports/population_matches.csv
reference_run_selfplay/reports/diversity_report.json
reference_run_selfplay/reports/failure_modes.json
reference_run_selfplay/reports/rollout_scale.json
reference_run_selfplay/reports/selfplay_dashboard.png
reference_run_selfplay/reports/selfplay_mujoco_validation_dashboard.png
reference_run_selfplay/videos/ghostfighter3_selfplay_demo.gif
reference_run_selfplay/isaac_lab_export/
reference_run_selfplay/SELFPLAY_RUN_CARD.md
```

## Run a million-step self-play job

The vectorized backend accepts a target step count. On a CUDA machine, use a larger environment count. On CPU, reduce `--num-envs` and expect lower throughput.

```bash
python -m ghostfighter3.cli selfplay \
  --out runs/gf3_million \
  --target-steps 1000000 \
  --num-envs 4096 \
  --horizon 128 \
  --ppo-epochs 3 \
  --minibatch-size 16384 \
  --eval-envs 512 \
  --eval-steps 120 \
  --selfplay-hidden 256 \
  --device cuda
```

For tens or hundreds of millions of steps, increase `--target-steps`, checkpoint between jobs, and run inside Isaac Lab or another GPU simulator for higher-fidelity parallel physics.

## MuJoCo validation of a self-play policy

```bash
python -m ghostfighter3.cli eval-selfplay \
  --out runs/gf3_million \
  --policy runs/gf3_million/models/selfplay_best.pt \
  --eval-episodes 20 \
  --steps 120 \
  --stress
```

## Isaac Lab export

```bash
python -m ghostfighter3.cli isaac-export \
  --out runs/gf3_million \
  --isaac-num-envs 8192
```

The export writes a task package under `runs/gf3_million/isaac_lab_export/`. The repository does not vendor Isaac Lab because Isaac Lab is normally installed with Isaac Sim. The default, tested training path remains the Torch vectorized backend, while MuJoCo remains the validation backend.

## Older behavior-cloning baseline

The original GhostFighter 3 pipeline is still available:

```bash
python -m ghostfighter3.cli all \
  --out reference_run \
  --episodes 10 \
  --steps 80 \
  --epochs 3 \
  --eval-episodes 5 \
  --seed 7 \
  --stress
```

## Safety boundary

GhostFighter 3 is a simulation and research stack. It is not a certified physical robot controller. Physical deployment on a Unitree humanoid would still require system identification, current/torque calibration, hardware-in-the-loop testing, independent E-stop, thermal and collision-envelope validation, supervised low-torque dry-runs, and platform-specific SDK integration.
