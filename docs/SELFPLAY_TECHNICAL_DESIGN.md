# GhostFighter 3 Self-Play Technical Design

## Objective

GhostFighter 3 Self-Play replaces fixed scripted combat teachers with a population of learned policies trained through adversarial rollouts. The system keeps the real Unitree G1 29-DoF torque interface and validates the best policies in MuJoCo using the generated two-G1 duel model.

## Population

The league contains five role-conditioned policies:

- `striker`: optimized for pressure, damage, and forward engagement.
- `defender`: optimized for damage avoidance and distance management.
- `stabilizer`: optimized for balance, joint-margin preservation, and low fall rate.
- `evasive_mover`: optimized for lateral motion, ring control, and damage avoidance.
- `recovery_specialist`: optimized for recovering from bad spawn states, shoves, low torso height, and reduced upright score.

Each role has its own actor-critic network. During rollout, a red role policy fights a sampled opponent from the current population. Opponents are learned policies, not scripted styles. PPO updates are computed role by role, and the league is re-evaluated after each generation.

## Observation and action contracts

The self-play backend uses the same per-robot observation shape as the MuJoCo policy interface: normalized own joint positions and velocities, opponent joint state, own floating-base approximation, relative opponent motion, health, phase, and ring margins.

The action is a 29-dimensional normalized residual torque. The runtime controller converts it into actual torque by adding a stabilizing whole-body anchor and scaling the residual by joint-specific torque ranges. This preserves raw torque-level control while reducing early learning collapse.

## Rollout backend

`VectorizedG1CombatEnv` is a PyTorch batched environment designed for millions of policy steps. It is not intended to replace MuJoCo. Its purpose is large-scale population learning under the same Unitree G1 action contract. Checkpoints are then validated in MuJoCo with the generated `g1_duel_primitive.xml` model.

The backend supports CPU and CUDA. Scale is controlled by:

- `--num-envs`
- `--horizon`
- `--target-steps`
- `--ppo-epochs`
- `--device`

The generated `rollout_scale.json` records actual vectorized policy steps and measured throughput. The generated `rollout_scale_presets.json` records 1M, 10M, and 100M-step launch configurations.

## Ranking and diagnostics

After each generation, every role is evaluated against every other role. The system writes:

- `league_history.csv`: Elo per role per generation.
- `population_matches.csv`: pairwise match outcomes.
- `elo_table.csv`: final role ranking.
- `diversity_report.json`: pairwise action-space distances and entropy.
- `failure_modes.json`: fall-rate and worst-loss summaries.
- `selfplay_dashboard.png`: Elo, reward, damage, and exploitability plots.

Exploitability is approximated as each role's worst loss rate against the current population. It is not a formal NashConv calculation, but it is a practical early warning signal for policy collapse.

## Domain randomization

The self-play reset path samples randomization for:

- mass and inertia scale
- static and dynamic friction
- floor compliance
- latency and actuator delay
- motor strength
- joint damping
- IMU noise
- encoder noise
- contact restitution
- battery voltage sag
- thermal limits
- terrain slopes and roughness
- observation dropout
- external pushes

The randomization is curriculum-scaled from near-nominal at early generations to full ranges at later generations.

## Isaac Lab bridge

`ghostfighter3.isaac_lab_bridge` writes a task contract package and config manifest for moving the same contract to Isaac Lab. The bridge intentionally avoids importing Isaac Lab locally. It emits a concrete task contract package that can be copied into a custom Isaac Lab extension and connected to a Unitree G1 USD/MJCF asset.

## MuJoCo validation

The best population policy is converted into the same `.act(obs) -> torque` interface used by behavior-cloning policies. `eval-selfplay` and `selfplay-all` run raw and shielded MuJoCo validation, including stress ablations.

## Known boundary

This is still not a certified physical robot controller. The project provides a serious policy-learning, validation, and safety-filtering stack. Real hardware deployment requires platform-specific calibration, HIL tests, independent safety systems, and supervised dry-runs.
