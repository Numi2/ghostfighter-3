# GhostFighter 3 Self-Play Upgrade

This upgrade replaces the previous scripted-teacher-only story with a population-based adversarial learning system.

## Population

The league contains five policy roles:

- `striker`: optimizes pressure, range closing, and damage.
- `defender`: optimizes damage avoidance, health preservation, and controlled spacing.
- `stabilizer`: optimizes upright posture, conservative torque, and fall avoidance.
- `evasive_mover`: optimizes lateral movement, range changes, ring margin, and damage avoidance.
- `recovery_specialist`: starts from degraded posture and optimizes regain of height/uprightness.

Each role has its own actor-critic policy. Training rollouts are adversarial: the active role fights sampled opponents from the current population, not fixed combat scripts. Role-specific rewards bias the curriculum, but actions come from the learned population.

## Metrics

The self-play runner writes:

- `selfplay_training.csv`: PPO loss, entropy, rollout return, damage rate, hit rate, fall rate, cumulative vectorized steps.
- `population_matches.csv`: pairwise role-vs-role outcomes.
- `league_history.csv`: Elo, approximate exploitability, diversity, entropy per generation.
- `elo_table.csv`: final ranking.
- `diversity_report.json`: pairwise action L2, cosine similarity, entropy.
- `failure_modes.json`: fall rates, hit rates, and worst loss rates per role.
- `rollout_scale.json`: backend, device, env count, steps, elapsed time, throughput, and randomization ranges.

## Training backend

`VectorizedG1CombatEnv` is a Torch vectorized backend preserving the Unitree G1 29-DoF torque interface and GhostFighter observation contract. It is optimized for large rollout counts and league training. It is not intended to replace MuJoCo. MuJoCo validates checkpoints after self-play.

## High-fidelity validation

`eval-selfplay` loads `models/selfplay_best.pt` and runs it in the generated two-G1 MuJoCo duel model. Validation can be raw, shielded, nominal, or stressed. This keeps the training loop fast while forcing the champion through the real-model MuJoCo stack before claims are made.
