# Rollout Scale and Domain Randomization

## Massive rollout scale

The upgraded pipeline separates fast rollout generation from MuJoCo validation:

1. Use `VectorizedG1CombatEnv` or Isaac Lab for millions of policy steps.
2. Save league checkpoints and the champion policy.
3. Validate selected checkpoints in MuJoCo using the generated two-Unitree-G1 duel model.

A million-step run:

```bash
python -m ghostfighter3.cli selfplay \
  --out runs/gf3_million \
  --target-steps 1000000 \
  --num-envs 4096 \
  --horizon 128 \
  --ppo-epochs 3 \
  --minibatch-size 16384 \
  --device cuda
```

A 100M-step run:

```bash
python -m ghostfighter3.cli selfplay \
  --out runs/gf3_100m \
  --target-steps 100000000 \
  --num-envs 8192 \
  --horizon 256 \
  --ppo-epochs 4 \
  --minibatch-size 32768 \
  --eval-envs 1024 \
  --eval-steps 160 \
  --selfplay-hidden 384 \
  --device cuda
```

The exact throughput depends on hardware. `reports/rollout_scale.json` records the actual completed vectorized policy steps and measured steps per second.

## Domain randomization terms

The training backend samples the following per environment/episode:

- mass scale
- inertia scale
- static friction
- dynamic friction
- floor compliance
- sensor latency steps
- actuator delay steps
- motor strength
- joint damping scale
- IMU noise
- encoder noise
- contact restitution
- battery voltage scale
- thermal limit scale
- terrain slope x/y
- terrain roughness
- external push probability and force
- observation dropout probability

The same config is exported to `generated/domain_randomization.json` and into the Isaac Lab task export.
