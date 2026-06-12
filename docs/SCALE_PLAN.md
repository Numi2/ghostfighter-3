# Rollout Scale Plan

The repository can run a small CPU reference training loop, but the intended use is GPU-parallel population self-play.

## 1M policy steps

```bash
python -m ghostfighter3.cli selfplay \
  --out runs/selfplay_1m \
  --device cuda \
  --num-envs 2048 \
  --horizon 64 \
  --target-steps 1000000 \
  --ppo-epochs 4 \
  --minibatch-size 32768
```

## 10M policy steps

```bash
python -m ghostfighter3.cli selfplay \
  --out runs/selfplay_10m \
  --device cuda \
  --num-envs 4096 \
  --horizon 96 \
  --target-steps 10000000 \
  --ppo-epochs 4 \
  --minibatch-size 65536
```

## 100M policy steps

```bash
python -m ghostfighter3.cli selfplay \
  --out runs/selfplay_100m \
  --device cuda \
  --num-envs 8192 \
  --horizon 128 \
  --target-steps 100000000 \
  --ppo-epochs 4 \
  --minibatch-size 131072
```

For serious claims, report the actual `reports/rollout_scale.json`, not just the requested target. Validate every major checkpoint in MuJoCo and keep the raw-vs-shielded stress ablation.


Generate Isaac Lab export separately after model generation:

```bash
python -m ghostfighter3.cli isaac-export --out runs/selfplay_100m --isaac-num-envs 8192
```
