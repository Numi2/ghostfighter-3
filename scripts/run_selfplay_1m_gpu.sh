#!/usr/bin/env bash
set -euo pipefail
python -m ghostfighter3.cli selfplay \
  --out runs/selfplay_1m \
  --device cuda \
  --num-envs 2048 \
  --horizon 64 \
  --target-steps 1000000 \
  --ppo-epochs 4 \
  --minibatch-size 32768 \
  --selfplay-hidden 256 \
  --eval-envs 512 \
  --eval-steps 120
