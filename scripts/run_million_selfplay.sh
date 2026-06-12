#!/usr/bin/env bash
set -euo pipefail
export MUJOCO_GL=${MUJOCO_GL:-egl}
python -m ghostfighter3.cli selfplay \
  --out runs/gf3_million \
  --target-steps 1000000 \
  --num-envs ${NUM_ENVS:-4096} \
  --horizon ${HORIZON:-128} \
  --ppo-epochs ${PPO_EPOCHS:-3} \
  --minibatch-size ${MINIBATCH_SIZE:-16384} \
  --eval-envs ${EVAL_ENVS:-512} \
  --eval-steps ${EVAL_STEPS:-120} \
  --selfplay-hidden ${HIDDEN:-256} \
  --device ${DEVICE:-cuda}
