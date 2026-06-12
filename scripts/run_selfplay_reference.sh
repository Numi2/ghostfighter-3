#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export MUJOCO_GL=${MUJOCO_GL:-egl}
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
