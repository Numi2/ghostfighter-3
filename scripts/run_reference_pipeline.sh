#!/usr/bin/env bash
set -euo pipefail
export MUJOCO_GL=${MUJOCO_GL:-egl}
python -m ghostfighter3.cli all --out reference_run --episodes 10 --steps 80 --epochs 3 --eval-episodes 5 --seed 7 --stress
