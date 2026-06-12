#!/usr/bin/env bash
set -euo pipefail
python -m ghostfighter3.cli all --out reference_run --episodes 6 --steps 90 --epochs 3 --eval-episodes 3 --seed 7 --stress
