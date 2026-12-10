#!/usr/bin/env bash
# GAP pre-training on the RoboMimic Lift proxy task (paper: 100 demos, 10k steps, VC-1).
# Output: runs/robomimic_lift_pretrain/checkpoints/pretrain_final.pt
# Usage: bash scripts/pretrain.sh [extra args for pretrain.py, e.g. --dataset-path X --track]
set -euo pipefail
cd "$(dirname "$0")/.."
python pretrain.py --config configs/conf_pretrain_lift.yaml "$@"
