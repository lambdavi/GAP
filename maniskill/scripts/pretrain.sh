#!/usr/bin/env bash
# OPTIONAL: GAP pre-training on ManiSkill data (paper ablation). The main results use the
# RoboMimic Lift checkpoint (robomimic/scripts/pretrain.sh).
# Usage: bash scripts/pretrain.sh [--demo-path X] [--track] [other pretrain.py args]
set -euo pipefail
cd "$(dirname "$0")/.."
python pretrain.py --config configs/conf_pretrain.yaml "$@"
