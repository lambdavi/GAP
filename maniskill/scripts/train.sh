#!/usr/bin/env bash
# Diffusion policy on ManiSkill StackCube-e with the GAP-initialized encoder
# (default checkpoint: RoboMimic Lift pre-training, see robomimic/scripts/pretrain.sh).
# Usage: bash scripts/train.sh [--num_demos 15|20|30|50] [--seed N] [other train.py args]
# Reported metric: eval/success_once.
set -euo pipefail
cd "$(dirname "$0")/.."
python train.py --config configs/conf_train.yaml "$@"
