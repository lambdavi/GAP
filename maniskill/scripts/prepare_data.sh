#!/usr/bin/env bash
# Download the official StackCube-v1 motion-planning demos and replay them with
# RGB + segmentation + depth observations and the pd_ee_delta_pos controller.
# Output: data/maniskill/demos/StackCube-v1/motionplanning/trajectory.rgb+segmentation+depth.pd_ee_delta_pos.physx_cpu.h5
# Usage: bash scripts/prepare_data.sh [DATA_DIR]   (default: data/maniskill/demos)
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR="${1:-data/maniskill/demos}"

python -m mani_skill.utils.download_demo StackCube-v1 -o "$DATA_DIR"
python -m mani_skill.trajectory.replay_trajectory \
  --traj-path "$DATA_DIR/StackCube-v1/motionplanning/trajectory.h5" \
  --use-first-env-state -c pd_ee_delta_pos -o rgb+segmentation+depth \
  --save-traj --num-envs 10 -b physx_cpu
