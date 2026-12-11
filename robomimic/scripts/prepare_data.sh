#!/usr/bin/env bash
# Prepare RoboMimic data for GAP.
#   1. Lift (GAP proxy task): download the v1.5 demos and render RGB + element segmentation for the
#      first 100 demos -> lift/ph/image_seg.hdf5 (robosuite 1.5.1).
#   2. Can / Square / Tool Hang (downstream): download the Diffusion Policy image datasets used in
#      the paper, unchanged -> <task>/ph/image.hdf5
# Usage: bash scripts/prepare_data.sh [DATA_DIR] [TASKS...]
#   (default: data/robomimic/datasets, tasks can square tool_hang; Tool Hang is 66.5 GB)
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR="${1:-data/robomimic/datasets}"; shift || true
if [ $# -gt 0 ]; then TASKS=("$@"); else TASKS=(can square tool_hang); fi
export MUJOCO_GL="${MUJOCO_GL:-egl}"

# GAP proxy data (paper: 100 Lift trajectories, 84x84, agent-view + wrist camera)
python -m robomimic.scripts.download_datasets \
  --download_dir "$DATA_DIR" --tasks lift --dataset_types ph --hdf5_types raw
python scripts/generate_seg_dataset.py \
  --dataset "$DATA_DIR/lift/ph/demo_v15.hdf5" \
  --output "$DATA_DIR/lift/ph/image_seg.hdf5" \
  --n 100 --height 84 --width 84 --cameras agentview robot0_eye_in_hand

# Downstream image datasets (Diffusion Policy release)
python scripts/download_dp_datasets.py --out "$DATA_DIR" --tasks "${TASKS[@]}"
