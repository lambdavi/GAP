#!/usr/bin/env bash
# Download RoboMimic (v1.5, robosuite 1.5.x) demos and render the observations GAP needs.
#   1. Lift (proxy task): RGB + element segmentation, first 100 demos -> lift/ph/image_seg.hdf5
#   2. Can / Square / Tool Hang (downstream): RGB image datasets      -> <task>/ph/image.hdf5
# Usage: bash scripts/prepare_data.sh [DATA_DIR]   (default: data/robomimic/datasets)
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR="${1:-data/robomimic/datasets}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

python -m robomimic.scripts.download_datasets \
  --download_dir "$DATA_DIR" --tasks lift can square tool_hang \
  --dataset_types ph --hdf5_types raw

# GAP proxy data (paper: 100 Lift trajectories, 84x84, agent-view + wrist camera)
python scripts/generate_seg_dataset.py \
  --dataset "$DATA_DIR/lift/ph/demo_v15.hdf5" \
  --output "$DATA_DIR/lift/ph/image_seg.hdf5" \
  --n 100 --height 84 --width 84 --cameras agentview robot0_eye_in_hand

# Downstream image datasets
for task in can square; do
  python -m robomimic.scripts.dataset_states_to_obs \
    --dataset "$DATA_DIR/$task/ph/demo_v15.hdf5" --output_name image.hdf5 --done_mode 2 \
    --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84 \
    --exclude-next-obs --compress
done
python -m robomimic.scripts.dataset_states_to_obs \
  --dataset "$DATA_DIR/tool_hang/ph/demo_v15.hdf5" --output_name image.hdf5 --done_mode 2 \
  --camera_names sideview robot0_eye_in_hand --camera_height 240 --camera_width 240 \
  --exclude-next-obs --compress
