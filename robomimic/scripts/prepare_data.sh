#!/usr/bin/env bash
# Prepare RoboMimic data for GAP.
#   1. Lift (GAP proxy task, always built): download the v1.5 demos and render RGB + element
#      segmentation for the first 100 demos -> lift/ph/image_seg.hdf5 (robosuite 1.5.1).
#   2. Downstream tasks: download the Diffusion Policy image datasets used in the paper,
#      unchanged -> <task>/ph/image.hdf5
# Usage: bash scripts/prepare_data.sh [DATA_DIR] [TASKS...]
#   DATA_DIR default: data/robomimic/datasets
#   TASKS default: can square (2.0 GB + 2.6 GB). tool_hang (66.5 GB) is opt-in.
#   TASKS=lift builds only the pre-training data (e.g. for ManiSkill-only users).
# Examples:
#   bash scripts/prepare_data.sh                                      # Lift + Can + Square
#   bash scripts/prepare_data.sh data/robomimic/datasets lift         # Lift only
#   bash scripts/prepare_data.sh data/robomimic/datasets can square tool_hang
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR="${1:-data/robomimic/datasets}"; shift || true
if [ $# -gt 0 ]; then TASKS=("$@"); else TASKS=(can square); fi
export MUJOCO_GL="${MUJOCO_GL:-egl}"

DOWNSTREAM=()
for t in "${TASKS[@]}"; do
  case "$t" in
    lift) ;;
    can|square|tool_hang) DOWNSTREAM+=("$t") ;;
    *) echo "unknown task: $t (expected lift, can, square, tool_hang)" >&2; exit 1 ;;
  esac
done

# GAP proxy data (paper: 100 Lift trajectories, 84x84, agent-view + wrist camera)
if [ -f "$DATA_DIR/lift/ph/image_seg.hdf5" ]; then
  echo "Lift proxy data already present: $DATA_DIR/lift/ph/image_seg.hdf5"
else
  python -m robomimic.scripts.download_datasets \
    --download_dir "$DATA_DIR" --tasks lift --dataset_types ph --hdf5_types raw
  python scripts/generate_seg_dataset.py \
    --dataset "$DATA_DIR/lift/ph/demo_v15.hdf5" \
    --output "$DATA_DIR/lift/ph/image_seg.hdf5" \
    --n 100 --height 84 --width 84 --cameras agentview robot0_eye_in_hand
fi

# Downstream image datasets (Diffusion Policy release)
if [ ${#DOWNSTREAM[@]} -gt 0 ]; then
  python scripts/download_dp_datasets.py --out "$DATA_DIR" --tasks "${DOWNSTREAM[@]}"
fi
