#!/usr/bin/env bash
# Diffusion policy on RoboMimic with the GAP-initialized VC-1 encoder.
# Usage: bash scripts/train.sh <task: can|square|tool_hang> <num_demos: 15|20|30|50> <seed> [hydra overrides...]
# Env vars: DATA_DIR (default data/robomimic/datasets), GAP_CKPT (default Lift pretrain output;
#           GAP_CKPT=none trains the no-GAP baseline: same frozen VC-1, randomly initialized adapters).
set -euo pipefail
cd "$(dirname "$0")/.."
TASK="${1:?task: can|square|tool_hang}"; DEMOS="${2:?num demos}"; SEED="${3:?seed}"; shift 3
DATA_DIR="$(realpath "${DATA_DIR:-data/robomimic/datasets}")"
GAP_CKPT="${GAP_CKPT:-runs/robomimic_lift_pretrain/checkpoints/pretrain_final.pt}"
if [ "$GAP_CKPT" = "none" ]; then GAP_CKPT=null; elif [[ "$GAP_CKPT" != hf://* ]]; then GAP_CKPT="$(realpath "$GAP_CKPT")"; fi
export MUJOCO_GL="${MUJOCO_GL:-egl}"

python train.py --config-name=train_diffusion_unet_image_vc1_gap \
  task="${TASK}_image" \
  task.dataset_path="$DATA_DIR/$TASK/ph/image.hdf5" \
  max_train_episodes="$DEMOS" \
  training.seed="$SEED" \
  training.pretrained_obs_encoder_checkpoint="$GAP_CKPT" \
  "$@"
