#!/usr/bin/env bash
# Generate StackCube-e motion-planning demos and replay them with the pd_ee_delta_pos controller
# (paper setting). Downstream policies use RGB only, so RGB is the default observation mode.
# The optional ManiSkill-only GAP pre-training (paper ablation, configs/conf_pretrain.yaml) also
# needs segmentation masks: pass OBS_MODE=rgb+segmentation.
#
# StackCube-e locks the cube yaw and uses a fixed spawn region; the official StackCube-v1 demos
# randomize the yaw over 360 degrees and do not match the evaluation distribution.
#
# Output: data/maniskill/demos/StackCube-e/motionplanning/trajectory.<OBS_MODE>.pd_ee_delta_pos.physx_cpu.h5
# Usage:  bash scripts/prepare_data.sh [DATA_DIR] [NUM_DEMOS] [NUM_PROCS] [OBS_MODE]
#   e.g.  bash scripts/prepare_data.sh data/maniskill/demos 1000 16 rgb+segmentation
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR="${1:-data/maniskill/demos}"
NUM_DEMOS="${2:-1000}"
NUM_PROCS="${3:-16}"
OBS_MODE="${4:-rgb}"
# Some systems ship an older libstdc++ than the conda env needs (CXXABI errors in sqlite3/ICU).
if [ -n "${CONDA_PREFIX:-}" ] && [ -f "$CONDA_PREFIX/lib/libstdc++.so.6" ]; then
  export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
fi

TRAJ="$DATA_DIR/StackCube-e/motionplanning/trajectory.h5"
if [ -f "$TRAJ" ]; then
  echo "Motion-planning demos already present: $TRAJ"
else
  python scripts/generate_demos.py -e StackCube-e -n "$NUM_DEMOS" --only-count-success \
    --num-procs "$NUM_PROCS" -b cpu --record-dir "$DATA_DIR" --traj-name trajectory
fi
python scripts/replay_demos.py \
  --traj-path "$TRAJ" \
  --use-first-env-state -c pd_ee_delta_pos -o "$OBS_MODE" \
  --save-traj --num-envs "$NUM_PROCS" -b physx_cpu
