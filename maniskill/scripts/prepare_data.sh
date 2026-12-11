#!/usr/bin/env bash
# Generate StackCube-e motion-planning demos and replay them with RGB + segmentation + depth
# observations and the pd_ee_delta_pos controller (paper setting).
#
# StackCube-e locks the cube yaw and uses a fixed spawn region; the official StackCube-v1 demos
# randomize the yaw over 360 degrees and do not match the evaluation distribution.
#
# Output: data/maniskill/demos/StackCube-e/motionplanning/trajectory.rgb+segmentation+depth.pd_ee_delta_pos.physx_cpu.h5
# Usage:  bash scripts/prepare_data.sh [DATA_DIR] [NUM_DEMOS] [NUM_PROCS]
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR="${1:-data/maniskill/demos}"
NUM_DEMOS="${2:-1000}"
NUM_PROCS="${3:-16}"
# Some systems ship an older libstdc++ than the conda env needs (CXXABI errors in sqlite3/ICU).
if [ -n "${CONDA_PREFIX:-}" ] && [ -f "$CONDA_PREFIX/lib/libstdc++.so.6" ]; then
  export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
fi

python scripts/generate_demos.py -e StackCube-e -n "$NUM_DEMOS" --only-count-success \
  --num-procs "$NUM_PROCS" -b cpu --record-dir "$DATA_DIR" --traj-name trajectory
python scripts/replay_demos.py \
  --traj-path "$DATA_DIR/StackCube-e/motionplanning/trajectory.h5" \
  --use-first-env-state -c pd_ee_delta_pos -o rgb+segmentation+depth \
  --save-traj --num-envs "$NUM_PROCS" -b physx_cpu
