#!/usr/bin/env bash
# Create the `gap` conda environment used for all GAP experiments.
# Usage: bash setup_env.sh [env_name]
set -euo pipefail
cd "$(dirname "$0")"
ENV_NAME="${1:-gap}"

conda env create -n "$ENV_NAME" -f environment.yml
PIP="conda run -n $ENV_NAME --no-capture-output pip"

# robomimic v0.5.0 (robosuite 1.5 support). --no-deps: its pins would downgrade diffusers/transformers.
$PIP install --no-deps "robomimic @ git+https://github.com/ARISE-Initiative/robomimic.git@v0.5.0"
# VC-1 (paper default backbone)
$PIP install "git+https://github.com/facebookresearch/eai-vc.git#subdirectory=vc_models"
# Optional: R3M backbone
# $PIP install "git+https://github.com/facebookresearch/r3m.git"

echo "Done. Activate with: conda activate $ENV_NAME"
