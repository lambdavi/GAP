#!/bin/bash
#SBATCH --job-name=new_gap
#SBATCH --output=logs/jobs/%x_%A_%a.log    # %x=job-name, %A=job-id, %a=array-idx
#SBATCH --error=logs/jobs/%x_%A_%a.err
#SBATCH --mem=24G
#SBATCH --gpus=1
#SBATCH --partition=gpu_a40
#SBATCH --time 8:00:00

echo "Job started!"
source ~/.bashrc
cd $HOME/gap_release/maniskill || exit 1

# Create logs directory
mkdir -p logs/jobs

# Activate conda environment
echo "Activating conda environment 'gap'..."
if ! conda activate gap 2>/dev/null; then
    source activate gap
fi

# Call conf_api if it exists
#if [ -f "./conf_api.sh" ]; then
#    bash ./conf_api.sh
#fi

echo "Successfully activated conda environment"
echo "Python: $(which python)"
echo "Python version: $(python --version)"
python train.py --env_id StackCube-v1 --config configs/conf_train.yaml --demo_path /mnt/beegfs-compat/dbuoso/maniskill/demos/StackCube-v1/motionplanning/trajectory.rgb+segmentation+depth.pd_ee_delta_pos.physx_cpu.h5 --num_demos 15 --seed 42 --wandb_group dino_v3_gap_StackCube-v1_50_map_v2 --wandb_project_name release --lr 0.001 --spatial_softmax_version v2 --spatial_softmax_strategy none --vc1_interpolation --temperature 1 --vit_upsample_first --vision_model dino_v3 --freeze_backbone --pretrained_encoder --freeze_backbone