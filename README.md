<div align="center">

<p style="display: flex; align-items: center; justify-content: center; gap: 1.25rem; flex-wrap: wrap; margin: 0;">
  <img src="media/gap_icon.jpg" width="100" alt="GAP logo">
  <span style="text-align: left;">
    <h1 style="border: none; margin: 0;">GAP: Geometric Anchor Pre-training<br>for Data-Efficient Visuomotor Learning of Manipulation Tasks</h1>
  </span>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.15836"><img src="https://img.shields.io/badge/Paper-arXiv-red?style=flat-square&labelColor=444444" alt="Paper arXiv"></a>
  <a href="https://lambdavi.github.io/gap"><img src="https://img.shields.io/badge/Project-Page-1f6feb?style=flat-square&labelColor=444444" alt="Project Page"></a>
</p>

**[Davide Buoso](https://lambdavi.github.io)**, Andrea Protopapa, Stefano Di Carlo, Francesca Pistilli, Giuseppe Averta

</div>

GAP improves data-efficient visuomotor policy learning in robotic manipulation by pre-training a lightweight spatial adapter on a simulated proxy task — without any action labels.

🎯 **Object-centric geometry:** regularizes spatial keypoints to track objects using free segmentation masks from simulation  
🔒 **Frozen VFMs:** keeps Vision Foundation Model weights fixed and shifts adaptation to a small spatial pooling module  
📉 **Beats bottleneck collapse:** prevents the adapter from overfitting to task-irrelevant visual shortcuts in low-data regimes  
🚀 **Strong few-shot transfer:** with only 15–50 demonstrations, GAP-regularized adapters consistently outperform end-to-end fine-tuning and high-capacity attention poolers (e.g., AFA) on RoboMimic and ManiSkill benchmarks when paired with a Diffusion Policy  

## 🔥 News

- **[2026/06/10]** Code release for ManiSkill experiments.
- **[2026/05/15]** Paper released on [arXiv](https://arxiv.org/abs/2605.15836). See the [project page](https://lambdavi.github.io/gap) for results and videos.
- **[Coming soon]** RoboMimic benchmark code and pre-trained checkpoints.

## 💡 Why GAP Works

In low-data regimes, utilizing frozen Vision Foundation Models (VFMs) shifts the adaptation burden onto a small spatial pooling module. With limited demonstrations, this adapter often suffers from **bottleneck collapse** — it overfits to task-irrelevant visual shortcuts (such as background textures) rather than learning robust, object-centric geometry.

GAP adds a lightweight, **action-free pre-training stage** for the spatial adapter using a simulated proxy task. By leveraging free object segmentation masks, GAP regularizes the adapter to produce spatial keypoints that:

1. **Accurately track objects** across views and timesteps
2. **Spread across object surfaces** rather than collapsing onto spurious features
3. **Remain stable** without requiring any expert action labels

When transferred to downstream manipulation tasks, the GAP-regularized adapter serves as a highly reliable coordinate interface for a Diffusion Policy.

## ⚙️ Environment Setup

GAP experiments can be set up with **Conda**. The reference configuration uses **PyTorch 2.7.1** and **ManiSkill 3.0.1**.

```bash
cd maniskill
conda env create -n gap -f environment.yml
conda activate gap
```

**Optional:** install additional backbone dependencies if needed:

```bash
pip install -e deps/Maniskill   # custom ManiSkill fork (if applicable)
pip install -e deps/r3m         # R3M backbone
pip install -e deps/vc1         # VC-1 backbone
```

Supported vision backbones include **DINOv2**, **DINOv3**, **VC-1**, **R3M**, and **LeRobot ResNet** variants. DINO weights are downloaded automatically via Hugging Face on first use.

## 📦 Data

Demonstrations should be stored in the **ManiSkill h5py format** with RGB (and optionally depth/segmentation) observations. Update `demo_path` in the config files to point to your dataset.

Example layout:

```
demos/
└── StackCube-v1/
    └── motionplanning/
        └── trajectory.rgb+segmentation+depth.pd_ee_delta_pos.physx_cpu.h5
```

Segmentation masks are used during GAP pre-training but are **not required** for downstream policy training.

## Shared architecture

Vision encoder + diffusion policy architecture is defined once in  
`gap/configs/shared_architecture.yaml` and merged into:

- `maniskill/configs/conf_pretrain.yaml`
- `robomimic/configs/conf_pretrain_lift.yaml`
- `maniskill/configs/conf_train.yaml`

Benchmark yaml files only contain dataset paths, object IDs, and run hyperparameters (batch size, iters, wandb). Change architecture in one place.

## 🧭 GAP Pre-training

GAP pre-trains only the spatial adapter on segmentation-supervised keypoint losses. No action labels, no Hydra.

Shared code lives in `gap/` (loss, encoder builder, trainer). Each benchmark has a thin `pretrain.py` + yaml config.

### ManiSkill

```bash
cd maniskill
conda activate gap   # see environment.yml
bash scripts/pretrain.sh --demo-path /path/to/demos/trajectory.rgb+segmentation+depth....h5
```

Or directly:

```bash
python maniskill/pretrain.py --config configs/conf_pretrain.yaml --demo-path /path/to/demos.h5
```

Checkpoint: `runs/maniskill_pretrain/checkpoints/pretrain_final.pt`

**Downstream StackCube training** (default config matches historical VC1 GAP runs):

```bash
cd maniskill
bash scripts/train.sh \
  --demo_path /path/to/StackCube-v1/demos.h5 \
  --pretrained_vision_encoder_path runs/maniskill_pretrain/checkpoints/pretrain_final.pt
```

Default settings in `configs/conf_train.yaml`: StackCube-v1, 50 demos, seed 7, VC1, spatial softmax v2, lr 0.001, frozen backbone.

### RoboMimic (Lift cube)

```bash
cd robomimic
bash scripts/pretrain.sh --dataset-path data/robomimic/datasets/lift/ph/image_seg.hdf5
```

Or directly:

```bash
python robomimic/pretrain.py --config configs/conf_pretrain_lift.yaml
```

Checkpoint: `runs/robomimic_lift_pretrain/checkpoints/pretrain_final.pt`

Metrics and keypoint visualizations are logged to **Weights & Biases** when `track: true` in the config (or pass `--track`). Scalars use the `pretrain/*` prefix (loss, center, spread, diversity, rigid); images include `keypoints` and `spatial_softmax_viz`.

The legacy Hydra-based RoboMimic pretrain (`train.py --config-name=train_mask_image_pretraining_dino`) is deprecated; use `pretrain.py` instead.

### RoboMimic downstream BC (Square + DINO GAP)

After RoboMimic GAP pretrain, train diffusion policy on Square:

```bash
cd robomimic
bash scripts/train_square_dino.sh \
  DATASET_PATH=/path/to/square/ph/image.hdf5 \
  GAP_CKPT=runs/robomimic_lift_pretrain/checkpoints/pretrain_final.pt
```

Or with Hydra directly:

```bash
cd robomimic
python train.py --config-name=train_diffusion_unet_image_square_vc1_gap \
  task.dataset_path=/path/to/square/ph/image.hdf5 \
  training.pretrained_obs_encoder_checkpoint=runs/robomimic_lift_pretrain/checkpoints/pretrain_final.pt
```

Config: `diffusion_policy/config/train_diffusion_unet_image_square_vc1_gap.yaml`  
Uses shared VC1 architecture from `gap/configs/shared_architecture.yaml`.

## 🚀 Downstream Policy Training

After GAP pre-training, train a Diffusion Policy on your target task with the frozen backbone and GAP-regularized adapter:

```bash
cd maniskill
bash scripts/train.sh \
  --demo_path /path/to/demos/trajectory.rgb+segmentation+depth.pd_ee_delta_pos.physx_cpu.h5 \
  --pretrained_vision_encoder_path runs/maniskill_pretrain/checkpoints/pretrain_final.pt
```

Or override individual settings:

```bash
python train.py \
  --config configs/conf_train.yaml \
  --env_id StackCube-v1 \
  --demo_path /path/to/demos/trajectory.rgb+segmentation+depth.pd_ee_delta_pos.physx_cpu.h5 \
  --num_demos 50 \
  --vision_model vc1 \
  --spatial_softmax_version v2 \
  --pretrained_encoder \
  --freeze_backbone \
  --pretrained_vision_encoder_path runs/<pretrain_run>/checkpoints/pretrain_final.pt
```

Key settings in `configs/conf_train.yaml`:

| Argument | Description |
|----------|-------------|
| `num_demos` | Number of expert demonstrations (15–50 for few-shot) |
| `spatial_softmax_strategy` | Pooling strategy: `vanilla` or `afa` |
| `spatial_softmax_version` | Adapter version (`v1` or `v2`) |
| `num_keypoints` | Number of spatial keypoints |
| `fusion_mode` | Multi-camera fusion: `early` or `late` |
| `freeze_adapters` | Freeze GAP adapter, train only the policy head |

Evaluation runs automatically during training. Results are logged to TensorBoard and optionally Weights & Biases.

## 🏗️ Repository Structure

```
GAP/
├── gap/                    # Shared GAP core (loss, encoder, trainer, datasets)
├── maniskill/              # ManiSkill benchmark (pretrain + policy training)
│   ├── pretrain.py
│   ├── train.py
│   └── configs/
├── robomimic/              # RoboMimic benchmark
│   ├── pretrain.py
│   └── configs/
└── media/
```

## Citation

If you find this work useful in your research, please cite:

```bibtex
@article{buoso2026gap,
  title   = {{GAP}: Geometric Anchor Pre-training for Data-Efficient Visuomotor Learning of Manipulation Tasks},
  author  = {Buoso, Davide and Protopapa, Andrea and Di Carlo, Stefano and Pistilli, Francesca and Averta, Giuseppe},
  journal = {arXiv preprint arXiv:2605.15836},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.15836}
}
```

## Acknowledgements

We gratefully acknowledge the following open-source projects:

- [ManiSkill](https://github.com/haosulab/ManiSkill)
- [Diffusion Policy](https://github.com/real-stanford/diffusion_policy)
- [DINOv2 / DINOv3](https://github.com/facebookresearch/dinov3)
- [VC-1](https://github.com/facebookresearch/eai-vc)
- [R3M](https://github.com/facebookresearch/r3m)
- [RoboMimic](https://github.com/ARISE-Initiative/robomimic)
