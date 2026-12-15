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

- **[2026/12/10]** First public code release: GAP pre-training, losses, and diffusion-policy training/evaluation for RoboMimic (Can, Square, Tool Hang) and ManiSkill (StackCube).
- **[2026/05/15]** Paper released on [arXiv](https://arxiv.org/abs/2605.15836). See the [project page](https://lambdavi.github.io/gap) for results and videos.

### ⏳ Coming soon

- Scripts that reproduce every table and ablation of the paper end-to-end (all demo budgets, seeds, and baselines: E-E fine-tuning, frozen VFM + SS, AFA).
- Pre-trained GAP checkpoints and trained policies on the Hugging Face Hub.

## 💡 Why GAP Works

In low-data regimes, utilizing frozen Vision Foundation Models (VFMs) shifts the adaptation burden onto a small spatial pooling module. With limited demonstrations, this adapter often suffers from **bottleneck collapse** — it overfits to task-irrelevant visual shortcuts (such as background textures) rather than learning robust, object-centric geometry.

GAP adds a lightweight, **action-free pre-training stage** for the spatial adapter using a simulated proxy task. By leveraging free object segmentation masks, GAP regularizes the adapter to produce spatial keypoints that:

1. **Accurately track objects** across views and timesteps
2. **Spread across object surfaces** rather than collapsing onto spurious features
3. **Remain stable** without requiring any expert action labels

When transferred to downstream manipulation tasks, the GAP-regularized adapter serves as a highly reliable coordinate interface for a Diffusion Policy.

## ⚙️ Installation

One conda environment covers both benchmarks (Linux + NVIDIA GPU; PyTorch 2.7.1, ManiSkill 3.0.1, robosuite 1.5.1, robomimic v0.5.0):

```bash
bash setup_env.sh          # creates the `gap` env from environment.yml, then installs robomimic and VC-1
conda activate gap
```

`setup_env.sh` installs robomimic with `--no-deps` (its pins would downgrade `diffusers`/`transformers`) and VC-1 from [eai-vc](https://github.com/facebookresearch/eai-vc). DINOv2/v3 weights are downloaded from Hugging Face on first use. For headless rendering set `MUJOCO_GL=egl` (the scripts do this by default). On clusters whose compute nodes have no internet access, cache the Hugging Face files once from a login node: robomimic v0.5.0 loads the CLIP tokenizer on import (`python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('openai/clip-vit-large-patch14')"`), and VC-1 downloads its weights to `site-packages/model_ckpts/` on first use.

## 📦 Data

**RoboMimic** (GAP proxy data + downstream tasks):

```bash
cd robomimic
bash scripts/prepare_data.sh      # -> data/robomimic/datasets/<task>/ph/{image_seg,image}.hdf5
                                  #    optional: [DATA_DIR] [TASKS...], e.g. data/robomimic/datasets can square
```

This downloads the official v1.5 Lift demos and renders RGB + per-element segmentation for the first 100 of them (`lift/ph/image_seg.hdf5`, used only for GAP pre-training). For the downstream tasks it downloads the [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) image datasets used in the paper, unchanged: Can (2.0 GB), Square (2.6 GB) and Tool Hang (66.5 GB). Only these files are fetched from the 85 GB release archive (`scripts/download_dp_datasets.py`).

**ManiSkill** (StackCube):

```bash
cd maniskill
bash scripts/prepare_data.sh      # -> data/maniskill/demos/StackCube-e/motionplanning/trajectory.rgb+segmentation+depth.pd_ee_delta_pos.physx_cpu.h5
```

This generates ~1000 StackCube-e demonstrations with ManiSkill's motion-planning solver (a few minutes on CPU) and replays them with RGB + segmentation + depth observations and the `pd_ee_delta_pos` controller (~17 GB). Do not use the official StackCube-v1 demos: their cubes have random yaw, which does not match the StackCube-e evaluation distribution.

Segmentation masks are only used for GAP pre-training; downstream policies see RGB only.

## 🧭 Usage

All settings that define the method live in `gap/configs/shared_architecture.yaml` (encoder + GAP loss) and are merged into every benchmark config.

### 1. GAP pre-training (Lift proxy task, action-free)

```bash
cd robomimic
bash scripts/pretrain.sh          # add --track to log to Weights & Biases
```

Trains only the spatial adapter (frozen VC-1) for 10k steps on 100 Lift trajectories using the simulator segmentation masks. Output: `robomimic/runs/robomimic_lift_pretrain/checkpoints/pretrain_final.pt`. This single checkpoint initializes the encoder for **all** downstream tasks. Keypoint overlays are written to `runs/.../vis_keypoints/`.

### 2. Downstream: RoboMimic (Can, Square, Tool Hang)

```bash
cd robomimic
bash scripts/train.sh square 50 0          # <task: can|square|tool_hang> <num_demos> <seed> [hydra overrides]
GAP_CKPT=none bash scripts/train.sh square 50 0   # baseline: same frozen VC-1, adapters not GAP-initialized
```

Config: `robomimic/diffusion_policy/config/train_diffusion_unet_image_vc1_gap.yaml` (Diffusion Policy U-Net, 1000 epochs, batch 512, lr 1e-4). The metric is `test/mean_score` (success rate over 100 rollouts, evaluated every 200 epochs). A trained checkpoint can be re-evaluated with:

```bash
python eval.py -c <run_dir>/checkpoints/latest.ckpt -o <out_dir>
```

### 3. Downstream: ManiSkill (StackCube)

```bash
cd maniskill
bash scripts/train.sh --num_demos 50 --seed 7
```

Config: `maniskill/configs/conf_train.yaml` (50k iterations, batch 256, lr 1e-3, U-Net dims [64, 128, 256]). By default it loads the RoboMimic Lift GAP checkpoint from step 1. The reported metric is `eval/success_once` over 100 evaluation episodes (logged to TensorBoard, and to W&B with `track: true`).

The task is **StackCube-e** (`maniskill/env/stack_cube_e.py`): StackCube-v1 with the cube z-rotation locked and cubes spawned in a fixed region. Demonstrations are generated in StackCube-e itself (see *Data*). The policy state is joint positions + TCP pose (`include_velocity: false`).

A ManiSkill-only pre-training (paper ablation) is available with `bash scripts/pretrain.sh` and `configs/conf_pretrain.yaml`.

## 📐 Paper settings

| | Setting |
|---|---|
| Backbone | VC-1 ViT-B, frozen (`vision_model: vc1`; `dino_v2`, `dino_v2_s`, `lerobot_resnet18`, … also supported) |
| Input resolution | frames resized to 128×128 (paper setting; 126×126 for DINO patch 14) and ImageNet-normalized inside the ViT backbone (`vit_input_size`; native 224 also supported, the GAP checkpoint and policy must use the same value) |
| Pre-training augmentation | per image: colour jitter, grayscale, solarize, blur, noise; random crop (20% padding) and horizontal/vertical flips applied to image and segmentation alike (`augmentation` in the pre-training configs, `gap/augment.py`) |
| Pre-training precision | TF32 matmuls and bf16 autocast for the encoder forward pass, loss in fp32 (`mixed_precision: bf16`; set `no` for fp32). Loss curves match fp32 at about 1.9x the speed on an A100 |
| Adapter | per-camera 3×3 conv → 1×1 conv → spatial softmax, K = 16 keypoints per view, 2 views |
| GAP loss | λ_c = 0.3 (centroid), λ_s = 0.5 (spread, σ_target = 0.8·√(A/π)), λ_d = 2.0 (diversity, δ_min = 0.15) |
| Proxy pre-training | RoboMimic Lift, 100 demos, 10k steps, batch 64, lr 1e-4 (cosine) |
| Entity groups (Lift) | robosuite element IDs `[71, 73, 76, 85]`, 4 keypoints each |
| Demo budgets | 15 / 20 / 30 / 50 demonstrations, 3 seeds |

Notes:

- The repository also contains an optional temporal-rigidity loss (`use_rigid_loss`). It is **disabled** and was not part of the paper's method.
- Segmentation IDs depend on the robosuite version. The Lift IDs above are for robosuite 1.5.1; run `python scripts/generate_seg_dataset.py ... --print-ids` to inspect them.
- The released RoboMimic stack uses robosuite 1.5.1 / robomimic v0.5.0. The paper's downstream numbers were produced with the original Diffusion Policy stack (robosuite 1.2.0). The Diffusion Policy datasets were rendered with robosuite 1.2.0 and are loaded unchanged (their controller config is converted to the robosuite 1.5 format at load time). Rollouts under robosuite 1.5.1 have the same scene geometry and camera poses but slightly different lighting and textures, so success rates can be a few points below the paper.

## 🏗️ Repository Structure

```
GAP/
├── setup_env.sh / environment.yml   # one environment for both benchmarks
├── gap/                             # shared GAP core
│   ├── configs/shared_architecture.yaml   # encoder + GAP loss (paper settings)
│   ├── loss.py                      # L_center, L_spread, L_div
│   ├── encoder.py                   # frozen VFM + spatial adapter + spatial softmax
│   ├── augment.py                   # pre-training image augmentation (image + mask aligned)
│   ├── trainer.py                   # action-free GAP pre-training loop
│   └── datasets/                    # RGB + segmentation loaders (RoboMimic, ManiSkill)
├── robomimic/
│   ├── pretrain.py                  # GAP pre-training entry point
│   ├── train.py / eval.py           # Diffusion Policy training / evaluation (Hydra)
│   ├── configs/conf_pretrain_lift.yaml
│   ├── scripts/                     # prepare_data.sh, download_dp_datasets.py, generate_seg_dataset.py, pretrain.sh, train.sh
│   └── diffusion_policy/            # Diffusion Policy code base + GAP encoder integration
├── maniskill/
│   ├── pretrain.py / train.py
│   ├── configs/                     # conf_pretrain.yaml, conf_train.yaml
│   ├── env/stack_cube_e.py          # StackCube-e task
│   ├── scripts/                     # prepare_data.sh, generate_demos.py, replay_demos.py, pretrain.sh, train.sh
│   └── diffusion_policy/            # policy, backbones, adapters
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

## License

The GAP code is released under the [MIT License](LICENSE), Copyright (c) 2026 Davide Buoso, Politecnico di Torino.
Code derived from [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) (`robomimic/diffusion_policy/`, MIT) and from the [ManiSkill](https://github.com/haosulab/ManiSkill) diffusion policy baseline (`maniskill/diffusion_policy/`, Apache-2.0) keeps its original license; see [NOTICE](NOTICE).
The default backbone, [VC-1](https://github.com/facebookresearch/eai-vc), is not included in this repository and is licensed CC BY-NC 4.0, so it may not be used commercially.

## Acknowledgements

We gratefully acknowledge the following open-source projects:

- [ManiSkill](https://github.com/haosulab/ManiSkill)
- [Diffusion Policy](https://github.com/real-stanford/diffusion_policy)
- [DINOv2 / DINOv3](https://github.com/facebookresearch/dinov3)
- [VC-1](https://github.com/facebookresearch/eai-vc)
- [R3M](https://github.com/facebookresearch/r3m)
- [RoboMimic](https://github.com/ARISE-Initiative/robomimic)
