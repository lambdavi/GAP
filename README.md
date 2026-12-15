<div align="center">

<h1>GAP: Geometric Anchor Pre-training<br>for Data-Efficient Visuomotor Learning of Manipulation Tasks</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2605.15836"><img src="https://img.shields.io/badge/arXiv-2605.15836-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://doi.org/10.1109/IROS61738.2026.11776654"><img src="https://img.shields.io/badge/IEEE-IROS%202026-00629B?style=for-the-badge&logo=ieee&logoColor=white" alt="IEEE IROS 2026"></a>
  <a href="https://lambdavi.github.io/gap"><img src="https://img.shields.io/badge/Project-Page-2EA44F?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://huggingface.co/lambdavi/gap-adapter-vc1"><img src="https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-555555?style=for-the-badge" alt="MIT license"></a>
</p>

**[Davide Buoso](https://lambdavi.github.io)**, Andrea Protopapa, Stefano Di Carlo, Francesca Pistilli, Giuseppe Averta

VANDAL Lab, Politecnico di Torino

🏆 **Accepted at [IROS 2026](https://doi.org/10.1109/IROS61738.2026.11776654), Pittsburgh**<br>
✨ **Spotlight at the ICRA 2026 Workshop on Open Challenges in Rigorous Robot Perception**

</div>

GAP improves data-efficient visuomotor policy learning in robotic manipulation by pre-training a lightweight spatial adapter on a simulated proxy task — without any action labels.

🎯 **Object-centric geometry:** regularizes spatial keypoints to track objects using free segmentation masks from simulation  
🔒 **Frozen VFMs:** keeps Vision Foundation Model weights fixed and shifts adaptation to a small spatial pooling module  
📉 **Beats bottleneck collapse:** prevents the adapter from overfitting to task-irrelevant visual shortcuts in low-data regimes  
🚀 **Strong few-shot transfer:** with only 15–50 demonstrations, GAP-regularized adapters consistently outperform end-to-end fine-tuning and high-capacity attention poolers (e.g., AFA) on RoboMimic and ManiSkill benchmarks when paired with a Diffusion Policy  

<p align="center">
  <img src="media/gap_keypoints.gif" width="720" alt="GAP keypoints on Lift, Can, Square and StackCube-e">
</p>
<p align="center"><em>Keypoints of a single GAP checkpoint, pre-trained on RoboMimic Lift only, on demonstrations of the pre-training task and three unseen tasks (agent-view and wrist camera). Colours mark the four keypoint groups. No segmentation is used on the transfer tasks.</em></p>

## 🔥 News

- **[2026/12/15]** First public code release: GAP pre-training, losses, and diffusion-policy training/evaluation for RoboMimic (Can, Square, Tool Hang) and ManiSkill (StackCube-e), plus the pre-trained GAP adapter on [Hugging Face](https://huggingface.co/lambdavi/gap-adapter-vc1).
- **[2026/05/15]** Paper released on [arXiv](https://arxiv.org/abs/2605.15836). See the [project page](https://lambdavi.github.io/gap) for results and videos.

### ⏳ Coming soon

- Scripts that reproduce every table and ablation of the paper end-to-end (all demo budgets, seeds, and baselines: E-E fine-tuning, frozen VFM + SS, AFA).
- Trained policies on the Hugging Face Hub.

## 💡 Why GAP Works

In low-data regimes, utilizing frozen Vision Foundation Models (VFMs) shifts the adaptation burden onto a small spatial pooling module. With limited demonstrations, this adapter often suffers from **bottleneck collapse** — it overfits to task-irrelevant visual shortcuts (such as background textures) rather than learning robust, object-centric geometry.

GAP adds a lightweight, **action-free pre-training stage** for the spatial adapter using a simulated proxy task. By leveraging free object segmentation masks, GAP regularizes the adapter to produce spatial keypoints that:

1. **Accurately track objects** across views and timesteps
2. **Spread across object surfaces** rather than collapsing onto spurious features
3. **Remain stable** without requiring any expert action labels

When transferred to downstream manipulation tasks, the GAP-regularized adapter serves as a highly reliable coordinate interface for a Diffusion Policy.

## 📌 Takeaways

- **Regularize the pooling, not just the features.** GAP pre-trains the spatial softmax together with the convolutional layers of the adapter that extract its features, so the keypoints already sit on objects when policy training starts. In our experiments this makes the downstream policy converge faster than training the same adapter from scratch.
- **In-domain masks work too.** If the target simulator provides segmentation, pre-training GAP on the target task itself (e.g. the ManiSkill-only pre-training in `maniskill/configs/conf_pretrain.yaml`) is the way to get the best results. The paper focuses on *transferable* pre-training instead: a single checkpoint, pre-trained once on RoboMimic Lift, initializes the encoder for every downstream task and benchmark.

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
bash scripts/prepare_data.sh                                        # Lift (pre-training) + Can + Square
bash scripts/prepare_data.sh data/robomimic/datasets lift           # Lift only (enough for ManiSkill)
bash scripts/prepare_data.sh data/robomimic/datasets can square tool_hang   # adds Tool Hang (66.5 GB)
# -> data/robomimic/datasets/lift/ph/image_seg.hdf5, data/robomimic/datasets/<task>/ph/image.hdf5
```

The Lift proxy data is always built: the script downloads the official v1.5 Lift demos and renders RGB + per-element segmentation for the first 100 of them (`lift/ph/image_seg.hdf5`, used only for GAP pre-training). For the downstream tasks it downloads the [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) image datasets used in the paper, unchanged: Can (2.0 GB) and Square (2.6 GB) by default, Tool Hang (66.5 GB) only when requested. Only these files are fetched from the 85 GB release archive (`scripts/download_dp_datasets.py`); files already present are skipped.

**ManiSkill** (StackCube-e):

```bash
cd maniskill
bash scripts/prepare_data.sh      # -> data/maniskill/demos/StackCube-e/motionplanning/trajectory.rgb.pd_ee_delta_pos.physx_cpu.h5
```

This generates ~1000 StackCube-e demonstrations with ManiSkill's motion-planning solver (a few minutes on CPU) and replays them with RGB observations and the `pd_ee_delta_pos` controller (~3 GB). Do not use the official StackCube-v1 demos: their cubes have random yaw, which does not match the StackCube-e evaluation distribution.

Downstream policies see RGB only, and GAP is pre-trained on RoboMimic Lift, so ManiSkill needs no segmentation or depth. ManiSkill-only users still need the Lift proxy data: `cd robomimic && bash scripts/prepare_data.sh data/robomimic/datasets lift` (no downstream downloads). Only the optional ManiSkill-only pre-training (paper ablation) needs segmentation: `bash scripts/prepare_data.sh data/maniskill/demos 1000 16 rgb+segmentation`.

## 🧭 Usage

All settings that define the method live in `gap/configs/shared_architecture.yaml` (encoder + GAP loss) and are merged into every benchmark config.

Approximate cost of each step on one NVIDIA A100 (64 GB), measured with this code:

| Step | Time | Disk / GPU memory |
|---|---|---|
| GAP pre-training (Lift, 10k steps, bf16) | ~18 min | adapter checkpoint ~14 MB |
| RoboMimic Square, 1000 epochs (incl. validation and rollouts) | ~11 h | ~27 GB GPU; ~5 GB per checkpoint (`latest.ckpt` + top-k by score) |
| ManiSkill StackCube-e, 50k iterations | ~3.5 h | RGB demos ~3 GB |

Training resumes from `latest.ckpt` when re-run with the same `hydra.run.dir` (RoboMimic), so it can be split across shorter cluster jobs.

### 🤗 Pre-trained GAP adapter

The Lift-pretrained adapter used for all downstream tasks is on the Hugging Face Hub: [lambdavi/gap-adapter-vc1](https://huggingface.co/lambdavi/gap-adapter-vc1) (14 MB). It contains only the adapter weights; the frozen VC-1 backbone is not redistributed and comes from eai-vc as usual. Use it instead of running step 1 by passing the Hub path wherever a GAP checkpoint is expected:

```bash
cd robomimic
GAP_CKPT=hf://lambdavi/gap-adapter-vc1/gap_adapter_vc1_lift_128.pt bash scripts/train.sh square 50 0

cd maniskill
bash scripts/train.sh --num_demos 50 --pretrained_vision_encoder_path hf://lambdavi/gap-adapter-vc1/gap_adapter_vc1_lift_128.pt
```

The file is downloaded once and cached by `huggingface_hub`.

### 1. GAP pre-training (Lift proxy task, action-free)

```bash
cd robomimic
bash scripts/pretrain.sh          # add --track to log to Weights & Biases
```

Trains only the spatial adapter (frozen VC-1) for 10k steps on 100 Lift trajectories using the simulator segmentation masks. Output: `robomimic/runs/robomimic_lift_pretrain/checkpoints/pretrain_final.pt` (adapter weights only; the frozen backbone is rebuilt from its own pretrained weights). This single checkpoint initializes the encoder for **all** downstream tasks. Keypoint overlays are written to `runs/.../vis_keypoints/`.

### 2. Downstream: RoboMimic (Can, Square, Tool Hang)

```bash
cd robomimic
bash scripts/train.sh square 50 0          # <task: can|square|tool_hang> <num_demos> <seed> [hydra overrides]
GAP_CKPT=none bash scripts/train.sh square 50 0   # baseline: same frozen VC-1, adapters not GAP-initialized
```

Config: `robomimic/diffusion_policy/config/train_diffusion_unet_image_vc1_gap.yaml` (Diffusion Policy U-Net, 1000 epochs, batch 512, lr 1e-4). The metric is `test/mean_score` (success rate over 100 rollouts, evaluated every 200 epochs). W&B logs are written offline by default (`wandb sync` uploads them later); add `logging.mode=online` to log live. A trained checkpoint can be re-evaluated with:

```bash
python eval.py -c <run_dir>/checkpoints/latest.ckpt -o <out_dir>
```

### 3. Downstream: ManiSkill (StackCube-e)

```bash
cd maniskill
bash scripts/train.sh --num_demos 50 --seed 7
```

Config: `maniskill/configs/conf_train.yaml` (50k iterations, batch 256, lr 1e-3, U-Net dims [64, 128, 256]). By default it loads the RoboMimic Lift GAP checkpoint from step 1. The reported metric is `eval/success_once` over 100 evaluation episodes (logged to TensorBoard; add `--track` to log to W&B).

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
│   ├── hub.py                       # hf:// checkpoint paths (Hugging Face Hub)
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
@INPROCEEDINGS{buoso2026gap,
  author={Buoso, Davide and Protopapa, Andrea and Di Carlo, Stefano and Pistilli, Francesca and Averta, Giuseppe},
  booktitle={2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)}, 
  title={GAP: Geometric Anchor Pre-training for Data-Efficient Visuomotor Learning of Manipulation Tasks}, 
  year={2026},
  volume={},
  number={},
  pages={4117-4124},
  doi={10.1109/IROS61738.2026.11776654}}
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
