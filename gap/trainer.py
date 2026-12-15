"""Minimal GAP pretraining loop shared by ManiSkill and RoboMimic."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from diffusers.optimization import get_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from gap.augment import AugmentConfig, augment
from gap.encoder import EncoderConfig, build_gap_encoder
from gap.loss import GAPLoss
from gap.viz import (
    render_keypoint_overlay,
    render_spatial_softmax_viz,
    split_keypoints_by_camera,
)


def _make_summary_writer(log_dir: str):
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(log_dir=log_dir), True
    except Exception as exc:
        print(f"TensorBoard disabled ({exc}). Training logs go to stdout only.")
        return None, False


class _NullWriter:
    def add_scalar(self, *args, **kwargs):
        pass

    def close(self):
        pass


def _init_wandb(cfg: "GAPPretrainConfig", out_dir: Path):
    try:
        import wandb
    except ImportError as exc:
        print(f"wandb unavailable ({exc}). Continuing without online logging.")
        return None

    run_name = cfg.exp_name or out_dir.name
    tags = list(cfg.wandb_tags) if cfg.wandb_tags else ["gap_pretrain"]
    init_kwargs = dict(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        name=run_name,
        config=cfg.__dict__,
        dir=str(out_dir),
        sync_tensorboard=True,
        tags=tags,
    )
    return wandb.init(**{k: v for k, v in init_kwargs.items() if v is not None})


@dataclass
class GAPPretrainConfig:
    # data
    obs_horizon: int = 2
    num_cameras: int = 2
    image_size: int = 84
    # objects / keypoints
    kp_object_ids: List[int] = field(default_factory=lambda: [71, 73, 76, 85])
    kp_per_object: List[int] = field(default_factory=lambda: [4, 4, 4, 4])
    # encoder
    vision_model: str = "vc1"
    num_keypoints: int = 16
    spatial_softmax_strategy: str = "vanilla"
    fusion_mode: str = "late"
    separate_camera_weights: bool = True
    temperature: float = 1.0
    vit_upsample_first: bool = True
    vit_input_size: int = 128
    post_adapter_layer_norm: bool = False
    # image augmentation (gap/augment.py); keys of AugmentConfig, empty = heavy defaults
    augmentation: Dict = field(default_factory=dict)
    # optimization
    total_iters: int = 10_000
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 1e-6
    mixed_precision: str = "bf16"  # encoder forward under bf16 autocast ("no" = fp32); loss stays fp32
    num_workers: int = 4
    seed: int = 42
    device: str = "cuda:0"
    # logging
    output_dir: str = "runs/gap_pretrain"
    exp_name: Optional[str] = None
    log_freq: int = 100
    save_freq: int = 5000
    additional_viz_freq: int = 5000
    track: bool = False
    wandb_project: str = "gap_pretrain"
    wandb_entity: Optional[str] = None
    wandb_tags: List[str] = field(default_factory=list)
    # loss (paper defaults: lambda_c=0.3, lambda_s=0.5, lambda_d=2.0, delta_min=0.15)
    use_center_loss: bool = True
    use_spread_loss: bool = True
    use_diversity_loss: bool = True
    use_rigid_loss: bool = False
    center_weight: float = 0.3
    spread_weight: float = 0.5
    diversity_weight: float = 2.0
    rigid_weight: float = 2.0
    diversity_margin: float = 0.15
    spread_scale: float = 0.8


LOSS_KEYS = (
    "use_center_loss",
    "use_spread_loss",
    "use_diversity_loss",
    "use_rigid_loss",
    "center_weight",
    "spread_weight",
    "diversity_weight",
    "rigid_weight",
    "diversity_margin",
    "spread_scale",
)


def apply_loss_overrides(cfg: "GAPPretrainConfig", yaml_cfg: dict) -> "GAPPretrainConfig":
    """Copy GAP loss settings present in a (merged) yaml config onto cfg."""
    for key in LOSS_KEYS:
        if key in yaml_cfg:
            setattr(cfg, key, yaml_cfg[key])
    return cfg


def build_id_to_kp_group(kp_object_ids: List[int], kp_per_object: List[int]) -> Dict[int, List[int]]:
    mapping: Dict[int, List[int]] = {}
    idx = 0
    for oid, count in zip(kp_object_ids, kp_per_object):
        mapping[oid] = list(range(idx, idx + count))
        idx += count
    return mapping


def normalize_rgb(rgb: torch.Tensor) -> torch.Tensor:
    """Convert uint8/float RGB in [0,255] or [0,1] to float [0, 1].

    Resizing to the ViT input size and ImageNet normalization happen inside the backbone,
    exactly as in downstream policy training.
    """
    if rgb.dtype == torch.uint8 or rgb.max() > 1.5:
        return rgb.float() / 255.0
    return rgb.float()


class GAPPretrainer:
    def __init__(self, cfg: GAPPretrainConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            # TF32 tensor cores for fp32 matmuls/convs (Ampere+); torch leaves matmul TF32 off by default.
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if cfg.mixed_precision not in ("bf16", "no"):
            raise ValueError(f"mixed_precision must be 'bf16' or 'no', got {cfg.mixed_precision!r}")
        self.use_bf16 = (
            cfg.mixed_precision == "bf16"
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        enc_cfg = EncoderConfig(
            vision_model=cfg.vision_model,
            num_cameras=cfg.num_cameras,
            num_keypoints=cfg.num_keypoints,
            fusion_mode=cfg.fusion_mode,
            separate_camera_weights=cfg.separate_camera_weights,
            spatial_softmax_strategy=cfg.spatial_softmax_strategy,
            temperature=cfg.temperature,
            vit_upsample_first=cfg.vit_upsample_first,
            vit_input_size=cfg.vit_input_size,
            post_adapter_layer_norm=cfg.post_adapter_layer_norm,
        )
        self.encoder = build_gap_encoder(enc_cfg).to(self.device)
        self.id_to_kp_group = build_id_to_kp_group(cfg.kp_object_ids, cfg.kp_per_object)
        self.augment_cfg = AugmentConfig.from_dict(cfg.augmentation)
        self.loss_fn = GAPLoss(
            num_cameras=cfg.num_cameras,
            horizon=cfg.obs_horizon,
            use_center_loss=cfg.use_center_loss,
            use_spread_loss=cfg.use_spread_loss,
            use_diversity_loss=cfg.use_diversity_loss,
            use_rigid_loss=cfg.use_rigid_loss,
            center_weight=cfg.center_weight,
            spread_weight=cfg.spread_weight,
            diversity_weight=cfg.diversity_weight,
            rigid_weight=cfg.rigid_weight,
            diversity_margin=cfg.diversity_margin,
            spread_scale=cfg.spread_scale,
        )
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.encoder.parameters()),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

    def _prepare_batch(
        self, rgb: torch.Tensor, seg: torch.Tensor, augment_images: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        rgb: (B, T, N, 3, H, W)
        seg: (B, T, N, H, W)
        Returns stacked rgb (B*T, N*3, H, W), flat seg (B*T, N, H, W), flat keypoint tensor placeholder dims.
        """
        b, t, n, c, h, w = rgb.shape
        rgb = normalize_rgb(rgb)
        if augment_images:
            flat_rgb, flat_seg = augment(rgb.reshape(-1, c, h, w), seg.reshape(-1, h, w), self.augment_cfg)
            rgb, seg = flat_rgb.view(b, t, n, c, h, w), flat_seg.view(b, t, n, h, w)
        rgb = rgb.view(b * t, n, c, h, w)
        rgb_stacked = rgb.flatten(1, 2)  # (B*T, N*3, H, W)
        seg_flat = seg.view(b * t, n, h, w).float()
        return rgb_stacked, seg_flat, torch.tensor(b * t, device=rgb.device)

    def _extract_keypoints(
        self, rgb_stacked: torch.Tensor, eval_mode: bool = False
    ) -> torch.Tensor:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            ret = self.encoder(
                rgb_stacked, return_heatmaps=True, eval_mode=eval_mode
            )
        if not isinstance(ret, tuple):
            raise RuntimeError("Encoder must return keypoints when return_heatmaps=True")
        return ret[1].float()

    def compute_loss(self, rgb: torch.Tensor, seg: torch.Tensor, augment_images: bool = False):
        rgb_stacked, seg_flat, _ = self._prepare_batch(rgb, seg, augment_images)
        keypoints = self._extract_keypoints(rgb_stacked)
        total, center, spread, diversity, rigid = self.loss_fn(
            keypoints, seg_flat, self.id_to_kp_group
        )
        parts = {
            "loss": total,
            "center": center,
            "spread": spread,
            "diversity": diversity,
            "rigid": rigid,
        }
        return parts

    @torch.no_grad()
    def visualize_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, "np.ndarray"]:
        import numpy as np

        self.encoder.eval()
        rgb = batch["rgb"][:1].to(self.device)
        seg = batch["seg"][:1].to(self.device)
        rgb_stacked, _, _ = self._prepare_batch(rgb, seg)

        keypoints = self._extract_keypoints(rgb_stacked, eval_mode=True)
        time_idx = self.cfg.obs_horizon - 1
        kps = keypoints[time_idx]
        kps_cams = split_keypoints_by_camera(kps, self.cfg.num_cameras, self.cfg.num_keypoints)

        rgb_np = rgb[0, time_idx].detach().cpu().numpy()  # (N, 3, H, W)
        viz: Dict[str, np.ndarray] = {}
        viz["keypoints"] = render_keypoint_overlay(rgb_np, kps_cams)

        if self.cfg.spatial_softmax_strategy == "vanilla":
            ss_viz = render_spatial_softmax_viz(
                rgb_np,
                self.encoder,
                self.cfg.num_cameras,
                time_idx,
                self.cfg.separate_camera_weights,
            )
            if ss_viz is not None:
                viz["spatial_softmax_viz"] = ss_viz

        self.encoder.train()
        return viz

    def save_checkpoint(self, path: Path, tag: str = "pretrain"):
        """Save the trainable adapter weights. The frozen backbone (e.g. VC-1, CC BY-NC) is not
        stored: downstream training builds it from its own pretrained weights, so the checkpoint
        stays small and redistributable."""
        path.parent.mkdir(parents=True, exist_ok=True)
        trainable = {n for n, p in self.encoder.named_parameters() if p.requires_grad}
        state = {
            k: v for k, v in self.encoder.state_dict().items()
            if "backbone" not in k or k in trainable
        }
        payload = {
            "tag": tag,
            "cfg": self.cfg.__dict__,
            "visual_encoder": state,
            "adapter_only": len(state) < len(self.encoder.state_dict()),
        }
        torch.save(payload, path)
        print(f"Saved checkpoint to {path}")

    def _log_scalars(
        self,
        step: int,
        parts: Dict[str, torch.Tensor],
        writer,
        wandb_run,
        lr: float,
        prefix: str = "pretrain",
    ):
        for k, v in parts.items():
            writer.add_scalar(f"{prefix}/{k}", v.item(), step)
        writer.add_scalar("charts/learning_rate", lr, step)

        if wandb_run is not None:
            import wandb

            scalars = {f"{prefix}/{k}": v.item() for k, v in parts.items()}
            scalars["charts/learning_rate"] = lr
            wandb.log(scalars, step=step)

    def _log_visualizations(
        self,
        step: int,
        batch: Dict[str, torch.Tensor],
        out_dir: Path,
        wandb_run,
    ):
        viz = self.visualize_batch(batch)
        if not viz:
            return

        viz_dir = out_dir / "vis_keypoints"
        viz_dir.mkdir(parents=True, exist_ok=True)

        wandb_images = {}
        for name, img in viz.items():
            out_path = viz_dir / f"{name}_step_{step}.png"
            try:
                import cv2

                cv2.imwrite(str(out_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            except ImportError:
                import matplotlib.pyplot as plt

                plt.imsave(str(out_path), img)

            if wandb_run is not None:
                import wandb

                wandb_images[name] = wandb.Image(img, caption=f"{name} @ step {step}")

        if wandb_run is not None and wandb_images:
            import wandb

            wandb.log(wandb_images, step=step)

    def train(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None):
        cfg = self.cfg
        out_dir = Path(cfg.output_dir)
        ckpt_dir = out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        writer, _ = _make_summary_writer(str(out_dir / "tb"))
        if writer is None:
            writer = _NullWriter()

        wandb_run = _init_wandb(cfg, out_dir) if cfg.track else None
        if wandb_run is not None:
            import wandb

            enc_params = sum(p.numel() for p in self.encoder.parameters())
            enc_trainable = sum(
                p.numel() for p in self.encoder.parameters() if p.requires_grad
            )
            wandb.log(
                {
                    "model/visual_encoder_params": enc_params,
                    "model/visual_encoder_trainable_params": enc_trainable,
                },
                step=0,
            )

        scheduler = get_scheduler(
            name="cosine",
            optimizer=self.optimizer,
            num_warmup_steps=min(500, cfg.total_iters // 10),
            num_training_steps=cfg.total_iters,
        )

        best_val = float("inf")
        step = 0
        pbar = tqdm(total=cfg.total_iters, desc="GAP pretrain")
        self.encoder.train()
        viz_batch = None

        while step < cfg.total_iters:
            for batch in train_loader:
                rgb = batch["rgb"].to(self.device, non_blocking=True)
                seg = batch["seg"].to(self.device, non_blocking=True)
                viz_batch = batch

                parts = self.compute_loss(rgb, seg, augment_images=True)
                loss = parts["loss"]

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                scheduler.step()

                lr = scheduler.get_last_lr()[0]

                if step % cfg.log_freq == 0:
                    self._log_scalars(step, parts, writer, wandb_run, lr, prefix="pretrain")
                    pbar.set_postfix(loss=f"{loss.item():.4f}")

                if (
                    cfg.additional_viz_freq > 0
                    and step > 0
                    and step % cfg.additional_viz_freq == 0
                    and viz_batch is not None
                ):
                    self._log_visualizations(step, viz_batch, out_dir, wandb_run)

                if val_loader is not None and step > 0 and step % cfg.save_freq == 0:
                    val_loss = self.validate(val_loader)
                    writer.add_scalar("val/loss", val_loss, step)
                    if wandb_run is not None:
                        import wandb

                        wandb.log({"val/loss": val_loss}, step=step)
                    if val_loss < best_val:
                        best_val = val_loss
                        self.save_checkpoint(ckpt_dir / "best.pt")

                if step > 0 and step % cfg.save_freq == 0:
                    self.save_checkpoint(ckpt_dir / f"step_{step}.pt")

                step += 1
                pbar.update(1)
                if step >= cfg.total_iters:
                    break

        pbar.close()
        if viz_batch is not None:
            self._log_visualizations(step, viz_batch, out_dir, wandb_run)

        self.save_checkpoint(ckpt_dir / "pretrain_final.pt")
        with open(out_dir / "config.json", "w") as f:
            json.dump(cfg.__dict__, f, indent=2)
        writer.close()
        if wandb_run is not None:
            wandb_run.finish()

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> float:
        self.encoder.eval()
        losses = []
        for batch in val_loader:
            rgb = batch["rgb"].to(self.device, non_blocking=True)
            seg = batch["seg"].to(self.device, non_blocking=True)
            parts = self.compute_loss(rgb, seg)
            losses.append(parts["loss"].item())
        self.encoder.train()
        return float(sum(losses) / max(len(losses), 1))
