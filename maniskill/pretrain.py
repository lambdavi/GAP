#!/usr/bin/env python3
"""GAP pretraining for ManiSkill (no diffusion policy training)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import tyro
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from gap.config_loader import load_merged_config
from gap.datasets.maniskill import ManiSkillPretrainDataset
from gap.trainer import GAPPretrainConfig, GAPPretrainer, apply_loss_overrides


@dataclass
class PretrainArgs:
    config: str = "configs/conf_pretrain.yaml"
    demo_path: Optional[str] = None
    output_dir: Optional[str] = None
    vision_model: Optional[str] = None
    vit_input_size: Optional[int] = None
    env_id: Optional[str] = None
    batch_size: Optional[int] = None
    total_iters: Optional[int] = None
    num_demos: Optional[int] = None
    device: str = "cuda:0"
    track: bool = False


def load_yaml_config(path: Path) -> dict:
    return load_merged_config(path)


def _build_cfg_from_yaml(yaml_cfg: dict, args) -> GAPPretrainConfig:
    cfg = GAPPretrainConfig(
        obs_horizon=yaml_cfg.get("obs_horizon", 2),
        num_cameras=yaml_cfg.get("num_cameras", 2),
        kp_object_ids=yaml_cfg.get("kp_object_ids", [10, 12, 13, 18, 19, 20]),
        kp_per_object=yaml_cfg.get("kp_per_object", [3, 2, 2, 3, 3, 3]),
        vision_model=yaml_cfg.get("vision_model", "vc1"),
        num_keypoints=yaml_cfg.get("num_keypoints", 16),
        spatial_softmax_strategy=yaml_cfg.get("spatial_softmax_strategy", "vanilla"),
        total_iters=yaml_cfg.get("total_iters", 10000),
        batch_size=yaml_cfg.get("batch_size", 128),
        lr=yaml_cfg.get("lr", 1e-4),
        output_dir=yaml_cfg.get("output_dir", "runs/maniskill_pretrain"),
        exp_name=yaml_cfg.get("exp_name"),
        log_freq=yaml_cfg.get("log_freq", 100),
        save_freq=yaml_cfg.get("save_freq", 10000),
        additional_viz_freq=yaml_cfg.get("additional_viz_freq", 5000),
        track=yaml_cfg.get("track", False),
        wandb_project=yaml_cfg.get(
            "wandb_project_name", yaml_cfg.get("wandb_project", "gap_pretrain")
        ),
        wandb_entity=yaml_cfg.get("wandb_entity"),
        wandb_tags=yaml_cfg.get("wandb_tags", []),
        seed=yaml_cfg.get("seed", 1),
        vit_upsample_first=yaml_cfg.get("vit_upsample_first", True),
        vit_input_size=args.vit_input_size or yaml_cfg.get("vit_input_size", 128),
        post_adapter_layer_norm=yaml_cfg.get("post_adapter_layer_norm", False),
        augmentation=yaml_cfg.get("augmentation") or {},
        mixed_precision=yaml_cfg.get("mixed_precision", "bf16"),
        separate_camera_weights=yaml_cfg.get("separate_camera_weights", True),
        fusion_mode=yaml_cfg.get("fusion_mode", "late"),
        temperature=yaml_cfg.get("temperature", 1.0),
    )
    apply_loss_overrides(cfg, yaml_cfg)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.vision_model is not None:
        cfg.vision_model = args.vision_model
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.total_iters is not None:
        cfg.total_iters = args.total_iters
    cfg.device = args.device
    if args.track:
        cfg.track = True
    return cfg


def main():
    args = tyro.cli(PretrainArgs)
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = Path(__file__).parent / cfg_path
    yaml_cfg = load_yaml_config(cfg_path)

    cfg = _build_cfg_from_yaml(yaml_cfg, args)

    demo_path = args.demo_path or yaml_cfg["demo_path"]

    num_demos = args.num_demos if args.num_demos is not None else yaml_cfg.get("num_demos")

    train_ds = ManiSkillPretrainDataset(
        demo_path=demo_path,
        horizon=cfg.obs_horizon,
        num_demos=num_demos,
        seed=cfg.seed,
        train=True,
        val_ratio=yaml_cfg.get("val_ratio", 0.0),
        num_cameras=cfg.num_cameras,
    )
    val_ds = ManiSkillPretrainDataset(
        demo_path=demo_path,
        horizon=cfg.obs_horizon,
        num_demos=num_demos,
        seed=cfg.seed,
        train=False,
        val_ratio=yaml_cfg.get("val_ratio", 0.0),
        num_cameras=cfg.num_cameras,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    env_tag = args.env_id or yaml_cfg.get("env_id", "maniskill")
    print(f"GAP ManiSkill pretrain | env={env_tag} demo={demo_path}")
    print(f"  vision={cfg.vision_model} keypoints={cfg.num_keypoints} iters={cfg.total_iters}")
    trainer = GAPPretrainer(cfg)
    trainer.train(train_loader, val_loader if len(val_ds) > 0 else None)


if __name__ == "__main__":
    main()
