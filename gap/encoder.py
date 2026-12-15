"""Build frozen-backbone + spatial-softmax encoder used for GAP pretraining."""

from __future__ import annotations

from dataclasses import dataclass

from gap._paths import ensure_maniskill_on_path


@dataclass
class EncoderConfig:
    vision_model: str = "dino_v2"
    num_cameras: int = 2
    num_keypoints: int = 16
    fusion_mode: str = "late"
    separate_camera_weights: bool = True
    spatial_softmax_strategy: str = "vanilla"
    temperature: float = 1.0
    out_dim_per_cam: int = 128
    target_map_size: int = 32
    freeze_backbone: bool = True
    vit_upsample_first: bool = True
    vit_input_size: int = 128
    post_adapter_layer_norm: bool = False


def build_gap_encoder(cfg: EncoderConfig):
    ensure_maniskill_on_path()
    from diffusion_policy.adapter import CameraPostAdapter
    from diffusion_policy.cnn import LeRobotResNetBackbone
    from diffusion_policy.dino import DinoBackbone
    from diffusion_policy.multiview_adapter import MultiViewWrapperAdvSplit
    from diffusion_policy.vc1 import VC1Backbone

    channels_per_cam = 3
    if cfg.fusion_mode == "late":
        backbone_in = channels_per_cam
        out_dim = cfg.out_dim_per_cam
    else:
        backbone_in = channels_per_cam * cfg.num_cameras
        out_dim = cfg.out_dim_per_cam * cfg.num_cameras

    if "lerobot" in cfg.vision_model:
        backbone = LeRobotResNetBackbone(
            in_channels=backbone_in,
            backbone=cfg.vision_model.replace("lerobot_", ""),
            pretrained=True,
            freeze_backbone=cfg.freeze_backbone,
        )
        feature_dim = backbone.feature_map_channels
    elif "dino" in cfg.vision_model:
        backbone = DinoBackbone(
            in_channels=backbone_in,
            model_version="v2" if "v2" in cfg.vision_model else "v3",
            size="small" if cfg.vision_model.endswith("_s") else "base",
            normalize_input=True,
            input_size=cfg.vit_input_size,
            upsample_first=cfg.vit_upsample_first,
            target_feature_map=cfg.target_map_size,
        )
        feature_dim = backbone.dino_dim
        if cfg.freeze_backbone:
            backbone.freeze_backbone_func()
    elif "vc1" in cfg.vision_model:
        backbone = VC1Backbone(
            in_channels=backbone_in,
            model_version="vc1_vitl" if "large" in cfg.vision_model else "vc1_vitb",
            normalize_input=True,
            input_size=cfg.vit_input_size,
            upsample_first=cfg.vit_upsample_first,
            target_feature_map=cfg.target_map_size,
        )
        feature_dim = backbone.vc1_dim
        if cfg.freeze_backbone:
            backbone.freeze_backbone_func()
    else:
        raise ValueError(f"Unsupported vision_model: {cfg.vision_model}")

    post_adapter = CameraPostAdapter(
        feature_dim=feature_dim,
        out_dim=out_dim,
        use_spatial_softmax=True,
        spatial_softmax_strategy=cfg.spatial_softmax_strategy,
        spatial_softmax_num_keypoints=cfg.num_keypoints,
        temperature=cfg.temperature,
        target_map_size=(cfg.target_map_size, cfg.target_map_size),
        use_transformer=False,
        use_layer_norm=cfg.post_adapter_layer_norm,
    )

    encoder = MultiViewWrapperAdvSplit(
        backbone=backbone,
        post_adapter=post_adapter,
        fusion_mode=cfg.fusion_mode,
        num_cameras=cfg.num_cameras,
        separate_weights=cfg.separate_camera_weights,
    )
    if cfg.freeze_backbone:
        encoder.freeze_backbone_func()
    return encoder
