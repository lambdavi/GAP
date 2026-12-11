import torch
import torchvision


def get_resnet(name, weights=None, **kwargs):
    """
    name: resnet18, resnet34, resnet50
    weights: "IMAGENET1K_V1", "r3m"
    """
    if (weights == "r3m") or (weights == "R3M"):
        return get_r3m(name=name, **kwargs)

    func = getattr(torchvision.models, name)
    resnet = func(weights=weights, **kwargs)
    resnet.fc = torch.nn.Identity()
    return resnet


def get_r3m(name, **kwargs):
    """
    name: resnet18, resnet34, resnet50
    """
    import r3m
    r3m.device = 'cpu'
    model = r3m.load_r3m(name)
    r3m_model = model.module
    resnet_model = r3m_model.convnet
    resnet_model = resnet_model.to('cpu')
    return resnet_model


def get_medium_resnet(name, **kwargs):
    """
    ResNet backbones for original GAP pretraining (LeRobot / medium ResNet variants).

    name examples:
      - lerobot_resnet18
      - medium_resnet18
      - medium_a_resnet18
    """
    from diffusion_policy.model.vision.backbones.lerobot_cnn import LeRobotResNet
    from diffusion_policy.model.vision.backbones.optimized_resnets import (
        MediumFastResNet,
        MediumFastResNetAdv,
    )

    in_channels = kwargs.pop("input_channels", 3)
    out_dim = kwargs.pop("output_dim", 256)

    if name.startswith("lerobot_resnet"):
        backbone_name = name.replace("lerobot_", "")
        return LeRobotResNet(
            in_channels=in_channels,
            out_dim=out_dim,
            backbone=backbone_name,
            **kwargs,
        )

    if name.startswith("medium_resnet"):
        backbone_name = name.replace("medium_", "")
        return MediumFastResNet(
            in_channels=in_channels,
            out_dim=out_dim,
            backbone_name=backbone_name,
            **kwargs,
        )
    if name.startswith("medium_a_resnet"):
        backbone_name = name.replace("medium_a_", "")
        return MediumFastResNetAdv(
            in_channels=in_channels,
            out_dim=out_dim,
            backbone_name=backbone_name,
            **kwargs,
        )

    raise ValueError(f"Unknown custom resnet: {name}")


def get_dino_policy(name, **kwargs):
    """
    DINO backbone + spatial softmax for original GAP pretraining.

    name examples:
      - dino_v2
      - dino_v3
    """
    from diffusion_policy.model.vision.backbones.dino_policy import DinoPolicyNetv3

    in_channels = kwargs.pop("input_channels", 3)
    out_dim = kwargs.pop("output_dim", 256)

    if "model_version" not in kwargs:
        kwargs["model_version"] = "v3" if "v3" in name else "v2"

    kwargs.pop("pretrain_model", None)
    kwargs.pop("pretrained", None)

    return DinoPolicyNetv3(
        in_channels=in_channels,
        out_dim=out_dim,
        **kwargs,
    )


def get_dino_branch_model(name, **kwargs):
    """
    Shared DINO backbone + per-camera post adapters for multi-camera fusion.

    name examples:
      - dino_branch_v3
      - dino_branch_v2
      - dino_branch_v2s
    """
    from diffusion_policy.model.vision.adapter import CameraPostAdapter
    from diffusion_policy.model.vision.dino import DinoBackbone
    from diffusion_policy.model.vision.multiview_adapter import MultiViewWrapperAdvSplit

    in_channels = kwargs.pop("input_channels", 3)
    out_dim = kwargs.pop("output_dim", 256)
    num_cameras = kwargs.pop("num_cameras", 2)
    fusion_mode = kwargs.pop("fusion_mode", "late")
    separate_weights = kwargs.pop("separate_weights", True)
    fuse_cameras_strategy = kwargs.pop("fuse_cameras_strategy", "cat")
    use_spatial_softmax = kwargs.pop("use_spatial_softmax", True)
    spatial_softmax_strategy = kwargs.pop("spatial_softmax_strategy", "vanilla")
    spatial_softmax_num_keypoints = kwargs.pop("spatial_softmax_num_keypoints", 32)
    temperature = kwargs.pop("temperature", 1.0)
    afa_num_heads = kwargs.pop("afa_num_heads", 12)
    vit_upsample_first = kwargs.pop("vit_upsample_first", True)
    target_map_size = kwargs.pop("target_map_size", (32, 32))
    last_act = kwargs.pop("last_act", False)
    use_layer_norm = kwargs.pop("use_layer_norm", False)
    freeze_backbone = kwargs.pop("freeze_backbone", True)
    upsample_image_to_ideal_resolution = kwargs.pop("upsample_image_to_ideal_resolution", False)
    use_intermediate_layer = kwargs.pop("use_intermediate_layer", False)
    # Preprocessing shared with GAP pre-training (gap/encoder.py): [-1, 1] -> [0, 1] -> vit_input_size (128) -> ImageNet.
    normalize_input = kwargs.pop("normalize_input", True)
    vit_input_size = kwargs.pop("vit_input_size", 128)
    input_range = kwargs.pop("input_range", "symmetric")
    kwargs.pop("top_k_ratio", None)
    kwargs.pop("use_2d_positional_priors", None)
    kwargs.pop("use_transformer", None)
    kwargs.pop("transformer_num_heads", None)
    kwargs.pop("transformer_hidden_dim", None)
    kwargs.pop("transformer_num_layers", None)

    if "v2" in name:
        model_version = "v2"
        size = "small" if ("s" in name or "small" in name) else "base"
    else:
        model_version = "v3"
        size = "base"

    kwargs.pop("pretrain_model", None)
    kwargs.pop("pretrained", None)
    kwargs.pop("spatial_softmax_version", None)
    kwargs.pop("vc1_interpolation", None)

    backbone = DinoBackbone(
        in_channels=in_channels,
        model_version=model_version,
        size=size,
        upsample_first=vit_upsample_first,
        target_feature_map=target_map_size[0],
        normalize_input=normalize_input,
        upsample_image_to_ideal_resolution=upsample_image_to_ideal_resolution,
        use_intermediate_layer=use_intermediate_layer,
        input_size=vit_input_size,
        input_range=input_range,
    )

    if freeze_backbone:
        backbone.freeze_backbone_func()

    post_adapter = CameraPostAdapter(
        feature_dim=backbone.dino_dim,
        out_dim=out_dim,
        use_spatial_softmax=use_spatial_softmax,
        spatial_softmax_strategy=spatial_softmax_strategy,
        spatial_softmax_num_keypoints=spatial_softmax_num_keypoints,
        temperature=temperature,
        afa_num_heads=afa_num_heads,
        target_map_size=target_map_size,
        last_act=last_act,
        use_layer_norm=use_layer_norm,
    )

    model = MultiViewWrapperAdvSplit(
        backbone=backbone,
        post_adapter=post_adapter,
        fusion_mode=fusion_mode,
        num_cameras=num_cameras,
        separate_weights=separate_weights,
        fuse_cameras_strategy=fuse_cameras_strategy,
    )
    return model


def get_vc1_branch_model(name, **kwargs):
    """
    VC-1 backbone + shared CameraPostAdapter / MultiViewWrapperAdvSplit stack.

    name examples:
      - vc1_branch
      - vc1_branch_vitb
      - vc1_branch_vitl
    """
    from diffusion_policy.model.vision.adapter import CameraPostAdapter
    from diffusion_policy.model.vision.multiview_adapter import MultiViewWrapperAdvSplit
    from diffusion_policy.model.vision.vc1 import VC1Backbone

    in_channels = kwargs.pop("input_channels", 3)
    out_dim = kwargs.pop("output_dim", 256)
    num_cameras = kwargs.pop("num_cameras", 2)
    fusion_mode = kwargs.pop("fusion_mode", "late")
    separate_weights = kwargs.pop("separate_weights", True)
    fuse_cameras_strategy = kwargs.pop("fuse_cameras_strategy", "cat")
    use_spatial_softmax = kwargs.pop("use_spatial_softmax", True)
    spatial_softmax_strategy = kwargs.pop("spatial_softmax_strategy", "vanilla")
    spatial_softmax_num_keypoints = kwargs.pop("spatial_softmax_num_keypoints", 32)
    temperature = kwargs.pop("temperature", 1.0)
    afa_num_heads = kwargs.pop("afa_num_heads", 12)
    vit_upsample_first = kwargs.pop("vit_upsample_first", True)
    target_map_size = kwargs.pop("target_map_size", (32, 32))
    last_act = kwargs.pop("last_act", False)
    use_layer_norm = kwargs.pop("use_layer_norm", False)
    freeze_backbone = kwargs.pop("freeze_backbone", True)
    # Preprocessing shared with GAP pre-training (gap/encoder.py): [-1, 1] -> [0, 1] -> vit_input_size (128) -> ImageNet.
    normalize_input = kwargs.pop("normalize_input", True)
    vit_input_size = kwargs.pop("vit_input_size", 128)
    input_range = kwargs.pop("input_range", "symmetric")
    kwargs.pop("top_k_ratio", None)
    kwargs.pop("use_2d_positional_priors", None)
    kwargs.pop("use_transformer", None)
    kwargs.pop("transformer_num_heads", None)
    kwargs.pop("transformer_hidden_dim", None)
    kwargs.pop("transformer_num_layers", None)
    patch_size = kwargs.pop("patch_size", 16)
    upsample_image_to_ideal_resolution = kwargs.pop("upsample_image_to_ideal_resolution", False)
    use_intermediate_layer = kwargs.pop("use_intermediate_layer", False)
    intermediate_layer_index = kwargs.pop("intermediate_layer_index", 6)

    if "model_version" in kwargs:
        model_version = kwargs.pop("model_version")
    elif "vitl" in name.lower() or "large" in name.lower():
        model_version = "vc1_vitl"
    else:
        model_version = "vc1_vitb"

    kwargs.pop("pretrain_model", None)
    kwargs.pop("pretrained", None)
    kwargs.pop("spatial_softmax_version", None)
    kwargs.pop("vc1_interpolation", None)

    try:
        target_feature_map = int(target_map_size[0])
    except (TypeError, IndexError):
        target_feature_map = int(target_map_size)

    backbone = VC1Backbone(
        in_channels=in_channels,
        model_version=model_version,
        patch_size=patch_size,
        normalize_input=normalize_input,
        target_feature_map=target_feature_map,
        upsample_first=vit_upsample_first,
        upsample_image_to_ideal_resolution=upsample_image_to_ideal_resolution,
        use_intermediate_layer=use_intermediate_layer,
        intermediate_layer_index=intermediate_layer_index,
        input_size=vit_input_size,
        input_range=input_range,
    )

    if freeze_backbone:
        backbone.freeze_backbone_func()

    post_adapter = CameraPostAdapter(
        feature_dim=backbone.vc1_dim,
        out_dim=out_dim,
        use_spatial_softmax=use_spatial_softmax,
        spatial_softmax_strategy=spatial_softmax_strategy,
        spatial_softmax_num_keypoints=spatial_softmax_num_keypoints,
        temperature=temperature,
        afa_num_heads=afa_num_heads,
        target_map_size=(target_feature_map, target_feature_map),
        last_act=last_act,
        use_layer_norm=use_layer_norm,
    )

    model = MultiViewWrapperAdvSplit(
        backbone=backbone,
        post_adapter=post_adapter,
        fusion_mode=fusion_mode,
        num_cameras=num_cameras,
        separate_weights=separate_weights,
        fuse_cameras_strategy=fuse_cameras_strategy,
    )
    return model
