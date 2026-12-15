import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from diffusion_policy.model.vision.vc1 import _run_frozen_aware, _vit_preprocess


class DinoBackbone(nn.Module):
    """
    DINO backbone with optional channel adapter and target-map upsampling.
    Designed for the split backbone+adapter branch.
    """

    def __init__(
        self,
        in_channels,
        model_version="v3",
        size="base",
        patch_size=14,
        normalize_input=False,
        target_feature_map=32,
        upsample_first=True,
        upsample_image_to_ideal_resolution=False,
        use_intermediate_layer=False,
        input_size=None,
        input_range="unit",
    ):
        super().__init__()
        self.patch_size = patch_size
        self.normalize_input = normalize_input
        self.target_feature_map = target_feature_map
        self.upsample_first = upsample_first
        self.upsample_image_to_ideal_resolution = upsample_image_to_ideal_resolution
        self.use_intermediate_layer = use_intermediate_layer
        self.adapter_conv = None
        self.ideal_resolution = 224
        self.input_size = input_size
        self.input_range = input_range

        if in_channels != 3:
            print(f"WARNING: Initializing adapter conv to map {in_channels} channels to 3 channels for DINO backbone.")
            self.adapter_conv = nn.Conv2d(in_channels, 3, kernel_size=1)
            with torch.no_grad():
                nn.init.zeros_(self.adapter_conv.weight)
                nn.init.zeros_(self.adapter_conv.bias)
                for i in range(min(in_channels, 3)):
                    self.adapter_conv.weight[i, i, 0, 0] = 1.0

        if model_version == "v2":
            model_name = f"facebook/dinov2-{size}"
        else:
            model_name = "facebook/dinov3-vits16plus-pretrain-lvd1689m"

        self.backbone = AutoModel.from_pretrained(model_name)
        self.dino_dim = self.backbone.config.hidden_size
        self.feature_map_channels = self.dino_dim
        self.num_registers = getattr(self.backbone.config, "num_register_tokens", 0)
        self.patch_size = getattr(self.backbone.config, "patch_size", 14)

    def forward(self, x):
        x = self.adapter_conv(x) if self.adapter_conv is not None else x
        if self.upsample_image_to_ideal_resolution and (
            x.shape[2] != self.ideal_resolution or x.shape[3] != self.ideal_resolution
        ):
            x = F.interpolate(x, size=(self.ideal_resolution, self.ideal_resolution), mode="bicubic", align_corners=False)

        x = _vit_preprocess(x, self.input_size, self.patch_size, self.normalize_input, self.input_range)

        h_patches = x.shape[2] // self.patch_size
        w_patches = x.shape[3] // self.patch_size

        def _tokens(c):
            out = self.backbone(pixel_values=c, output_hidden_states=self.use_intermediate_layer)
            return out.hidden_states[6] if self.use_intermediate_layer else out.last_hidden_state

        tokens = _run_frozen_aware(self.backbone, x, 256, _tokens)
        start_idx = 1 + self.num_registers
        tokens = tokens[:, start_idx:, :]
        bsz, _, channels = tokens.shape
        feature_map = tokens.reshape(bsz, h_patches, w_patches, channels).permute(0, 3, 1, 2)

        if self.upsample_first:
            target = (self.target_feature_map, self.target_feature_map)
            if feature_map.shape[2:] != target:
                feature_map = F.interpolate(feature_map, size=target, mode="bilinear", align_corners=False)

        return feature_map

    def freeze_backbone_func(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()
