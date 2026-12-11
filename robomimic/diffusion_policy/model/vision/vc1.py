"""
VC-1 backbone only (split architecture).
"""
import contextlib
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_vision_dir = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(_vision_dir, "eai-vc")):
    _vc_models_src = os.path.join(_vision_dir, "eai-vc", "vc_models", "src")
else:
    _vc_models_src = os.path.join(os.path.dirname(_vision_dir), "eai-vc", "vc_models", "src")

if os.path.exists(_vc_models_src) and _vc_models_src not in sys.path:
    sys.path.append(_vc_models_src)

try:
    from vc_models.models.vit import model_utils
except ImportError:
    model_utils = None  # type: ignore


def _resize_to_vit_input(x, input_size, patch_size):
    """Resize to input_size x input_size (or keep H, W if None), floored to a patch multiple."""
    H, W = x.shape[2], x.shape[3]
    h, w = (input_size, input_size) if input_size else (H, W)
    size = ((h // patch_size) * patch_size, (w // patch_size) * patch_size)
    if (H, W) != size:
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    return x


def _run_frozen_aware(module, x, chunk_size, call):
    """Run a ViT in chunks; under no_grad when neither the ViT nor the input needs gradients."""
    needs_grad = x.requires_grad or any(p.requires_grad for p in module.parameters())
    ctx = contextlib.nullcontext() if (needs_grad and torch.is_grad_enabled()) else torch.no_grad()
    with ctx:
        if chunk_size and x.shape[0] > chunk_size:
            return torch.cat([call(c) for c in x.split(chunk_size)], dim=0)
        return call(x)


def _vit_preprocess(x, input_size, patch_size, normalize_input, input_range):
    """Match GAP pre-training: RGB in [0, 1] -> resize to input_size -> ImageNet normalization.

    Diffusion Policy feeds images normalized to [-1, 1] (input_range="symmetric")."""
    if input_range == "symmetric":
        x = (x + 1.0) * 0.5
    x = _resize_to_vit_input(x, input_size, patch_size)
    if normalize_input:
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        x = (x - mean) / std
    return x


class VC1Backbone(nn.Module):
    """
    Channel pre-adapter + VC-1 ViT with reshape_embedding, optional upsample to target grid.
    """

    def __init__(
        self,
        in_channels,
        model_version="vc1_vitb",
        patch_size=16,
        normalize_input=False,
        target_feature_map=32,
        upsample_first=True,
        upsample_image_to_ideal_resolution=False,
        use_intermediate_layer=False,
        intermediate_layer_index=6,
        input_size=None,
        input_range="unit",
    ):
        super().__init__()
        if model_utils is None:
            raise ImportError(
                "vc_models not found. Ensure eai-vc is under "
                "diffusion_policy/model/vision/eai-vc."
            )

        self.patch_size = patch_size
        self.normalize_input = normalize_input
        self.adapter_conv = None
        self.target_feature_map = target_feature_map
        self.upsample_first = upsample_first
        self.upsample_image_to_ideal_resolution = upsample_image_to_ideal_resolution
        self.use_intermediate_layer = use_intermediate_layer
        self.intermediate_layer_index = intermediate_layer_index
        self.ideal_resolution = 224
        self.input_size = input_size      # e.g. 128 (paper); None keeps the input size
        self.input_range = input_range    # "unit" ([0, 1]) or "symmetric" ([-1, 1], Diffusion Policy)

        if in_channels != 3:
            self.adapter_conv = nn.Conv2d(in_channels, 3, kernel_size=1)
            with torch.no_grad():
                nn.init.zeros_(self.adapter_conv.weight)
                nn.init.zeros_(self.adapter_conv.bias)
                for i in range(min(in_channels, 3)):
                    self.adapter_conv.weight[i, i, 0, 0] = 1.0

        self.backbone, self.vc1_dim, _, _ = model_utils.load_model(model_version)
        self.backbone.classifier_feature = "reshape_embedding"
        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.feature_map_channels = self.vc1_dim

    @staticmethod
    def _interpolate_pos_embed(pos_embed, patch_size, H, W):
        class_pos_embed = pos_embed[:, :1]
        patch_pos_embed = pos_embed[:, 1:]
        dim = pos_embed.shape[-1]
        N = pos_embed.shape[1] - 1
        orig_size = int(math.sqrt(N))
        h0 = H // patch_size
        w0 = W // patch_size
        if h0 == orig_size and w0 == orig_size:
            return pos_embed
        patch_pos_embed = patch_pos_embed.reshape(1, orig_size, orig_size, dim).permute(0, 3, 1, 2)
        patch_pos_embed = F.interpolate(
            patch_pos_embed.float(), size=(h0, w0), mode="bicubic", align_corners=False
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat((class_pos_embed, patch_pos_embed.to(pos_embed.dtype)), dim=1)

    def forward(self, x):
        x = self.adapter_conv(x) if self.adapter_conv is not None else x
        if self.upsample_image_to_ideal_resolution and (
            x.shape[2] != self.ideal_resolution or x.shape[3] != self.ideal_resolution
        ):
            x = F.interpolate(
                x,
                size=(self.ideal_resolution, self.ideal_resolution),
                mode="bicubic",
                align_corners=False,
            )
        x = _vit_preprocess(x, self.input_size, self.patch_size, self.normalize_input, self.input_range)

        H_new, W_new = x.shape[2], x.shape[3]
        vit = self.backbone
        orig_pos_embed = vit.pos_embed
        orig_img_size = vit.patch_embed.img_size
        try:
            if H_new != orig_img_size[0] or W_new != orig_img_size[1]:
                vit.patch_embed.img_size = (H_new, W_new)
                vit.pos_embed = nn.Parameter(
                    self._interpolate_pos_embed(orig_pos_embed, self.patch_size, H_new, W_new),
                    requires_grad=False,
                )
            if self.use_intermediate_layer:
                B = x.shape[0]
                tokens = vit.patch_embed(x)
                tokens = tokens + vit.pos_embed[:, 1:, :]
                cls_token = vit.cls_token + vit.pos_embed[:, :1, :]
                tokens = torch.cat((cls_token.expand(B, -1, -1), tokens), dim=1)

                selected_tokens = None
                for block_idx, block in enumerate(vit.blocks):
                    tokens = block(tokens)
                    if block_idx == self.intermediate_layer_index:
                        selected_tokens = tokens

                if selected_tokens is None:
                    raise ValueError(
                        f"intermediate_layer_index={self.intermediate_layer_index} is out of range "
                        f"for VC1 backbone with {len(vit.blocks)} blocks."
                    )
                features = vit.handle_outcome(selected_tokens)
            else:
                features = _run_frozen_aware(vit, x, 256, vit)
        finally:
            vit.patch_embed.img_size = orig_img_size
            vit.pos_embed = orig_pos_embed

        if features.dim() == 3:
            B, N, C = features.shape
            h_patches = H_new // self.patch_size
            w_patches = W_new // self.patch_size
            feature_map = features.permute(0, 2, 1).reshape(B, C, h_patches, w_patches)
        else:
            feature_map = features

        if self.upsample_first:
            target_size = (self.target_feature_map, self.target_feature_map)
            if feature_map.shape[2:] != target_size:
                feature_map = F.interpolate(feature_map, size=target_size, mode="bilinear", align_corners=False)

        return feature_map

    def freeze_backbone_func(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()
