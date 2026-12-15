import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import contextlib

try:
    from vc_models.models.vit import model_utils
except ImportError:
    pass



def _run_frozen_aware(module, x, chunk_size, call):
    """Run a ViT on x in chunks. If the ViT and the input need no gradient (frozen backbone),
    run under no_grad: at 224 px a batch of ~1k frames would otherwise OOM in attention."""
    needs_grad = x.requires_grad or any(p.requires_grad for p in module.parameters())
    ctx = contextlib.nullcontext() if (needs_grad and torch.is_grad_enabled()) else torch.no_grad()
    with ctx:
        if chunk_size and x.shape[0] > chunk_size:
            outs = [call(c) for c in x.split(chunk_size)]
            return torch.cat(outs, dim=0)
        return call(x)


def _resize_to_vit_input(x, input_size, patch_size):
    """Resize to input_size x input_size (or keep H, W if None), floored to a multiple of the
    patch size: e.g. 224 -> 224 for both VC-1 and DINO; 128 -> 128 (VC-1) / 126 (DINO)."""
    H, W = x.shape[2], x.shape[3]
    h, w = (input_size, input_size) if input_size else (H, W)
    size = ((h // patch_size) * patch_size, (w // patch_size) * patch_size)
    if (H, W) != size:
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    return x


class VC1Backbone(nn.Module):
    """
    Unified class handling both channel adaptation (PreAdapter) and the VC1 Vision Transformer.
    """
    def __init__(self, in_channels, model_version="vc1_vitb", patch_size=16, normalize_input=True, target_feature_map=32, upsample_first=True, input_size=224):
        super().__init__()
        self.patch_size = patch_size
        self.normalize_input = normalize_input
        # Inputs are RGB in [0, 1]; they are resized to input_size (VC-1 native: 224 -> 14x14 patches)
        # and ImageNet-normalized here, matching the VC-1 pre-training transform.
        self.input_size = input_size
        self.adapter_conv = None
        
        # Pre-adapter init
        if in_channels != 3:
            print(f"Initializing adapter conv to map {in_channels} channels to 3 channels for VC-1 backbone.")
            self.adapter_conv = nn.Conv2d(in_channels, 3, kernel_size=1)
            with torch.no_grad():
                nn.init.zeros_(self.adapter_conv.weight)
                nn.init.zeros_(self.adapter_conv.bias)
                for i in range(min(in_channels, 3)):
                    self.adapter_conv.weight[i, i, 0, 0] = 1.0

        # Backbone init
        # model_utils.load_model returns (model, embedding_dim, transform, metadata)
        self.backbone, self.vc1_dim, _, _ = model_utils.load_model(model_version)
        self.backbone.classifier_feature = "reshape_embedding"
        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self. target_feature_map = target_feature_map
        self.upsample_first = upsample_first
        
    @staticmethod
    def _interpolate_pos_embed(pos_embed, patch_size, H, W):
        N = pos_embed.shape[1] - 1
        class_pos_embed = pos_embed[:, :1]
        patch_pos_embed = pos_embed[:, 1:]
        dim = pos_embed.shape[-1]
        
        orig_size = int(math.sqrt(N))
        h0 = H // patch_size
        w0 = W // patch_size
        
        if h0 == orig_size and w0 == orig_size:
            return pos_embed
            
        patch_pos_embed = patch_pos_embed.reshape(1, orig_size, orig_size, dim).permute(0, 3, 1, 2)
        patch_pos_embed = F.interpolate(patch_pos_embed.float(), size=(h0, w0), mode='bicubic', align_corners=False)
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat((class_pos_embed, patch_pos_embed.to(pos_embed.dtype)), dim=1)

    def forward(self, x):
        # 1. Pre-adapter execution
        x = self.adapter_conv(x) if self.adapter_conv is not None else x
        x = _resize_to_vit_input(x, self.input_size, self.patch_size)

        if self.normalize_input:
            mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
            x = (x - mean) / std

        # 2. Backbone execution
        H_new, W_new = x.shape[2], x.shape[3]
        vit = self.backbone
        orig_pos_embed = vit.pos_embed
        orig_img_size = vit.patch_embed.img_size
        try:
            if H_new != orig_img_size[0] or W_new != orig_img_size[1]:
                vit.patch_embed.img_size = (H_new, W_new)
                vit.pos_embed = nn.Parameter(self._interpolate_pos_embed(orig_pos_embed, self.patch_size, H_new, W_new), requires_grad=False)
            features = _run_frozen_aware(vit, x, 256, vit)
        finally:
            vit.patch_embed.img_size = orig_img_size
            vit.pos_embed = orig_pos_embed
        # Post-Backbone Processing (Reshape, Interpolate, Adapt)
        # Step A: Reshape VC-1 sequence back to a 2D Spatial Grid
        if features.dim() == 3:
            B, N, C = features.shape
            h_patches = H_new // self.patch_size
            w_patches = W_new // self.patch_size
            
            # Since VC-1 has no [CLS] token, N exactly equals (h_patches * w_patches).
            # We permute channels and reshape directly to (Batch, Channels, Height, Width)
            feature_map = features.permute(0, 2, 1).reshape(B, C, h_patches, w_patches)
        else:
            # Fallback if your wrapper already outputs a 4D tensor
            feature_map = features 

        # Step B: Interpolate to 32x32 (Option A Strategy)
        if self.upsample_first:
            target_size = (self.target_feature_map, self.target_feature_map)
            if feature_map.shape[2:] != target_size:
                feature_map = F.interpolate(feature_map.float(), size=target_size, mode='bilinear', align_corners=False)

        return feature_map

    def freeze_backbone_func(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()
