import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

class DinoBackbone(nn.Module):
    """
    Unified class handling both channel adaptation (PreAdapter) and the DINO Vision Transformer.
    """
    def __init__(self, in_channels, model_version="v2", size="base", patch_size=14, normalize_input=False,target_feature_map=32, upsample_first=True):
        super().__init__()
        self.patch_size = patch_size
        self.normalize_input = normalize_input
        self.adapter_conv = None
        self.target_feature_map = target_feature_map 
        self.upsample_first = upsample_first
        # Pre-adapter init
        if in_channels != 3:
            print(f"Initializing adapter conv to map {in_channels} channels to 3 channels for DINO backbone.")
            self.adapter_conv = nn.Conv2d(in_channels, 3, kernel_size=1)
            with torch.no_grad():
                nn.init.zeros_(self.adapter_conv.weight)
                nn.init.zeros_(self.adapter_conv.bias)
                for i in range(min(in_channels, 3)):
                    self.adapter_conv.weight[i, i, 0, 0] = 1.0
                    
        # Backbone init
        if model_version == "v2":
            model_name = f"facebook/dinov2-{size}"
            self.patch_size = 14
        else:
            self.patch_size = 16
            model_name = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
            
        self.backbone = AutoModel.from_pretrained(model_name)
        self.dino_dim = self.backbone.config.hidden_size
        #self.patch_size = getattr(self.backbone.config, "patch_size", 14)
        self.num_registers = getattr(self.backbone.config, "num_register_tokens", 0)

    """def forward(self, x):
        # 1. Pre-adapter execution
        x = self.adapter_conv(x) if self.adapter_conv is not None else x
        
        H, W = x.shape[2], x.shape[3]
        h_mult = (H // self.patch_size) * self.patch_size
        w_mult = (W // self.patch_size) * self.patch_size
        
        if H != h_mult or W != w_mult:
            x = F.interpolate(x, size=(h_mult, w_mult), mode='bilinear', align_corners=False)
            
        if self.normalize_input:
            mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
            x = (x - mean) / std
            
        # 2. Backbone execution
        outputs = self.backbone(pixel_values=x)
        tokens = outputs.last_hidden_state
        start_idx = 1 + self.num_registers
        tokens = tokens[:, start_idx:, :]
        
        # Reshape the 1D sequence grid back into dense feature map
        B, N, C = tokens.shape
        side = int(N ** 0.5)
        return tokens.reshape(B, side, side, C).permute(0, 3, 1, 2)"""
    def forward(self, x):
        # 1. Pre-adapter execution
        x = self.adapter_conv(x) if self.adapter_conv is not None else x
        
        H, W = x.shape[2], x.shape[3]
        h_mult = (H // self.patch_size) * self.patch_size
        w_mult = (W // self.patch_size) * self.patch_size
        
        if H != h_mult or W != w_mult:
            x = F.interpolate(x, size=(h_mult, w_mult), mode='bilinear', align_corners=False)
            
        if self.normalize_input:
            mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
            x = (x - mean) / std
            
        # ---> FIX: Calculate exact grid dimensions here <---
        h_patches = x.shape[2] // self.patch_size
        w_patches = x.shape[3] // self.patch_size

        # 2. Backbone execution
        outputs = self.backbone(pixel_values=x)
        tokens = outputs.last_hidden_state
        start_idx = 1 + self.num_registers
        tokens = tokens[:, start_idx:, :]
        
        # 3. Reshape using exact patch counts (safe for rectangular images)
        B, N, C = tokens.shape
        feature_map = tokens.reshape(B, h_patches, w_patches, C).permute(0, 3, 1, 2)

        # 4. Interpolate to Target Grid (32x32)
        if self.upsample_first:
            target_map_size = (self.target_feature_map, self.target_feature_map)
            if feature_map.shape[2:] != target_map_size:
                feature_map = F.interpolate(feature_map, size=target_map_size, mode='bilinear', align_corners=False)

        # Dense map passed to CameraPostAdapter / used as MAE reconstruction target when pretraining.
        return feature_map

    def freeze_backbone_func(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()
