import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from typing import Callable, Tuple, Optional
import numpy as np
import math
import os
import sys
class SpatialSoftmax(nn.Module):
    def __init__(self, input_shape, num_kp=None, temperature=1.0):
        super().__init__()
        self._in_c, self._in_h, self._in_w = input_shape
        self.latest_attention = None
        self.temperature = temperature

        if num_kp is not None:
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c

        # Create coordinate grid
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h))
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

    def forward(self, features, eval_mode=False, return_heatmaps=False):
        if self.nets is not None:
            features = self.nets(features)
        
        B, C, H, W = features.shape
        features = features.reshape(-1, H * W)
        attention = F.softmax(features / self.temperature, dim=-1)
        
        # Dynamic handling of grid size
        if self.pos_grid.shape[0] != H * W:
            # Generate grid on the fly matching the current feature map size
            device = features.device
            pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, W), np.linspace(-1.0, 1.0, H))
            pos_x = torch.from_numpy(pos_x.reshape(H * W, 1)).float().to(device)
            pos_y = torch.from_numpy(pos_y.reshape(H * W, 1)).float().to(device)
            self.pos_grid = torch.cat([pos_x, pos_y], dim=1)
            # Update internal state for consistency (optional but good practice)
            self._in_h, self._in_w = H, W

        expected_xy = attention @ self.pos_grid
        feature_keypoints = expected_xy.view(B, C, 2)
        
        if eval_mode:
            # Store attention for heatmap viz
            self.latest_attention = attention.view(B, C, H, W).detach().cpu()
            
            # Calculate statistics for ellipse viz
            # pos_grid: (HW, 2)
            x_grid = self.pos_grid[:, 0].view(1, 1, -1) # (1, 1, HW)
            y_grid = self.pos_grid[:, 1].view(1, 1, -1)
            
            expected_x = feature_keypoints[:, :, 0].unsqueeze(-1) # (B, C, 1)
            expected_y = feature_keypoints[:, :, 1].unsqueeze(-1)
            
            diff_x = x_grid - expected_x
            diff_y = y_grid - expected_y
            
            attention_reshaped = attention.view(B, C, -1)
            var_x = torch.sum(attention_reshaped * (diff_x**2), dim=-1)
            var_y = torch.sum(attention_reshaped * (diff_y**2), dim=-1)
            cov_xy = torch.sum(attention_reshaped * (diff_x * diff_y), dim=-1)
            
            self.latest_stats = {
                'expected_xy': feature_keypoints.detach().cpu(),
                'var_x': var_x.detach().cpu(),
                'var_y': var_y.detach().cpu(),
                'cov_xy': cov_xy.detach().cpu()
            }
        if return_heatmaps:
            # Reshape attention back to (B, K, H, W) for the loss function
            return feature_keypoints, attention.view(B, C, H, W)   
        return feature_keypoints
# --- 1a. SPATIAL SOFTMAX WITH DESCRIPTORS (Updated to match signature) ---


from r3m import load_r3m
def _replace_submodules(
    root_module: nn.Module, predicate: Callable[[nn.Module], bool], func: Callable[[nn.Module], nn.Module]
) -> nn.Module:
    """
    Utility from LeRobot to recursively replace submodules (e.g., BN -> GN).
    """
    if predicate(root_module):
        return func(root_module)

    replace_list = [k.split(".") for k, m in root_module.named_modules(remove_duplicate=True) if predicate(m)]
    for *parents, k in replace_list:
        parent_module = root_module
        if len(parents) > 0:
            parent_module = root_module.get_submodule(".".join(parents))
        if isinstance(parent_module, nn.Sequential):
            src_module = parent_module[int(k)]
        else:
            src_module = getattr(parent_module, k)
        tgt_module = func(src_module)
        if isinstance(parent_module, nn.Sequential):
            parent_module[int(k)] = tgt_module
        else:
            setattr(parent_module, k, tgt_module)
    return root_module

class LeRobotResNet(nn.Module):
    """
    A strict adaptation of LeRobot's DiffusionRgbEncoder that supports:
    1. >3 Input Channels (via Weight Grafting)
    2. Explicit arguments (to match your Agent's signature)
    3. Feature map return (to support your MaskDecoder)
    """
    def __init__(
        self,
        in_channels: int,
        out_dim: int,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        pretrain_model: str = None,
        use_spatial_softmax: bool = True,
        spatial_softmax_strategy: str = "vanilla", # LeRobot default is vanilla
        spatial_softmax_num_keypoints: int = 32,
        crop_shape: Optional[Tuple[int, int]] = None, # (H, W) if you want cropping
        crop_is_random: bool = True,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.pretrain_model = pretrain_model
        
        # --- 1. Image Preprocessing (LeRobot Logic) ---
        if crop_shape is not None:
            self.do_crop = True
            self.center_crop = torchvision.transforms.CenterCrop(crop_shape)
            if crop_is_random:
                self.maybe_random_crop = torchvision.transforms.RandomCrop(crop_shape)
            else:
                self.maybe_random_crop = self.center_crop
        else:
            self.do_crop = False

        # --- 2. Backbone Loading ---
        weights = "IMAGENET1K_V1" if pretrained else None
        # Load full model to get weights
        if pretrained and pretrain_model == "r3m":
            import r3m
            r3m.device = 'cpu'
            full_model = load_r3m(backbone).module.convnet.cpu()
        else:
            full_model = getattr(torchvision.models, backbone)(weights=weights)
        # --- 3. Smart Input Grafting (The fix for 6 channels) ---
        # LeRobot assumes 3 channels. We apply the grafting fix here so we can 
        # still use the standard backbone structure.
        if in_channels != 3:
            old_conv = full_model.conv1
            new_conv = nn.Conv2d(
                in_channels, 
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size, 
                stride=old_conv.stride, 
                padding=old_conv.padding, 
                bias=old_conv.bias
            )
            
            with torch.no_grad():
                # Copy RGB weights
                new_conv.weight[:, :3] = old_conv.weight
                # Replicate weights for extra channels (e.g., depth/segmentation)
                # This ensures the new channels have valid initial distributions
                for i in range(3, in_channels):
                    new_conv.weight[:, i] = old_conv.weight[:, i % 3]
            
            full_model.conv1 = new_conv

        # --- 4. Standard LeRobot Structure (No Truncation Optimization) ---
        # LeRobot removes only the last 2 layers (avgpool, fc).
        # This keeps Layer 3 and Layer 4, meaning the output is 1/32 resolution (4x4 for 128px input).
        self.backbone = nn.Sequential(*(list(full_model.children())[:-2]))
         
        # --- 5. GroupNorm Replacement (LeRobot Standard) ---
        # Replaces all BN with GN (Group=8 usually, or computed dynamically)
        # Note: We apply this even if pretrained, as LeRobot/Diffusion Policy often prefer GN.
        if freeze_backbone == False:
            self.backbone = _replace_submodules(
                root_module=self.backbone,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(
                    num_groups=x.num_features // 16 if x.num_features >= 16 else 1, 
                    num_channels=x.num_features
                ).to(x.weight.device), 
            )        # --- 6. Pooling & Head ---
        # Use dry run to determine feature map shape (Standard LeRobot practice)
        # We assume 128x128 input based on your previous code context
        # Get the device from the backbone
        params_iter = self.backbone.parameters()
        try:
            device = next(params_iter).device
        except StopIteration:
            device = torch.device('cpu') # Fallback if no params

        dummy_input = torch.zeros(1, in_channels, 128, 128, device=device)
        if self.do_crop:
            dummy_input = self.center_crop(dummy_input)
            
        with torch.no_grad():
            feature_map = self.backbone(dummy_input)
        
        feature_shape = feature_map.shape[1:] # (C, H, W) e.g., (512, 4, 4)
        # print(f"LeRobot Backbone Output Shape: {feature_shape}")
        
        # Expose this for your MaskDecoder
        self.feature_map_channels = feature_shape[0]

        if use_spatial_softmax:
            # Note: LeRobot typically uses a custom SpatialSoftmax, but your existing class 
            # works fine if dimensions match.
            if spatial_softmax_strategy == "gaussian":
                # Assuming you have this class from your previous code
                pass
            else:
                self.pool = SpatialSoftmax(input_shape=feature_shape, num_kp=spatial_softmax_num_keypoints)
                mlp_in_dim = spatial_softmax_num_keypoints * 2
        else:
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            mlp_in_dim = self.feature_map_channels

        # Projection head to match your out_dim requirements
        # Matches structure: (out): Linear, (relu): ReLU
        self.out = nn.Linear(mlp_in_dim, out_dim)
        self.relu = nn.ReLU()

    def forward(self, x, return_features=False, eval_mode=False, return_heatmaps=False):
        if self.pretrain_model == "r3m":
            x = x * 255.0
        # 1. Crop
        if self.do_crop:
            if self.training:
                x = self.maybe_random_crop(x)
            else:
                x = self.center_crop(x)

        # 2. Backbone
        feature_map = self.backbone(x)

        # 3. Pool
        if isinstance(self.pool, SpatialSoftmax):
            if return_heatmaps:
                x, heatmaps = self.pool(feature_map, eval_mode=eval_mode, return_heatmaps=True)
            else:
                x = self.pool(feature_map, eval_mode=eval_mode)
        else:
            x = self.pool(feature_map)
        
        x_flat = x.flatten(1)
        embedding = self.relu(self.out(x_flat))
        
        # 4. Construct Return
        ret = [embedding]
        
        if return_features:
            ret.append(feature_map)
        
        # This is the crucial part for your auxiliary loss
        if return_heatmaps:
            ret.append(x_flat)
            ret.append(heatmaps)
            
        if len(ret) == 1:
            return ret[0]
        return tuple(ret)

if __name__ == "__main__":
    # Quick test to verify it runs
    model = LeRobotResNet(in_channels=3, out_dim=256, backbone="resnet50", pretrained=False)
    dummy_input = torch.randn(2, 3, 128, 128) # Batch of 2, 3 channels, 128x128
    features = model(dummy_input)
    print("Output feature shape:", features.shape)