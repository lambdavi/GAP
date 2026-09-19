import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision.models import resnet18
import torchvision

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusion_policy.model.vision.backbones.spatial_softmax import SpatialSoftmax, GaussianSpatialSoftmax, SpatialSoftmaxWithFeatures
from r3m import load_r3m

def make_mlp(in_channels, mlp_channels, act_builder=nn.ReLU, last_act=True):
    c_in = in_channels
    module_list = []
    for idx, c_out in enumerate(mlp_channels):
        module_list.append(nn.Linear(c_in, c_out))
        if last_act or idx < len(mlp_channels) - 1:
            module_list.append(act_builder())
        c_in = c_out
    return nn.Sequential(*module_list)
def replace_bn_with_gn(module, num_groups=8):
    """
    Recursively replaces BatchNorm2d with GroupNorm.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            # Create GroupNorm matching the channel count
            gn = nn.GroupNorm(num_groups, child.num_features)
            # (Optional) We could copy weights, but BN statistics don't map 1:1 to GN
            # so we generally leave GN as default init or just copy affine params.
            gn.weight = nn.Parameter(child.weight.clone())
            gn.bias = nn.Parameter(child.bias.clone())
            setattr(module, name, gn)
        else:
            replace_bn_with_gn(child, num_groups)

class MediumFastResNet(nn.Module):
    def __init__(
        self,
        in_channels,
        out_dim,
        use_spatial_softmax=True,
        spatial_softmax_strategy="vanilla", # New Parameter
        spatial_softmax_num_keypoints=32,
        pretrained=False,
        freeze_backbone=False,
        temperature=1.0,
        pretrain_model=None,
        backbone_name="resnet18"
    ):
        super().__init__()
        
        # 1. LOAD PRETRAINED (Crucial for avoiding 0% SR)
        # We load the full model first to extract weights
        if pretrained and pretrain_model == "r3m":
            backbone=load_r3m(backbone_name).module.convnet
        else:
            backbone = getattr(torchvision.models, backbone_name)(pretrained=pretrained)
            print(f"Loaded pretrained {backbone_name}")
            
        if backbone_name in ["resnet18", "resnet34"]:
            self.feature_map_channels = 128
            stride_conv_name = "conv1"
        elif backbone_name in ["resnet50", "resnet101"]:
            self.feature_map_channels = 512
            stride_conv_name = "conv2"
        else:
            raise ValueError(f"Unknown backbone {backbone_name}")

        # 2. SMART WEIGHT GRAFTING (The Fix for 6 Channels)
        if in_channels != 3:
            old_conv = backbone.conv1
            # Create new layer with target channels
            new_conv = nn.Conv2d(
                in_channels, 64,
                kernel_size=7, stride=2, padding=3, bias=False
            )
            
            with torch.no_grad():
                if in_channels > 3:
                    # Copy RGB weights to the first 3 channels
                    new_conv.weight[:, :3] = old_conv.weight
                    # Replicate weights for extra channels (e.g. segmentation)
                    # This tricks the model into treating extra channels like visual features initially
                    for i in range(3, in_channels):
                        new_conv.weight[:, i] = old_conv.weight[:, i % 3]
                else:
                    # Handle cases with < 3 channels (e.g. 1 channel segmentation)
                    # We average the RGB weights to initialize the single channel
                    avg_weight = torch.mean(old_conv.weight, dim=1, keepdim=True) # [64, 1, 7, 7]
                    if in_channels == 1:
                        new_conv.weight.copy_(avg_weight)
                    else:
                        # For 2 channels, just replicate the average
                        for i in range(in_channels):
                            new_conv.weight[:, i:i+1] = avg_weight
            
            backbone.conv1 = new_conv
        # 3. TRUNCATE & OPTIMIZE (The Fix for Speed)
        # We stop after Layer 2. This removes the heaviest layers (3 & 4).
        # We change Layer 2 stride to 1 to maintain 32x32 resolution for your Decoder.
        getattr(backbone.layer2[0], stride_conv_name).stride = (1, 1)
        if hasattr(backbone.layer2[0], 'downsample') and backbone.layer2[0].downsample is not None:
             backbone.layer2[0].downsample[0].stride = (1, 1)
        if freeze_backbone:
            # freeze up to layer2 (exclude)
            # Modules to freeze: conv1, bn1, layer1
            for module in [backbone.conv1, backbone.bn1, backbone.layer1]:
                for param in module.parameters():
                    param.requires_grad = False
        self.cnn = nn.Sequential(
            backbone.conv1,      # 64 filters, /2 downsample
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,    # /2 downsample (Important for receptive field!)
            backbone.layer1,     # 64 filters, 1x
            backbone.layer2      # 128 filters, 1x (Stride modified)
        )
        
        # 4. SWAP BN -> GN (The Fix for Stability)
        replace_bn_with_gn(self.cnn, num_groups=8)

        # Output Specs:
        # Input: 128x128
        # Output: 32x32 resolution, 128 channels.
        
        # 5. Policy Head
        self.out_dim = out_dim
        if use_spatial_softmax:
            if spatial_softmax_strategy == "gaussian":
                print("Using Gaussian Spatial Softmax (5 features per keypoint)")
                self.pool = GaussianSpatialSoftmax(input_shape=(self.feature_map_channels, 32, 32), num_kp=spatial_softmax_num_keypoints, temperature=temperature)
                # Input to MLP = num_keypoints * 5 (x, y, sigma_x, sigma_y, presence)
                mlp_in_dim = spatial_softmax_num_keypoints * 5
            elif spatial_softmax_strategy == "vanilla":
                print("Using Vanilla Spatial Softmax (2 features per keypoint)")
                # Note: Layer 2 outputs 128 channels
                self.pool = SpatialSoftmax(input_shape=(self.feature_map_channels, 32, 32), num_kp=spatial_softmax_num_keypoints, temperature=temperature)
                mlp_in_dim = spatial_softmax_num_keypoints * 2
            elif spatial_softmax_strategy == "dense":
                print("Using Spatial Softmax with features")
                self.pool = SpatialSoftmaxWithFeatures(input_shape=(self.feature_map_channels, 32, 32), num_kp=spatial_softmax_num_keypoints, temperature=temperature)
                mlp_in_dim = spatial_softmax_num_keypoints * (2 + self.feature_map_channels) 
        else:
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            mlp_in_dim = self.feature_map_channels
        self.fc = make_mlp(mlp_in_dim, [out_dim], last_act=True)

    def forward(self, image, return_features=False, eval_mode=False, return_heatmaps=False):
        feature_map = self.cnn(image)
        if isinstance(self.pool, SpatialSoftmax) or isinstance(self.pool, GaussianSpatialSoftmax):
            if return_heatmaps:
                x, heatmaps = self.pool(feature_map, eval_mode=eval_mode, return_heatmaps=True)
            else:
                x = self.pool(feature_map, eval_mode=eval_mode)
        elif isinstance(self.pool, SpatialSoftmaxWithFeatures):
            x, descriptors = self.pool(feature_map, eval_mode=eval_mode, return_descriptors=True) 
            #DEBUG: print(descriptors.shape)
            x = torch.cat([x, descriptors], dim=-1)
        else:
            x = self.pool(feature_map)
        #print(x.shape)
        x_flat = x.flatten(1)
        embedding = self.fc(x_flat)
        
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
# --- 2. FAST RESNET (Updated Logic) ---
class MediumFastResNetAdv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_dim,
        use_spatial_softmax=True,
        spatial_softmax_strategy="vanilla", # New Parameter
        spatial_softmax_num_keypoints=32,
        pretrained=False,
        freeze_backbone=False,
        temperature=1.0,
        pretrain_model=None,
        backbone_name="resnet18"
    ):
        super().__init__()
        
        # 1. LOAD PRETRAINED (Crucial for avoiding 0% SR)
        # We load the full model first to extract weights
        if pretrained and pretrain_model == "r3m":
            backbone = load_r3m(backbone_name).module.convnet
            
        else:
            backbone = getattr(torchvision.models, backbone_name)(pretrained=pretrained)
            print(f"Loaded pretrained {backbone_name}")

        if backbone_name in ["resnet18", "resnet34"]:
            self.feature_map_channels = 128
        elif backbone_name in ["resnet50", "resnet101"]:
            self.feature_map_channels = 512
        else:
            raise ValueError(f"Unknown backbone {backbone_name}")

        # 2. SMART WEIGHT GRAFTING (The Fix for 6 Channels)
        if in_channels != 3:
            old_conv = backbone.conv1
            # Create new layer with target channels
            new_conv = nn.Conv2d(
                in_channels, 64,
                kernel_size=7, stride=2, padding=3, bias=False
            )
            
            with torch.no_grad():
                if in_channels > 3:
                    # Copy RGB weights to the first 3 channels
                    new_conv.weight[:, :3] = old_conv.weight
                    # Replicate weights for extra channels (e.g. segmentation)
                    # This tricks the model into treating extra channels like visual features initially
                    for i in range(3, in_channels):
                        new_conv.weight[:, i] = old_conv.weight[:, i % 3]
                else:
                    # Handle cases with < 3 channels (e.g. 1 channel segmentation)
                    # We average the RGB weights to initialize the single channel
                    avg_weight = torch.mean(old_conv.weight, dim=1, keepdim=True) # [64, 1, 7, 7]
                    if in_channels == 1:
                        new_conv.weight.copy_(avg_weight)
                    else:
                        # For 2 channels, just replicate the average
                        for i in range(in_channels):
                            new_conv.weight[:, i:i+1] = avg_weight
            
            backbone.conv1 = new_conv
        
        if freeze_backbone:
            # freeze up to layer2 (exclude)
            # Modules to freeze: conv1, bn1, layer1
            for module in [backbone.conv1, backbone.bn1, backbone.layer1]:
                for param in module.parameters():
                    param.requires_grad = False

        # 3. TRUNCATE & OPTIMIZE (The Fix for Speed)
        # We stop after Layer 2. This removes the heaviest layers (3 & 4).
        # We change Layer 2 stride to 1 to maintain 32x32 resolution for your Decoder.
        # Speed optimization idea
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(self.feature_map_channels, self.feature_map_channels, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, self.feature_map_channels), 
            nn.ReLU()
        )
        self.cnn = nn.Sequential(
            backbone.conv1,      # 64 filters, /2 downsample
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,    # /2 downsample (Important for receptive field!)
            backbone.layer1,     # 64 filters, 1x
            backbone.layer2,      # 128 filters, 1x (Stride modified)
            self.upsample   # Upsample to 32x32
        )
        
        # 4. SWAP BN -> GN (The Fix for Stability)
        replace_bn_with_gn(self.cnn, num_groups=8)

        # Output Specs:
        # Input: 128x128
        # Output: 32x32 resolution, 128 channels.
        
        # 5. Policy Head
        self.out_dim = out_dim
        if use_spatial_softmax:
            if spatial_softmax_strategy == "gaussian":
                print("Using Gaussian Spatial Softmax (5 features per keypoint)")
                self.pool = GaussianSpatialSoftmax(input_shape=(self.feature_map_channels, 32, 32), num_kp=spatial_softmax_num_keypoints, temperature=temperature)
                # Input to MLP = num_keypoints * 5 (x, y, sigma_x, sigma_y, presence)
                mlp_in_dim = spatial_softmax_num_keypoints * 5
            elif spatial_softmax_strategy == "vanilla":
                print("Using Vanilla Spatial Softmax (2 features per keypoint)")
                # Note: Layer 2 outputs 128 channels
                self.pool = SpatialSoftmax(input_shape=(self.feature_map_channels, 32, 32), num_kp=spatial_softmax_num_keypoints, temperature=temperature)
                mlp_in_dim = spatial_softmax_num_keypoints * 2
            elif spatial_softmax_strategy == "dense":
                self.pool = SpatialSoftmaxWithFeatures(input_shape=(self.feature_map_channels, 32, 32), num_kp=spatial_softmax_num_keypoints, temperature=temperature)
                mlp_in_dim = spatial_softmax_num_keypoints * (2+self.feature_map_channels)
        else:
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            mlp_in_dim = self.feature_map_channels
        self.fc = make_mlp(mlp_in_dim, [out_dim], last_act=True)

    def forward(self, image, return_features=False, eval_mode=False, return_heatmaps=False):
        feature_map = self.cnn(image)
        if isinstance(self.pool, SpatialSoftmax) or isinstance(self.pool, GaussianSpatialSoftmax):
            if return_heatmaps:
                x, heatmaps = self.pool(feature_map, eval_mode=eval_mode, return_heatmaps=True)
            else:
                x = self.pool(feature_map, eval_mode=eval_mode)
        elif isinstance(self.pool, SpatialSoftmaxWithFeatures):
            x, descriptors = self.pool(feature_map, eval_mode=eval_mode, return_descriptors=True) 
            #DEBUG: print(descriptors.shape)
            x = torch.cat([x, descriptors], dim=-1)
        else:
            x = self.pool(feature_map)
        x_flat = x.flatten(1)
        embedding = self.fc(x_flat)
        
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
# --- 3. MASK DECODER (Unchanged) ---