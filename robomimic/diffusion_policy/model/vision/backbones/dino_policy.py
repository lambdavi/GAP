import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel
from diffusion_policy.model.vision.backbones.spatial_softmax import SpatialSoftmax, GaussianSpatialSoftmax, SpatialSoftmaxWithFeatures
class DinoPolicyNetv3(nn.Module):
    def __init__(
        self,
        in_channels,
        out_dim,
        use_spatial_softmax=True,
        spatial_softmax_strategy="vanilla", 
        spatial_softmax_num_keypoints=32,
        model_version="v2", # "v2" or "v3"
        freeze_backbone=True,
        input_resolution=None,
        temperature=1.0 
    ):
        super().__init__()
        
        self.input_resolution = input_resolution
        
        # 1. LOAD BACKBONE
        if model_version == "v2":
            model_path = "facebook/dinov2-small" 
        else:
            model_path = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
            
        print(f"Loading DINO backbone: {model_path}")
        self.backbone = AutoModel.from_pretrained(model_path)
        self.config = self.backbone.config
        
        # Auto-detect config to avoid hardcoded errors
        self.dino_dim = self.config.hidden_size
        self.patch_size = getattr(self.config, "patch_size", 14)
        self.num_registers = getattr(self.config, "num_register_tokens", 0)

        # 2. FREEZE BACKBONE
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

        # 3. CHANNEL ADAPTER (Learnable)
        # Maps N channels -> 3 RGB channels
        self.adapter_conv = None
        if in_channels != 3:
            self.adapter_conv = nn.Conv2d(in_channels, 3, kernel_size=1)
            # Initialize: RGB identity, others zero
            with torch.no_grad():
                if in_channels > 3:
                    nn.init.zeros_(self.adapter_conv.weight)
                    nn.init.zeros_(self.adapter_conv.bias)
                    for i in range(3):
                        self.adapter_conv.weight[i, i, 0, 0] = 1.0

        # 4. DECODER & SPATIAL SOFTMAX
        # We target 32x32 feature maps
        self.target_map_size = (32, 32) 
        self.use_spatial_softmax = use_spatial_softmax
        
        # FIX: Add a Non-Linear Decoder 
        # (Conv3x3 -> ReLU -> Conv1x1) to help frozen DINO find keypoints.
        # We only use this for vanilla/gaussian to avoid breaking 'dense' feature sampling.
        self.decoder = None
        pool_input_channels = self.dino_dim

        if use_spatial_softmax and spatial_softmax_strategy in ["vanilla", "gaussian"]:
            self.decoder = nn.Sequential(
                nn.Conv2d(self.dino_dim, 256, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(256, spatial_softmax_num_keypoints, kernel_size=1)
            )
            # Softmax now receives pre-calculated heatmaps, not raw DINO features
            pool_input_channels = spatial_softmax_num_keypoints

        if use_spatial_softmax:
            if spatial_softmax_strategy == "gaussian":
                self.pool = GaussianSpatialSoftmax(
                    input_shape=(pool_input_channels, 32, 32), 
                    num_kp=spatial_softmax_num_keypoints,
                    temperature=temperature
                )
                mlp_in_dim = spatial_softmax_num_keypoints * 5
            elif spatial_softmax_strategy == "vanilla":
                self.pool = SpatialSoftmax(
                    input_shape=(pool_input_channels, 32, 32), 
                    num_kp=spatial_softmax_num_keypoints,
                    temperature=temperature
                )
                mlp_in_dim = spatial_softmax_num_keypoints * 2
            elif spatial_softmax_strategy == "dense":
                # For dense, we keep raw features to sample descriptors
                self.pool = SpatialSoftmaxWithFeatures(
                    input_shape=(self.dino_dim, 32, 32), 
                    num_kp=spatial_softmax_num_keypoints,
                    temperature=temperature
                )
                mlp_in_dim = spatial_softmax_num_keypoints * (2 + self.dino_dim)
        else:
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            mlp_in_dim = self.dino_dim

        # 5. POLICY HEAD
        self.fc = make_mlp(mlp_in_dim, [out_dim], last_act=True)

    def forward(self, image, return_features=False, eval_mode=False, return_heatmaps=False):
        # 1. Adapt Channels
        if self.adapter_conv is not None:
            x = self.adapter_conv(image)
        else:
            x = image

        # 2. Smart Crop
        H, W = x.shape[2], x.shape[3]
        h_mult = (H // self.patch_size) * self.patch_size
        w_mult = (W // self.patch_size) * self.patch_size
        
        if H != h_mult or W != w_mult:
            h_start = (H - h_mult) // 2
            w_start = (W - w_mult) // 2
            x = x[:, :, h_start:h_start+h_mult, w_start:w_start+w_mult]
        
        # 3. Backbone Forward 
        # FIX: Removed torch.no_grad()! 
        # Gradients must flow through backbone (even if frozen) to update adapter_conv.
        outputs = self.backbone(pixel_values=x)
        tokens = outputs.last_hidden_state
        
        # FIX: Dynamic Register Handling
        # Structure: [CLS, REG...REG, PATCHES...]
        # Skip CLS (1) + Registers (num_registers)
        start_idx = 1 + self.num_registers
        tokens = tokens[:, start_idx:, :]

        # Reshape: [B, N, C] -> [B, C, H, W]
        B, N, C = tokens.shape
        side = int(N ** 0.5)
        feature_map = tokens.reshape(B, side, side, C).permute(0, 3, 1, 2)

        # 4. Interpolate to Target Grid (32x32)
        feature_map = F.interpolate(feature_map, size=self.target_map_size, mode='bilinear', align_corners=False)

        # 5. Spatial Softmax & Head
        if isinstance(self.pool, SpatialSoftmax) or isinstance(self.pool, GaussianSpatialSoftmax):
            # If we have a decoder, use it to create heatmaps first
            if self.decoder is not None:
                pool_input = self.decoder(feature_map)
            else:
                pool_input = feature_map

            if return_heatmaps:
                out, heatmaps = self.pool(pool_input, eval_mode=eval_mode, return_heatmaps=True)
            else:
                out = self.pool(pool_input, eval_mode=eval_mode)
                
        elif isinstance(self.pool, SpatialSoftmaxWithFeatures):
            out, descriptors = self.pool(feature_map, eval_mode, return_descriptors=True)
            out = torch.cat([out, descriptors], dim=-1)
        else:
            out = self.pool(feature_map)

        out_flat = out.flatten(1)
        action = self.fc(out_flat)

        # Construct Return
        ret = [action]
        
        if return_features:
            ret.append(feature_map)
        
        if return_heatmaps:
            ret.append(out_flat)
            ret.append(heatmaps)

        if len(ret) == 1:
            return ret[0]
        return tuple(ret)
# Helper (Standard MLP builder)
def make_mlp(dim_in, dims, last_act=True):
    layers = []
    current_dim = dim_in
    for dim_out in dims:
        layers.append(nn.Linear(current_dim, dim_out))
        if last_act:
            layers.append(nn.ReLU()) 
        current_dim = dim_out
    return nn.Sequential(*layers)

