import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# --- 1. SPATIAL SOFTMAX (Standard) ---
class SpatialSoftmax(nn.Module):
    def __init__(self, input_shape, num_kp=None):
        super().__init__()
        assert len(input_shape) == 3
        self._in_c, self._in_h, self._in_w = input_shape
        self.latest_attention = None
        if num_kp is not None:
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c

        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h))
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

    def forward(self, features, eval_mode=False):
        if self.nets is not None:
            features = self.nets(features)
        B = features.shape[0]
        features = features.reshape(-1, self._in_h * self._in_w)
        attention = F.softmax(features, dim=-1)
        if eval_mode:
            self.latest_attention = attention.view(B, self._out_c, self._in_h, self._in_w).detach().cpu()
        expected_xy = attention @ self.pos_grid
        feature_keypoints = expected_xy.view(-1, self._out_c, 2)
        return feature_keypoints

def make_mlp(in_channels, mlp_channels, act_builder=nn.ReLU, last_act=True):
    c_in = in_channels
    module_list = []
    for idx, c_out in enumerate(mlp_channels):
        module_list.append(nn.Linear(c_in, c_out))
        if last_act or idx < len(mlp_channels) - 1:
            module_list.append(act_builder())
        c_in = c_out
    return nn.Sequential(*module_list)

# --- 2. PLAIN CONV (Fixed Resolution & Leak) ---
class BetterConv(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_dim=256,
        use_spatial_softmax=True,
        spatial_softmax_num_keypoints=32,
        last_act=True,
    ):
        super().__init__()
        self.out_dim = out_dim

        # ARCHITECTURE CHANGE: 
        # We removed the last 2 MaxPools.
        # Input: 128x128 -> Output: 32x32
        self.cnn = nn.Sequential(
            # Layer 1: 128 -> 64 (Stride 2)
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            
            # Layer 2: 64 -> 32 (Stride 2)
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            
            # Layer 3: 32 -> 32 (Stride 1 - Keep Resolution)
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            
            # Layer 4: 32 -> 32 (Stride 1 - Keep Resolution)
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            
            # Final 1x1 Conv
            nn.Conv2d(128, 128, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
        )

        # Spatial Softmax Input is now 32x32 (128 channels)
        if use_spatial_softmax:
            self.pool = SpatialSoftmax(input_shape=(128, 32, 32), num_kp=spatial_softmax_num_keypoints)
            self.fc = make_mlp(spatial_softmax_num_keypoints * 2, [out_dim], last_act=last_act)
        else:
            raise NotImplementedError("For this MVT, please use Spatial Softmax")

    def forward(self, image, return_features=False, eval_mode=False):
        # 1. Run Backbone
        feature_map = self.cnn(image) # Shape: (B, 128, 32, 32)
        
        # 2. Run Spatial Softmax (Policy Path)
        x = self.pool(feature_map, eval_mode)
        x = x.flatten(1)
        embedding = self.fc(x) # Shape: (B, 256)
        
        # 3. Return BOTH if requested
        if return_features:
            return embedding, feature_map
            
        return embedding

# --- 3. MASK DECODER (Matches 32x32 input) ---
class MaskDecoder(nn.Module):
    def __init__(self, in_channels, out_channels=1):
        super().__init__()
        # Input is 32x32. We need 2 Upsamples (2x each) to get 128x128.
        
        self.net = nn.Sequential(
            # Refine
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            
            # Upsample 1 (32 -> 64)
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            
            # Upsample 2 (64 -> 128)
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(),

            # Projection
            nn.Conv2d(16, out_channels, kernel_size=3, padding=1) 
        )

    def forward(self, x):
        return self.net(x)

# --- 4. THE TEST ---
if __name__ == "__main__":
    
    # Setup
    # Data
    rgb_input = torch.randn(256, 6, 128, 128) # Random noise for shape test
    in_channels = rgb_input.shape[1]
    model = BetterConv(in_channels=in_channels, use_spatial_softmax=True) # Output dim 256
    # NOTE: PlainConv outputs 128 channels in the feature map, so Decoder must accept 128
    dec = MaskDecoder(in_channels=128, out_channels=2) 
    
    model.eval()

    
    print("Running forward pass...")
    import time
    with torch.no_grad():
        time_start = time.time()
        # CRITICAL CHANGE: Get both outputs
        embedding, feature_map = model(rgb_input, return_features=True)
        
        # Pass features to decoder
        mask_pred = dec(feature_map)
        last_time = time.time() - time_start
        print(f"Input Shape:       {rgb_input.shape}")
        print(f"Feature Map Shape: {feature_map.shape}  <-- Goes to Decoder")
        print(f"Embedding Shape:   {embedding.shape}    <-- Goes to Diffusion")
        print(f"Mask Pred Shape:   {mask_pred.shape}    <-- Reconstructed Mask")
        
        assert mask_pred.shape == (256, 2, 128, 128), "Mask shape mismatch!"
        print(f"Success with time: {last_time:.4f} seconds!")