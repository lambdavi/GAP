import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
  
# --- 1a. VANILLA SPATIAL SOFTMAX ---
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
class SpatialSoftmaxWithFeatures(nn.Module):
    def __init__(self, input_shape, num_kp=None, temperature=1.0):
        super().__init__()
        self._in_c, self._in_h, self._in_w = input_shape
        self.latest_attention = None
        self.latest_stats = {}
        self.temperature = temperature

        if num_kp is not None:
            # projects input features (e.g. 64 channels) down to num_kp (e.g. 10 channels)
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c

        # Create coordinate grid
        # We use strict coordinate grid generation to match your original logic
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h))
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

    """def forward(self, features, eval_mode=False, return_descriptors=False):
        if self.nets is not None:
            # heatmap_logits is (B, num_kp, H, W)
            heatmap_logits = self.nets(features) 
        else:
            heatmap_logits = features

        B, K, H, W = heatmap_logits.shape

        # 2. Compute Spatial Softmax
        # Flatten spatial dims: (B, K, H*W)
        heatmap_flat = heatmap_logits.reshape(-1, H * W)
        attention = F.softmax(heatmap_flat, dim=-1)
        
        # Compute expected coordinates: (B*K, HW) @ (HW, 2) -> (B*K, 2)
        expected_xy = attention @ self.pos_grid
        feature_keypoints = expected_xy.view(B, K, 2)

        # 3. (Optional) Extract Visual Descriptors
        descriptors = None
        if return_descriptors:
            # We sample from the original 'features' input, not the 'heatmap_logits'
            # Grid needs to be (B, 1, K, 2) for grid_sample to treat it as a line of points
            grid = feature_keypoints.unsqueeze(1)
            
            # features: (B, C_in, H, W)
            # sampled:  (B, C_in, 1, K)
            sampled = F.grid_sample(
                features, 
                grid, 
                mode='bilinear', 
                padding_mode='border', 
                align_corners=True
            )
            # Reshape to (B, K, C_in)
            descriptors = sampled.squeeze(2).permute(0, 2, 1)

        # 4. (Optional) Eval Mode Statistics
        if eval_mode:
            # Store attention for visualization
            self.latest_attention = attention.view(B, K, H, W).detach().cpu()
            
            # --- Your original Variance/Covariance Logic ---
            # x_grid/y_grid: (1, 1, HW)
            x_grid = self.pos_grid[:, 0].view(1, 1, -1)
            y_grid = self.pos_grid[:, 1].view(1, 1, -1)
            
            # expected_x/y: (B, K, 1)
            expected_x = feature_keypoints[:, :, 0].unsqueeze(-1)
            expected_y = feature_keypoints[:, :, 1].unsqueeze(-1)
            
            diff_x = x_grid - expected_x
            diff_y = y_grid - expected_y
            
            # attention is (B*K, HW), reshape to (B, K, HW)
            attention_reshaped = attention.view(B, K, -1)
            
            var_x = torch.sum(attention_reshaped * (diff_x**2), dim=-1)
            var_y = torch.sum(attention_reshaped * (diff_y**2), dim=-1)
            cov_xy = torch.sum(attention_reshaped * (diff_x * diff_y), dim=-1)
            
            self.latest_stats = {
                'expected_xy': feature_keypoints.detach().cpu(),
                'var_x': var_x.detach().cpu(),
                'var_y': var_y.detach().cpu(),
                'cov_xy': cov_xy.detach().cpu()
            }

        if return_descriptors:
            return feature_keypoints, descriptors
            
        return feature_keypoints
    """
    def forward(self, features, eval_mode=False,return_descriptors=False):
        """
        features: (B, C, H, W)
        """
        B, C, H, W = features.shape

        # 1. Get Heatmaps
        if self.nets is not None:
            # (B, K, H, W)
            heatmap_logits = self.nets(features) 
        else:
            heatmap_logits = features

        # 2. Compute Spatial Softmax
        # Flatten: (B, K, H*W)
        B, K, H, W = heatmap_logits.shape
        heatmap_flat = heatmap_logits.reshape(B, K, -1)
        
        # Apply Temperature to sharpen/soften attention
        attention = F.softmax(heatmap_flat / self.temperature, dim=-1)

        # 3. Get Coordinates (Expected Value)
        # (B, K, HW) @ (HW, 2) -> (B, K, 2)
        expected_xy = torch.bmm(attention, self.pos_grid.expand(B, -1, -1))
        
        feature_keypoints = expected_xy

        # 4. Extract Visual Descriptors via WEIGHTED SUM (The Fix)
        descriptors = None
        if return_descriptors:
            # Reshape features to (B, C, HW)
            features_flat = features.reshape(B, C, -1)
            
            # Weighted Sum:
            # Attention: (B, K, HW)
            # Features:  (B, C, HW)
            # Result:    (B, K, C)
            # We want to weight the features by the attention map of each keypoint
            
            # Equation: desc[b, k, c] = sum_hw (attention[b, k, hw] * features[b, c, hw])
            descriptors = torch.einsum('bkn,bcn->bkc', attention, features_flat)

        if eval_mode:
            # Store attention for visualization
            self.latest_attention = attention.view(B, K, H, W).detach().cpu()
            
            # --- Your original Variance/Covariance Logic ---
            # x_grid/y_grid: (1, 1, HW)
            x_grid = self.pos_grid[:, 0].view(1, 1, -1)
            y_grid = self.pos_grid[:, 1].view(1, 1, -1)
            
            # expected_x/y: (B, K, 1)
            expected_x = feature_keypoints[:, :, 0].unsqueeze(-1)
            expected_y = feature_keypoints[:, :, 1].unsqueeze(-1)
            
            diff_x = x_grid - expected_x
            diff_y = y_grid - expected_y
            
            # attention is (B*K, HW), reshape to (B, K, HW)
            attention_reshaped = attention.view(B, K, -1)
            
            var_x = torch.sum(attention_reshaped * (diff_x**2), dim=-1)
            var_y = torch.sum(attention_reshaped * (diff_y**2), dim=-1)
            cov_xy = torch.sum(attention_reshaped * (diff_x * diff_y), dim=-1)
            
            self.latest_stats = {
                'expected_xy': feature_keypoints.detach().cpu(),
                'var_x': var_x.detach().cpu(),
                'var_y': var_y.detach().cpu(),
                'cov_xy': cov_xy.detach().cpu()
            }

        if return_descriptors:
            return feature_keypoints, descriptors
            
        return feature_keypoints
# --- 1b. GAUSSIAN SPATIAL SOFTMAX (Updated to match signature) ---
class GaussianSpatialSoftmax(nn.Module):
    def __init__(self, input_shape, num_kp=None, temperature=1.0):
        super().__init__()
        self._in_c, self._in_h, self._in_w = input_shape
        self.temperature = temperature
        self.latest_attention = None
        # 1. Projection Layer (matches your Vanilla implementation)
        if num_kp is not None:
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c

        # 2. Fixed coordinate grids [-1, 1]
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1, 1, self._in_h),
            torch.linspace(-1, 1, self._in_w),
            indexing='ij'
        )
        self.register_buffer('pos_x', pos_x.reshape(1, self._in_h * self._in_w))
        self.register_buffer('pos_y', pos_y.reshape(1, self._in_h * self._in_w))

    def forward(self, x, eval_mode=False, return_heatmaps=False):
        # 1. Project channels if needed (128 -> 32)
        if self.nets is not None:
            x = self.nets(x)

        b, c, h, w = x.shape
        flat_x = x.view(b, c, -1)
        
        # 2. Calculate Presence (Occlusion)
        presence = torch.sigmoid(torch.max(flat_x, dim=-1, keepdim=True)[0])
        
        # 3. Softmax Probability
        softmax_attention = F.softmax(flat_x / self.temperature, dim=-1)
        
        # 4. Mean (Expected Position)
        expected_x = torch.sum(self.pos_x * softmax_attention, dim=-1, keepdim=True)
        expected_y = torch.sum(self.pos_y * softmax_attention, dim=-1, keepdim=True)
        
        # 5. Variance (Spread/Size)
        # We need diffs for variance and covariance
        diff_x = self.pos_x - expected_x
        diff_y = self.pos_y - expected_y
        
        variance_x = torch.sum(softmax_attention * (diff_x)**2, dim=-1, keepdim=True)
        variance_y = torch.sum(softmax_attention * (diff_y)**2, dim=-1, keepdim=True)
        
        if eval_mode:
            # 3.b Store attention map if needed
            self.latest_attention = softmax_attention.view(b, c, h, w).detach().cpu()
            
            # Calculate Covariance for visualization
            cov_xy = torch.sum(softmax_attention * (diff_x * diff_y), dim=-1, keepdim=True)
            
            self.latest_stats = {
                'expected_xy': torch.cat([expected_x, expected_y], dim=-1).detach().cpu(),
                'var_x': variance_x.squeeze(-1).detach().cpu(),
                'var_y': variance_y.squeeze(-1).detach().cpu(),
                'cov_xy': cov_xy.squeeze(-1).detach().cpu()
            }
        
        sigma_x = torch.sqrt(torch.clamp(variance_x, min=1e-6))
        sigma_y = torch.sqrt(torch.clamp(variance_y, min=1e-6))
        
        # 6. Concatenate: [Batch, Channels, 5] -> (x, y, sx, sy, p)
        output = torch.cat([expected_x, expected_y, sigma_x, sigma_y, presence], dim=-1)
        if return_heatmaps:
        # softmax_attention is (B, C, H*W) inside this function usually?
        # Wait, in your code above:
        # flat_x = x.view(b, c, -1)
        # softmax_attention = F.softmax(flat_x / self.temperature, dim=-1)
        # So we simply reshape it back to (B, C, H, W)
            return output, softmax_attention.view(b, c, h, w) 
        return output # Shape: (B, C, 5)
