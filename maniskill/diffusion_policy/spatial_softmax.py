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


class SpatialSoftmaxWithVisibility(SpatialSoftmax):
    def __init__(self, input_shape, num_kp=None, temperature=1.0):
        # Initialize the parent vanilla class (sets up the pos_grid)
        super().__init__(input_shape, num_kp, temperature)
        
        # Build the Visibility Head
        # It looks at the strongest activation for each of the K keypoints
        # and outputs a scalar between 0 and 1
        self.vis_head = nn.Sequential(
            nn.AdaptiveMaxPool2d((1, 1)), # Extract the peak activation per channel
            nn.Flatten(),
            nn.Linear(self._out_c, self._out_c), # Allow keypoints to cross-talk (e.g. gripper suppresses block)
            nn.Sigmoid() # Bound exactly between 0 (occluded) and 1 (visible)
        )

    def forward(self, features, eval_mode=False, return_heatmaps=False):
        if self.nets is not None:
            features = self.nets(features)
            
        B, C, H, W = features.shape
        
        # --- 1. The Geometry Stream (Vanilla Softmax) ---
        features_flat = features.reshape(-1, H * W)
        attention = F.softmax(features_flat / self.temperature, dim=-1)
        expected_xy = attention @ self.pos_grid
        feature_keypoints = expected_xy.view(B, C, 2) # Shape: [B, K, 2]
        
        # --- 2. The Visibility Stream ---
        # We pass the unnormalized features into the visibility head
        visibility = self.vis_head(features) # Shape: [B, K]
        visibility = visibility.unsqueeze(-1) # Shape: [B, K, 1]
        
        # --- 3. The 3D Token ---
        # Concatenate into [u, v, V]
        out_tokens = torch.cat([feature_keypoints, visibility], dim=-1) # Shape: [B, K, 3]
        
        if eval_mode:
            # Keep your standard eval stats logic, but only on the (x, y) portion
            self.latest_attention = attention.view(B, C, H, W).detach().cpu()
            self.latest_stats = {
                'expected_xy': feature_keypoints.detach().cpu(),
                'visibility': visibility.squeeze(-1).detach().cpu(),
            }

        if return_heatmaps:
            return out_tokens, attention.view(B, C, H, W)
            
        return out_tokens


class SpatialSoftmaxWithSegmentation(SpatialSoftmax):
    def __init__(self, input_shape, num_kp=None, temperature=1.0, segmentation_num_classes=2):
        super().__init__(input_shape, num_kp, temperature)
        self.segmentation_num_classes = segmentation_num_classes

    def forward(self, features, segmentation_map, eval_mode=False, return_heatmaps=False):
        if self.nets is not None:
            features = self.nets(features)

        if segmentation_map.dim() == 3:
            segmentation_map = segmentation_map.unsqueeze(1)
        if segmentation_map.shape[1] != 1:
            raise ValueError("SpatialSoftmaxWithSegmentation expects a single-channel segmentation map.")

        B, C, H, W = features.shape
        features = features.reshape(B, C, -1)
        attention = F.softmax(features / self.temperature, dim=-1)

        expected_xy = torch.bmm(attention, self.pos_grid.expand(B, -1, -1))
        segmentation_values = F.grid_sample(
            segmentation_map.float(),
            expected_xy.unsqueeze(2),
            mode="nearest",
            padding_mode="border",
            align_corners=True,
        ).squeeze(1).squeeze(-1)

        segmentation_values = segmentation_values.long().clamp(min=0, max=self.segmentation_num_classes - 1)
        segmentation_one_hot = F.one_hot(segmentation_values, num_classes=self.segmentation_num_classes).float()
        # Print debug at random intervals to verify shapes and values
        if torch.rand(1).item() < 0.01:  # 1% chance to print
            print(f"Expected XY Shape: {expected_xy.shape}, Segmentation One-Hot Shape: {segmentation_one_hot.shape}")
            print(f"Expected XY Sample: {expected_xy[0, 0]}, Segmentation One-Hot Sample: {segmentation_one_hot[0, 0]}")
        
        out_tokens = torch.cat([expected_xy, segmentation_one_hot], dim=-1)

        if eval_mode:
            self.latest_attention = attention.view(B, C, H, W).detach().cpu()
            self.latest_stats = {
                'expected_xy': expected_xy.detach().cpu(),
                'segmentation_one_hot': segmentation_one_hot.detach().cpu(),
            }

        if return_heatmaps:
            return out_tokens, attention.view(B, C, H, W), expected_xy

        return out_tokens


class SpatialSoftmaxWithSegmentationV2(SpatialSoftmax):
    def __init__(self, input_shape, num_kp=None, temperature=1.0, segmentation_num_classes=2):
        super().__init__(input_shape, num_kp, temperature)
        self.segmentation_num_classes = segmentation_num_classes

    def forward(self, features, segmentation_map, eval_mode=False, return_heatmaps=False):
        if self.nets is not None:
            features = self.nets(features)

        if segmentation_map.dim() == 3:
            segmentation_map = segmentation_map.unsqueeze(1)
        if segmentation_map.shape[1] != 1:
            raise ValueError("SpatialSoftmaxWithSegmentation expects a single-channel segmentation map.")

        B, C, H, W = features.shape
        features = features.reshape(B, C, -1)
        attention = F.softmax(features / self.temperature, dim=-1)

        expected_xy = torch.bmm(attention, self.pos_grid.expand(B, -1, -1))
        

        # 1. Ensure segmentation map is flat integer IDs: (B, H, W)
        if segmentation_map.dim() == 4:
            segmentation_map = segmentation_map.squeeze(1)
            
        # 2. One-Hot Encode the ENTIRE map first!
        # Shape becomes: (B, H, W, Num_Classes)
        seg_values = segmentation_map.long().clamp(min=0, max=self.segmentation_num_classes - 1)
        full_one_hot_map = F.one_hot(seg_values, num_classes=self.segmentation_num_classes).float()
        
        # 3. Rearrange for CNN channel format: (B, Num_Classes, H, W)
        full_one_hot_map = full_one_hot_map.permute(0, 3, 1, 2)
        
        # 4. Differentiable Grid Sample
        # We sample the 21 one-hot channels using BILINEAR mode
        sampled_one_hot = F.grid_sample(
            full_one_hot_map,
            expected_xy.unsqueeze(1), # <--- CHANGED TO 1: Shape becomes (B, 1, K, 2)
            mode="bilinear", 
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(2).transpose(1, 2) # Squeeze the '1' -> (B, Num_Classes, K) -> Transpose -> (B, K, Num_Classes)
        out_tokens = torch.cat([expected_xy, sampled_one_hot], dim=-1)
        if eval_mode:
            self.latest_attention = attention.view(B, C, H, W).detach().cpu()
            self.latest_stats = {
                'expected_xy': expected_xy.detach().cpu(),
                'segmentation_one_hot': sampled_one_hot.detach().cpu(),
            }

        if return_heatmaps:
            return out_tokens, attention.view(B, C, H, W), expected_xy

        return out_tokens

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



    
class TopologicalSpatialSoftmax(nn.Module):
    def __init__(self, input_shape, num_kp=None, temperature=1.0, pool_input_channels=768, latent_dim=64):
        super().__init__()
        self._in_c, self._in_h, self._in_w = input_shape
        self.temperature = temperature
        self.latest_attention = None

        # If you are using the dual-input (passing spatial_features from the policy decoder), 
        # you can pass num_kp=None to disable this. Otherwise, it acts as a fallback.
        if num_kp is not None:
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c

        # Create coordinate grid [-1, 1]
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h))
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

        # 1. The input dimension for a SINGLE token: 2 (coords) + 768 (DINO/VFM channels)
        raw_token_dim = 2 + pool_input_channels 
        
        # 2. Squeeze the token down to latent_dim (e.g., 64) 
        self.token_compressor = nn.Linear(raw_token_dim, latent_dim)
        
        # 3. The 1-Layer Relational Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, 
            nhead=4, 
            dim_feedforward=latent_dim * 2, 
            batch_first=True,
            dropout=0.1
        )
        self.relational_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
                

    def forward(self, semantic_features, spatial_features=None, eval_mode=False, return_heatmaps=False):        
        """
        spatial_features: (B, K, 32, 32) -> Used to find the (x,y) skeleton (Optional)
        semantic_features: (B, 768, 32, 32) -> Used for F.grid_sample extraction
        """
        # Fallback if spatial_features are not explicitly provided
        if spatial_features is None:
            if self.nets is not None:
                spatial_features = self.nets(semantic_features)
            else:
                spatial_features = semantic_features

        B, K, H, W = spatial_features.shape
        
        # --- BRANCH A: Find the Spatial Skeleton ---
        # Flatten and apply softmax
        features_flat = spatial_features.reshape(-1, H * W)
        attention = F.softmax(features_flat / self.temperature, dim=-1)
        
        # Expected (x, y) coordinates
        expected_xy = attention @ self.pos_grid
        feature_keypoints = expected_xy.view(B, K, 2)  # (B, K, 2)
        
        # --- BRANCH B: Extract the Semantic Meat ---
        sample_grid = feature_keypoints.view(B, K, 1, 2)
        
        sampled_features = F.grid_sample(
            semantic_features, 
            sample_grid, 
            mode='bilinear', 
            align_corners=False
        )
        
        semantic_embeddings = sampled_features.squeeze(-1).transpose(1, 2)
        
        # --- MERGE: The Topological Token ---
        topological_tokens = torch.cat([feature_keypoints, semantic_embeddings], dim=-1)

        # --- MISSING LOGIC ADDED HERE: Relational Compression ---
        compressed_tokens = self.token_compressor(topological_tokens)        # (B, K, 64)
        relational_tokens = self.relational_transformer(compressed_tokens)   # (B, K, 64)

        if eval_mode:
            self.latest_attention = attention.view(B, K, H, W).detach().cpu()
            
        if return_heatmaps:
            # We return relational_tokens to the policy, but we MUST return feature_keypoints 
            # so your GAP Loss has pure (x,y) values during pre-training!
            return relational_tokens, attention.view(B, K, H, W), feature_keypoints   
            
        return relational_tokens

class AFATopologicalSpatialSoftmax(nn.Module):
    """
    The Ultimate VLA Pooler: Combines Attentive Feature Aggregation (Cross-Attention)
    with Relational Topological Semantics. Completely eliminates grid_sample.
    """
    def __init__(self, in_features, num_kp=32, temperature=1.0, latent_dim=128, target_map_size=(32, 32)):
        super().__init__()
        self.in_features = in_features
        self.num_kp = num_kp
        self.temperature = temperature
        self.target_map_size = target_map_size
        self.latest_attention = None

        # 1. AFA Cross-Attention Components
        # Learned latent queries to search for objects/parts
        self.latent = nn.Parameter(torch.zeros(1, num_kp, in_features))
        nn.init.normal_(self.latent, std=in_features**-0.5)

        self.q = nn.Linear(in_features, in_features, bias=True)
        self.k = nn.Linear(in_features, in_features, bias=True)
        self.v = nn.Linear(in_features, in_features, bias=True)
        
        self.q_norm = nn.LayerNorm(in_features)
        self.k_norm = nn.LayerNorm(in_features)
        self.scale = in_features ** -0.5

        # 2. Spatial Grid Setup for Expected Value (WHERE)
        h, w = target_map_size
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, w), np.linspace(-1.0, 1.0, h))
        pos_x = torch.from_numpy(pos_x.reshape(h * w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(h * w, 1)).float()
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

        # 3. Topological/Relational Components (WHAT)
        self.coord_encoder = nn.Linear(2, latent_dim)
        self.semantic_encoder = nn.Linear(in_features, latent_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, 
            nhead=4, 
            dim_feedforward=latent_dim * 2, 
            batch_first=True,
            norm_first=True,
            dropout=0.1
        )
        self.relational_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, features, eval_mode=False, return_heatmaps=False):
        """
        features: [B, C, H, W] from the Vision Foundation Model
        """
        B, C, H, W = features.shape

        # 1. Flatten spatial dimensions for Attention: [B, H*W, C]
        x_flat = features.flatten(2).transpose(1, 2)
        q_latent = self.latent.expand(B, -1, -1)

        # 2. Cross-Attention Projections
        q = self.q_norm(self.q(q_latent)) # [B, K, C]
        k = self.k_norm(self.k(x_flat))   # [B, H*W, C]
        v = self.v(x_flat)                # [B, H*W, C]

        # 3. Generate Spatial Heatmaps
        attn_logits = (q @ k.transpose(-2, -1)) * self.scale # [B, K, H*W]
        attention = F.softmax(attn_logits / self.temperature, dim=-1) # [B, K, H*W]

        # --- EXTRACT GEOMETRY (WHERE) ---
        # [B, K, H*W] @ [H*W, 2] -> [B, K, 2]
        feature_keypoints = attention @ self.pos_grid

        # --- EXTRACT SEMANTICS (WHAT) ---
        # Pure native attention! No grid_sample needed.
        # [B, K, H*W] @ [B, H*W, C] -> [B, K, C]
        semantic_tokens = attention @ v

        # --- TOPOLOGICAL FUSION ---
        # Project geometry and semantics to the same latent space and ADD them
        encoded_coords = self.coord_encoder(feature_keypoints)
        encoded_semantics = self.semantic_encoder(semantic_tokens)
        fused_tokens = encoded_coords + encoded_semantics # [B, K, latent_dim]

        # Let the keypoints communicate to build object representations
        relational_tokens = self.relational_transformer(fused_tokens) # [B, K, latent_dim]

        if eval_mode:
            self.latest_attention = attention.view(B, self.num_kp, H, W).detach().cpu()

        if return_heatmaps:
            return feature_keypoints, relational_tokens, attention.view(B, self.num_kp, H, W)
        
        return feature_keypoints, relational_tokens
    
class AFAObjectTokenizer(nn.Module):
    """
    A streamlined AFA Pooler. It uses Cross-Attention to discover objects,
    extracts their 2D geometry and DINO semantics, and explicitly fuses them
    WITHOUT an internal Transformer, leaving relational reasoning to the Global Scene.

    Spatial softmax strategy string: ``"afa_object"`` (see ``SPATIAL_SOFTMAX_STRATEGY_CLASSES``).
    """
    def __init__(self, in_features, num_kp=32, temperature=1.0, latent_dim=128, target_map_size=(32, 32)):
        super().__init__()
        self.in_features = in_features
        self.num_kp = num_kp
        self.temperature = temperature
        self.target_map_size = target_map_size
        self.latest_attention = None

        # 1. AFA Cross-Attention Components (The "Eyes")
        self.latent = nn.Parameter(torch.zeros(1, num_kp, in_features))
        nn.init.normal_(self.latent, std=in_features**-0.5)

        self.q = nn.Linear(in_features, in_features, bias=True)
        self.k = nn.Linear(in_features, in_features, bias=True)
        self.v = nn.Linear(in_features, in_features, bias=True)
        
        self.q_norm = nn.LayerNorm(in_features)
        self.k_norm = nn.LayerNorm(in_features)
        self.scale = in_features ** -0.5

        # 2. Spatial Grid Setup for Expected Value (WHERE)
        h, w = target_map_size
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, w), np.linspace(-1.0, 1.0, h))
        pos_x = torch.from_numpy(pos_x.reshape(h * w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(h * w, 1)).float()
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

        # 3. Simple Fusion Layer (The "Optic Nerve")
        # Combines the (x,y) coords and the DINO features into one clean token
        self.token_fusion = nn.Sequential(
            nn.Linear(in_features + 2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim)
        )

    def forward(self, features, eval_mode=False, return_heatmaps=False):
        B, C, H, W = features.shape

        # 1. Flatten spatial dimensions for Attention
        x_flat = features.flatten(2).transpose(1, 2) # [B, H*W, C]
        q_latent = self.latent.expand(B, -1, -1)     # [B, K, C]

        # 2. Cross-Attention Projections
        q = self.q_norm(self.q(q_latent)) 
        k = self.k_norm(self.k(x_flat))   
        v = self.v(x_flat)                

        # 3. Generate Spatial Heatmaps
        attn_logits = (q @ k.transpose(-2, -1)) * self.scale
        attention = F.softmax(attn_logits / self.temperature, dim=-1) # [B, K, H*W]

        # --- EXTRACT GEOMETRY (WHERE) ---
        feature_keypoints = attention @ self.pos_grid # [B, K, 2]

        # --- EXTRACT SEMANTICS (WHAT) ---
        semantic_tokens = attention @ v               # [B, K, C]

        # --- SIMPLE FUSION ---
        # Concatenate [x, y, f_dino] and project to latent_dim
        raw_tokens = torch.cat([feature_keypoints, semantic_tokens], dim=-1) # [B, K, C + 2]
        out_tokens = self.token_fusion(raw_tokens)                           # [B, K, latent_dim]

        if eval_mode:
            self.latest_attention = attention.view(B, self.num_kp, H, W).detach().cpu()

        if return_heatmaps:
            return feature_keypoints, out_tokens, attention.view(B, self.num_kp, H, W)
        
        return feature_keypoints, out_tokens

class AFAObjectTokenizerV2(nn.Module):
    """
    A streamlined AFA Pooler. It uses Cross-Attention to discover objects,
    extracts their 2D geometry and DINO semantics, and explicitly fuses them
    WITH an internal Transformer, leaving relational reasoning to the Global Scene.

    Spatial softmax strategy string: ``"afa_object_v2"`` (see ``SPATIAL_SOFTMAX_STRATEGY_CLASSES``).
    """
    def __init__(
        self,
        in_features,
        num_kp=32,
        temperature=1.0,
        latent_dim=128,
        target_map_size=(32, 32),
        top_k_ratio=1.0,
        use_2d_positional_priors=False,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_kp = num_kp
        self.temperature = temperature
        self.target_map_size = target_map_size
        self.latest_attention = None
        self.top_k_ratio = top_k_ratio
        self.use_2d_positional_priors = use_2d_positional_priors

        # 1. AFA Cross-Attention Components (The "Eyes")
        self.latent = nn.Parameter(torch.zeros(1, num_kp, in_features))
        nn.init.normal_(self.latent, std=in_features**-0.5)

        self.q = nn.Linear(in_features, in_features, bias=True)
        self.k = nn.Linear(in_features, in_features, bias=True)
        self.v = nn.Linear(in_features, in_features, bias=True)
        
        self.q_norm = nn.LayerNorm(in_features)
        self.k_norm = nn.LayerNorm(in_features)
        self.scale = in_features ** -0.5

        self.register_buffer("pos_grid", self._build_pos_grid(*target_map_size))

        # 3. Simple Fusion Layer (The "Optic Nerve")
        # Combines the (x,y) coords and the DINO features into one clean token
        self.coord_encoder = nn.Sequential(
            nn.Linear(2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim)
        )
        
        # 2. Compress the heavy DINO semantics
        self.semantic_encoder = nn.Sequential(
            nn.Linear(in_features, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim)
        )
        
        if self.use_2d_positional_priors:
            target_h, target_w = target_map_size
            self.img_pos_embed = nn.Parameter(torch.zeros(1, in_features, target_h, target_w))
            nn.init.trunc_normal_(self.img_pos_embed, std=0.02)
            self.register_buffer("query_coords", self._build_query_coords(num_kp))
            self.query_pos_proj = nn.Sequential(
                nn.Linear(2, in_features),
                nn.ReLU(),
                nn.Linear(in_features, in_features),
            )
        else:
            self.img_pos_embed = None
            self.register_buffer("query_coords", torch.empty(0, 2))
            self.query_pos_proj = None

    @staticmethod
    def _build_pos_grid(h, w):
        ys = torch.linspace(-1.0, 1.0, h)
        xs = torch.linspace(-1.0, 1.0, w)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)

    @staticmethod
    def _build_query_coords(num_kp):
        side = int(torch.ceil(torch.sqrt(torch.tensor(float(num_kp)))).item())
        ys = torch.linspace(-1.0, 1.0, side)
        xs = torch.linspace(-1.0, 1.0, side)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)
        return coords[:num_kp]

    def forward(self, features, eval_mode=False, return_heatmaps=False):
        if features.shape[2:] != self.target_map_size:
            features = F.interpolate(features, size=self.target_map_size, mode="bilinear", align_corners=False)

        B, _, H, W = features.shape
        v_flat = features.flatten(2).transpose(1, 2)  # [B, H*W, C]
        q_latent = self.latent.expand(B, -1, -1)      # [B, K, C]
        if self.use_2d_positional_priors:
            img_pos_embed = self.img_pos_embed
            if img_pos_embed.shape[-2:] != (H, W):
                img_pos_embed = F.interpolate(img_pos_embed, size=(H, W), mode="bilinear", align_corners=False)
            k_input = features + img_pos_embed
            k_flat = k_input.flatten(2).transpose(1, 2)
            query_pos = self.query_pos_proj(self.query_coords).unsqueeze(0).expand(B, -1, -1)
            q_latent = q_latent + query_pos
        else:
            k_flat = v_flat

        # 2. Cross-Attention Projections
        q = self.q_norm(self.q(q_latent))
        k = self.k_norm(self.k(k_flat))
        v = self.v(v_flat)

        # 3. Generate Spatial Heatmaps
        attn_logits = (q @ k.transpose(-2, -1)) * self.scale
        if self.top_k_ratio < 1.0:
            k_val = max(1, int(H * W * self.top_k_ratio))
            kth_vals, _ = torch.topk(attn_logits, k=k_val, dim=-1)
            thresholds = kth_vals[..., -1:]
            attn_logits = attn_logits.masked_fill(attn_logits < thresholds, float("-inf"))
        attention = F.softmax(attn_logits / self.temperature, dim=-1) # [B, K, H*W]

        # --- EXTRACT GEOMETRY (WHERE) ---
        pos_grid = self.pos_grid.to(features.device)
        if pos_grid.shape[0] != H * W:
            pos_grid = self._build_pos_grid(H, W).to(features.device)
        feature_keypoints = attention @ pos_grid # [B, K, 2]

        # --- EXTRACT SEMANTICS (WHAT) ---
        semantic_tokens = attention @ v               # [B, K, C]

        # --- TOPOLOGICAL FUSION ---
        # Project geometry and semantics to the same latent space and ADD them
        encoded_coords = self.coord_encoder(feature_keypoints)
        encoded_semantics = self.semantic_encoder(semantic_tokens)
        fused_tokens = encoded_coords + encoded_semantics # [B, K, latent_dim]

        # Return object tokens directly (no final MLP) to reduce memorization.
        out_tokens = fused_tokens

        if eval_mode:
            self.latest_attention = attention.view(B, self.num_kp, H, W).detach().cpu()

        if return_heatmaps:
            return feature_keypoints, out_tokens, attention.view(B, self.num_kp, H, W)
        
        return feature_keypoints, out_tokens


class AFAObjectTokenizerV2Simple(AFAObjectTokenizerV2):
    """Same bottleneck as :class:`AFAObjectTokenizerV2`; used by masked DINO feature MAE pretraining."""

    pass


class AFADustbinObjectTokenizerV2(nn.Module):
    """
    AFAObjectTokenizerV2 with softmax dustbin routing for occlusion handling.

    Spatial softmax strategy string: ``"afa_db_object_v2"``.
    """
    def __init__(self, in_features, num_kp=32, temperature=1.0, latent_dim=128, target_map_size=(32, 32)):
        super().__init__()
        self.in_features = in_features
        self.num_kp = num_kp
        self.temperature = temperature
        self.target_map_size = target_map_size
        self.latest_attention = None

        self.latent = nn.Parameter(torch.zeros(1, num_kp, in_features))
        nn.init.normal_(self.latent, std=in_features**-0.5)

        self.q = nn.Linear(in_features, in_features, bias=True)
        self.k = nn.Linear(in_features, in_features, bias=True)
        self.v = nn.Linear(in_features, in_features, bias=True)

        self.q_norm = nn.LayerNorm(in_features)
        self.k_norm = nn.LayerNorm(in_features)
        self.scale = in_features ** -0.5

        # Learnable per-keypoint occlusion threshold in softmax space.
        self.dustbin_logit = nn.Parameter(torch.zeros(1, num_kp, 1))

        h, w = target_map_size
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, w), np.linspace(-1.0, 1.0, h))
        pos_x = torch.from_numpy(pos_x.reshape(h * w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(h * w, 1)).float()
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

        self.coord_encoder = nn.Sequential(
            nn.Linear(2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim)
        )

        self.semantic_encoder = nn.Sequential(
            nn.Linear(in_features, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim)
        )

        self.final_mix = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim)
        )

    def forward(self, features, eval_mode=False, return_heatmaps=False):
        B, C, H, W = features.shape

        x_flat = features.flatten(2).transpose(1, 2)  # [B, H*W, C]
        q_latent = self.latent.expand(B, -1, -1)      # [B, K, C]

        q = self.q_norm(self.q(q_latent))
        k = self.k_norm(self.k(x_flat))
        v = self.v(x_flat)

        attn_logits = (q @ k.transpose(-2, -1)) * self.scale  # [B, K, H*W]

        dustbin = self.dustbin_logit.expand(B, -1, -1)        # [B, K, 1]
        attn_logits_full = torch.cat([attn_logits, dustbin], dim=-1)
        attention_full = F.softmax(attn_logits_full / self.temperature, dim=-1)

        attention_spatial = attention_full[..., :-1]          # [B, K, H*W]
        p_dustbin = attention_full[..., -1:]                  # [B, K, 1]
        visibility = 1.0 - p_dustbin
        attention_spatial_norm = attention_spatial / (visibility + 1e-6)

        feature_keypoints = attention_spatial_norm @ self.pos_grid
        semantic_tokens = (attention_spatial_norm @ v) * visibility

        encoded_coords = self.coord_encoder(feature_keypoints)
        encoded_semantics = self.semantic_encoder(semantic_tokens)
        fused_tokens = encoded_coords + encoded_semantics
        out_tokens = self.final_mix(fused_tokens)

        if eval_mode:
            self.latest_attention = attention_spatial.view(B, self.num_kp, H, W).detach().cpu()

        if return_heatmaps:
            return feature_keypoints, out_tokens, attention_spatial.view(B, self.num_kp, H, W)

        return feature_keypoints, out_tokens

class AFADustbinObjectTokenizer(nn.Module):
    """
    The AFA Pooler with a 'Softmax Dustbin' for occlusion handling.
    It uses a learnable logit to catch attention mass when an object disappears,
    preventing spatial twitching and semantic jumps by explicitly gating the output.

    Spatial softmax strategy string: ``"afa_db_object"``
    """
    def __init__(self, in_features, num_kp=32, temperature=1.0, latent_dim=128, target_map_size=(32, 32)):
        super().__init__()
        self.in_features = in_features
        self.num_kp = num_kp
        self.temperature = temperature
        self.target_map_size = target_map_size
        self.latest_attention = None

        # 1. AFA Cross-Attention Components
        self.latent = nn.Parameter(torch.zeros(1, num_kp, in_features))
        nn.init.normal_(self.latent, std=in_features**-0.5)

        self.q = nn.Linear(in_features, in_features, bias=True)
        self.k = nn.Linear(in_features, in_features, bias=True)
        self.v = nn.Linear(in_features, in_features, bias=True)
        
        self.q_norm = nn.LayerNorm(in_features)
        self.k_norm = nn.LayerNorm(in_features)
        self.scale = in_features ** -0.5

        # --- THE DUSTBIN LOGIT ---
        # A single learnable scalar per keypoint that acts as the occlusion threshold
        self.dustbin_logit = nn.Parameter(torch.zeros(1, num_kp, 1))

        # 2. Spatial Grid Setup 
        h, w = target_map_size
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, w), np.linspace(-1.0, 1.0, h))
        pos_x = torch.from_numpy(pos_x.reshape(h * w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(h * w, 1)).float()
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

        # 3. Enhanced Fusion Layer
        # Now takes in_features (semantics) + 2 (geometry) + 1 (visibility)
        self.token_fusion = nn.Sequential(
            nn.Linear(in_features + 3, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim)
        )

    def forward(self, features, eval_mode=False, return_heatmaps=False):
        """
        Same contract as :meth:`AFAObjectTokenizer.forward`: return
        ``(feature_keypoints, out_tokens)``, or with heatmaps add
        ``attention_maps`` as a third tensor.
        """
        B, C, H, W = features.shape

        # 1. Flatten spatial dimensions
        x_flat = features.flatten(2).transpose(1, 2) # [B, H*W, C]
        q_latent = self.latent.expand(B, -1, -1)     # [B, K, C]

        # 2. Cross-Attention Projections
        q = self.q_norm(self.q(q_latent)) 
        k = self.k_norm(self.k(x_flat))   
        v_feat = self.v(x_flat)

        # 3. Compute Raw Logits
        attn_logits = (q @ k.transpose(-2, -1)) * self.scale # [B, K, H*W]

        # --- DUSTBIN ROUTING ---
        dustbin = self.dustbin_logit.expand(B, -1, -1) # [B, K, 1]
        attn_logits_full = torch.cat([attn_logits, dustbin], dim=-1) # [B, K, H*W + 1]
        attention_full = F.softmax(attn_logits_full / self.temperature, dim=-1)

        attention_spatial = attention_full[..., :-1] # [B, K, H*W]
        p_dustbin = attention_full[..., -1:]         # [B, K, 1]
        visibility = 1.0 - p_dustbin # [B, K, 1]
        attention_spatial_norm = attention_spatial / (visibility + 1e-6)

        feature_keypoints = attention_spatial_norm @ self.pos_grid # [B, K, 2]
        semantic_tokens = (attention_spatial_norm @ v_feat) * visibility # [B, K, C]

        raw_tokens = torch.cat([feature_keypoints, visibility, semantic_tokens], dim=-1) # [B, K, C + 3]
        out_tokens = self.token_fusion(raw_tokens) # [B, K, latent_dim]

        if eval_mode:
            self.latest_attention = attention_spatial.view(B, self.num_kp, H, W).detach().cpu()

        if return_heatmaps:
            return feature_keypoints, out_tokens, attention_spatial.view(B, self.num_kp, H, W)

        return feature_keypoints, out_tokens


class AFADustbinSpatialSoftmax(nn.Module):
    """
    AFA decoder-style cross-attention (learned queries × DINO keys) → per-keypoint
    spatial logits, plus a softmax dustbin for occlusion. Expectation over the grid
    yields (x, y); visibility is ``1 - p_dustbin``. No ``v`` projection and no
    DINO value stream reaches the policy — only a ``K × 3`` tensor per sample
    ``[x, y, v]`` (semantic guillotine).

    Spatial softmax strategy string: ``"afa_db_spatial"``.
    """

    def __init__(self, in_features, num_kp=32, temperature=1.0, target_map_size=(32, 32)):
        super().__init__()
        self.in_features = in_features
        self.num_kp = num_kp
        self.temperature = temperature
        self.target_map_size = target_map_size
        self.latest_attention = None

        self.latent = nn.Parameter(torch.zeros(1, num_kp, in_features))
        nn.init.normal_(self.latent, std=in_features**-0.5)

        self.q = nn.Linear(in_features, in_features, bias=True)
        self.k = nn.Linear(in_features, in_features, bias=True)

        self.q_norm = nn.LayerNorm(in_features)
        self.k_norm = nn.LayerNorm(in_features)
        self.scale = in_features**-0.5

        self.dustbin_logit = nn.Parameter(torch.zeros(1, num_kp, 1))

        h, w = target_map_size
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, w), np.linspace(-1.0, 1.0, h))
        pos_x = torch.from_numpy(pos_x.reshape(h * w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(h * w, 1)).float()
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

    def forward(self, features, eval_mode=False, return_heatmaps=False):
        """
        Returns ``out_tokens`` of shape ``[B, K, 3]`` (x, y, v), or with heatmaps
        ``(out_tokens, attention_spatial_maps)`` with maps ``[B, K, H, W]`` (mass
        on pixels before renormalization), matching :class:`SpatialSoftmaxWithVisibility`.
        """
        B, C, H, W = features.shape
        x_flat = features.flatten(2).transpose(1, 2)
        q_latent = self.latent.expand(B, -1, -1)

        q = self.q_norm(self.q(q_latent))
        k = self.k_norm(self.k(x_flat))
        attn_logits = (q @ k.transpose(-2, -1)) * self.scale

        dustbin = self.dustbin_logit.expand(B, -1, -1)
        attn_logits_full = torch.cat([attn_logits, dustbin], dim=-1)
        attention_full = F.softmax(attn_logits_full / self.temperature, dim=-1)

        attention_spatial = attention_full[..., :-1]
        p_dustbin = attention_full[..., -1:]
        visibility = 1.0 - p_dustbin
        attention_spatial_norm = attention_spatial / (visibility + 1e-6)

        feature_keypoints = attention_spatial_norm @ self.pos_grid
        out_tokens = torch.cat([feature_keypoints, visibility], dim=-1)

        if eval_mode:
            self.latest_attention = attention_spatial.view(B, self.num_kp, H, W).detach().cpu()

        if return_heatmaps:
            return out_tokens, attention_spatial.view(B, self.num_kp, H, W)
        return out_tokens


# Registry: string strategy name (e.g. CLI / adapter) -> pooler class.
SPATIAL_SOFTMAX_STRATEGY_CLASSES = {
    "afa_object": AFAObjectTokenizer,
    "afa_db_object": AFADustbinObjectTokenizer,
    "afa_db_object_v2": AFADustbinObjectTokenizerV2,
    "afa_db_spatial": AFADustbinSpatialSoftmax,
    "afa_object_v2": AFAObjectTokenizerV2,
}


def build_spatial_softmax_pool(strategy: str, **kwargs) -> nn.Module:
    """
    Instantiate a spatial pooling module by strategy name.

    Keyword arguments are forwarded to the pooler's ``__init__``. For
    ``"afa_object"`` / ``"afa_db_object"`` need ``latent_dim``; ``"afa_db_spatial"``
    does not. All take ``in_features``, ``num_kp``, ``temperature``, and
    ``target_map_size`` where applicable.
    """
    if strategy not in SPATIAL_SOFTMAX_STRATEGY_CLASSES:
        raise ValueError(
            f"Unknown spatial_softmax strategy {strategy!r}. "
            f"Known strategies: {sorted(SPATIAL_SOFTMAX_STRATEGY_CLASSES)}"
        )
    cls = SPATIAL_SOFTMAX_STRATEGY_CLASSES[strategy]
    return cls(**kwargs) 