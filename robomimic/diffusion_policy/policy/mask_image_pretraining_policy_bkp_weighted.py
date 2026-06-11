from typing import Dict, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder

class ImprovedBlobLoss(nn.Module):
    """
    Fixed version of SimpleBlobLoss that prevents keypoint collapse.
    
    Key changes:
    1. WEAK centroid attraction (not hard constraint)
    2. DIVERSITY LOSS to force keypoints to spread out
    3. TOPOLOGY PRESERVATION to maintain relative spatial structure
    4. Soft assignment to mask instead of hard centroid pulling
    """
    def __init__(self, num_cameras=2, horizon=2, min_keypoint_distance=0.1):
        super().__init__()
        self.num_cams = num_cameras
        self.horizon = horizon
        self.min_keypoint_distance = min_keypoint_distance  # Minimum distance between keypoints in [-1,1] space

    def forward(self, keypoints, masks, id_to_kp_group):
        """
        An "Easy" loss that treats objects as Blobs, but prevents collapse.
        
        1. Soft Coverage Loss: Keypoints should be ON the object (not all at centroid)
        2. Diversity Loss: Keypoints must maintain minimum separation
        3. Spread Loss: Overall keypoint distribution should match object size
        4. Rigidity Loss: Temporal consistency (unchanged)
        """
        # --- 1. Recover Dimensions ---
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon 
        
        if keypoints.dim() == 2:
            num_kps_per_cam = keypoints.shape[1] // (self.num_cams * 2)
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        elif keypoints.dim() == 4: # (B*T, num_cams, kps_per_cam, 2)
            num_kps_per_cam = keypoints.shape[2]
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        else:
            raise ValueError(f"Unexpected keypoints shape: {keypoints.shape}")
        
        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)
        
        # Grid for calculating Mask Moments
        y_grid, x_grid = torch.meshgrid(torch.arange(H, device=keypoints.device), 
                                        torch.arange(W, device=keypoints.device), indexing='ij')
        y_grid = (y_grid.float() / (H - 1)) * 2 - 1  # Normalize to [-1, 1]
        x_grid = (x_grid.float() / (W - 1)) * 2 - 1
        
        total_coverage_loss = torch.tensor(0.0, device=keypoints.device)
        total_diversity_loss = torch.tensor(0.0, device=keypoints.device)
        total_spread_loss = torch.tensor(0.0, device=keypoints.device)
        total_rigid_loss = torch.tensor(0.0, device=keypoints.device)
        valid_items = 0

        # --- 2. Iterate Semantic Groups ---
        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)
            
            for c in range(self.num_cams):
                cam_kps = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor) # (B, T, N, 2)
                cam_mask = masks_5d[:, :, c, :, :] # (B, T, H, W)
                
                # --- A. Compute Mask Statistics ---
                binary_mask = (torch.abs(cam_mask - class_id) < 0.1).float()
                mass = binary_mask.sum(dim=(2, 3)) + 1e-6 # (B, T)
                
                # Visibility Check
                is_visible = (mass > 10).float() # (B, T)

                # Target Centroid (for reference only, not hard constraint)
                cent_y_px = (binary_mask * y_grid.unsqueeze(0).unsqueeze(0)).sum(dim=(2, 3)) / mass
                cent_x_px = (binary_mask * x_grid.unsqueeze(0).unsqueeze(0)).sum(dim=(2, 3)) / mass
                target_centroid = torch.stack([cent_x_px, cent_y_px], dim=-1) # (B, T, 2)

                # Target Spread
                target_radius_norm = torch.sqrt(mass / 3.14159) / W * 2.0 
                target_std = target_radius_norm * 0.8 # (B, T)

                # --- B. NEW LOSS 1: Soft Coverage (Keypoints should be ON the mask) ---
                # Instead of pulling to centroid, we check if keypoints are on the object
                coverage_loss = self._soft_coverage_loss(
                    cam_kps, binary_mask, H, W
                )
                total_coverage_loss += (coverage_loss.mean(dim=2) * is_visible).sum()
                
                # --- C. NEW LOSS 2: Diversity (Keypoints must spread out) ---
                # This is the KEY fix - prevents collapse to centroid
                diversity_loss = self._diversity_loss(cam_kps, self.min_keypoint_distance)
                total_diversity_loss += (diversity_loss * is_visible).sum()
                
                # --- D. MODIFIED LOSS 3: Spread (Overall distribution size) ---
                # We still want to match object size, but not via centroid
                pred_centroid = cam_kps.mean(dim=2) # (B, T, 2)
                pred_std = (cam_kps - pred_centroid.unsqueeze(2)).norm(dim=-1).mean(dim=2)
                
                spread_loss = F.mse_loss(pred_std, target_std, reduction='none')
                total_spread_loss += (spread_loss * is_visible).sum()

                valid_items += is_visible.sum()

                # --- E. Rigidity (Unchanged - this is still good) ---
                if self.horizon > 1:
                    # Calculate pairwise distances matrix
                    diff = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2)
                    dist_mat = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6) # (B, T, N, N)
                    
                    dist_t0 = dist_mat[:, 0]
                    dist_t1 = dist_mat[:, 1]
                    
                    vis_both = is_visible[:, 0] * is_visible[:, 1]
                    delta = torch.abs(dist_t0 - dist_t1).mean(dim=(1, 2))
                    total_rigid_loss += (delta * vis_both).sum()

        # Normalize
        if valid_items > 0:
            total_coverage_loss /= valid_items
            total_diversity_loss /= valid_items
            total_spread_loss /= valid_items
            total_rigid_loss /= (valid_items / self.horizon + 1e-6)

        # NEW WEIGHTS:
        # Coverage = 0.5 (WEAK attraction to object, not centroid)
        # Diversity = 2.0 (STRONG - this prevents collapse)
        # Spread = 0.5 (WEAK - just rough size matching)
        # Rigidity = 2.0 (STRONG - temporal consistency is still important)
        
        return (
            total_coverage_loss * 0.5,
            total_diversity_loss * 2.0,
            total_spread_loss * 0.5,
            total_rigid_loss * 2.0
        )

    def _soft_coverage_loss(self, keypoints, mask, H, W):
        """
        Loss that encourages keypoints to be ON the object mask,
        but doesn't specify WHERE on the object (avoids centroid collapse).
        
        Args:
            keypoints: (B, T, N, 2) in [-1, 1] space
            mask: (B, T, H, W) binary mask
            
        Returns:
            loss: (B, T, N) - per keypoint coverage loss
        """
        B, T, N, _ = keypoints.shape
        
        # Convert keypoints from [-1, 1] to pixel coordinates
        kp_x = ((keypoints[..., 0] + 1) / 2) * (W - 1)  # (B, T, N)
        kp_y = ((keypoints[..., 1] + 1) / 2) * (H - 1)
        
        # Clamp to valid range
        kp_x = torch.clamp(kp_x, 0, W - 1)
        kp_y = torch.clamp(kp_y, 0, H - 1)
        
        # Bilinear sample mask values at keypoint locations
        # We need to reshape for grid_sample: (B*T, 1, H, W) and (B*T, N, 1, 2)
        mask_flat = mask.view(B * T, 1, H, W)
        
        # grid_sample expects coords in [-1, 1]
        grid_x = (kp_x / (W - 1)) * 2 - 1
        grid_y = (kp_y / (H - 1)) * 2 - 1
        grid = torch.stack([grid_x, grid_y], dim=-1)  # (B, T, N, 2)
        grid_flat = grid.view(B * T, N, 1, 2)
        
        # Sample mask at keypoint locations
        sampled_mask = F.grid_sample(
            mask_flat, 
            grid_flat, 
            mode='bilinear', 
            padding_mode='zeros',
            align_corners=True
        )  # (B*T, 1, N, 1)
        
        sampled_mask = sampled_mask.view(B, T, N)
        
        # Loss: Keypoints should have HIGH mask values (be on the object)
        # We use 1 - mask_value, so loss is minimized when mask_value is 1
        coverage_loss = 1.0 - sampled_mask  # (B, T, N)
        
        return coverage_loss

    def _diversity_loss(self, keypoints, min_distance):
        """
        Forces keypoints to maintain minimum separation.
        This is the KEY loss that prevents collapse.
        
        Args:
            keypoints: (B, T, N, 2)
            min_distance: minimum distance between any two keypoints
            
        Returns:
            loss: (B, T) - diversity loss per batch/time
        """
        B, T, N, _ = keypoints.shape
        
        # Compute pairwise distances: (B, T, N, N)
        diff = keypoints.unsqueeze(3) - keypoints.unsqueeze(2)  # (B, T, N, N, 2)
        pairwise_dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)  # (B, T, N, N)
        
        # Mask out diagonal (distance to self)
        mask = 1.0 - torch.eye(N, device=keypoints.device).unsqueeze(0).unsqueeze(0)
        pairwise_dist = pairwise_dist * mask + (1 - mask) * 999  # Set diagonal to large value
        
        # Find minimum distance to nearest neighbor for each keypoint
        min_dists, _ = pairwise_dist.min(dim=-1)  # (B, T, N)
        
        # Penalize if minimum distance is below threshold
        # Use smooth penalty: max(0, min_distance - actual_distance)^2
        violation = F.relu(min_distance - min_dists)  # (B, T, N)
        diversity_loss = (violation ** 2).mean(dim=-1)  # (B, T)
        
        return diversity_loss


# ============================================================================
# ALTERNATIVE VERSION: Even simpler, just modify your existing loss
# ============================================================================
class SimpleBlobLossFixed(nn.Module):
    """
    Minimal changes to your existing SimpleBlobLoss.
    Just add diversity term and weaken centroid loss.
    """
    def __init__(self, num_cameras=2, horizon=2, 
                 use_center_loss=True, use_spread_loss=True, 
                 use_diversity_loss=True, use_rigid_loss=True):
        super().__init__()
        self.num_cams = num_cameras
        self.horizon = horizon
        self.use_center_loss = use_center_loss
        self.use_spread_loss = use_spread_loss
        self.use_diversity_loss = use_diversity_loss
        self.use_rigid_loss = use_rigid_loss

    def forward(self, keypoints, masks, id_to_kp_group):
        # --- 1. Recover Dimensions (SAME) ---
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon 
        
        if keypoints.dim() == 2:
            num_kps_per_cam = keypoints.shape[1] // (self.num_cams * 2)
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        elif keypoints.dim() == 4: # (B*T, num_cams, kps_per_cam, 2)
            num_kps_per_cam = keypoints.shape[2]
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        else:
            raise ValueError(f"Unexpected keypoints shape: {keypoints.shape}")
        
        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)
        
        y_grid, x_grid = torch.meshgrid(torch.arange(H, device=keypoints.device), 
                                        torch.arange(W, device=keypoints.device), indexing='ij')
        
        total_center_loss = torch.tensor(0.0, device=keypoints.device)
        total_spread_loss = torch.tensor(0.0, device=keypoints.device)
        total_rigid_loss = torch.tensor(0.0, device=keypoints.device)
        total_diversity_loss = torch.tensor(0.0, device=keypoints.device)  # NEW
        valid_items = 0

        # --- 2. Iterate Semantic Groups (SAME) ---
        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)
            
            for c in range(self.num_cams):
                cam_kps = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor)
                cam_mask = masks_5d[:, :, c, :, :]
                
                # --- A. Compute Mask Statistics (SAME) ---
                binary_mask = (torch.abs(cam_mask - class_id) < 0.1).float()
                mass = binary_mask.sum(dim=(2, 3)) + 1e-6
                is_visible = (mass > 10).float()

                cent_y_px = (binary_mask * y_grid).sum(dim=(2, 3)) / mass
                cent_x_px = (binary_mask * x_grid).sum(dim=(2, 3)) / mass
                
                target_cent_x = (cent_x_px / (W - 1)) * 2 - 1
                target_cent_y = (cent_y_px / (H - 1)) * 2 - 1
                target_centroid = torch.stack([target_cent_x, target_cent_y], dim=-1)

                target_radius_norm = torch.sqrt(mass / 3.14159) / W * 2.0 
                target_std = target_radius_norm * 0.8

                # --- B. Compute Keypoint Statistics (SAME) ---
                pred_centroid = cam_kps.mean(dim=2)
                pred_std = (cam_kps - pred_centroid.unsqueeze(2)).norm(dim=-1).mean(dim=2)
                
                # --- C. MODIFIED LOSSES ---
                
                # 1. Centroid Loss (SAME, but will be weighted lower)
                if self.use_center_loss:
                    center_loss = F.mse_loss(pred_centroid, target_centroid, reduction='none').mean(dim=-1)
                    total_center_loss += (center_loss * is_visible).sum()
                
                # 2. Spread Loss (SAME)
                if self.use_spread_loss:
                    spread_loss = F.mse_loss(pred_std, target_std, reduction='none')
                    total_spread_loss += (spread_loss * is_visible).sum()
                
                # 3. NEW: Diversity Loss (prevents collapse)
                if self.use_diversity_loss:
                    # Compute pairwise distances
                    diff = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2)  # (B, T, N, N, 2)
                    pairwise_dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)  # (B, T, N, N)
                    
                    # Mask diagonal
                    N = cam_kps.shape[2]
                    mask = 1.0 - torch.eye(N, device=keypoints.device).unsqueeze(0).unsqueeze(0)
                    pairwise_dist = pairwise_dist * mask + (1 - mask) * 999
                    
                    # Minimum distance between any pair
                    min_dists, _ = pairwise_dist.min(dim=-1)  # (B, T, N)
                    
                    # Penalize if too close (< 0.15 in [-1,1] space, ~8% of image width)
                    min_separation = 0.15
                    violation = F.relu(min_separation - min_dists)  # (B, T, N)
                    diversity_loss = (violation ** 2).mean(dim=-1)  # (B, T)
                    
                    total_diversity_loss += (diversity_loss * is_visible).sum()
                
                valid_items += is_visible.sum()

                # --- D. Rigidity (SAME) ---
                if self.horizon > 1 and self.use_rigid_loss:
                    diff_rigid = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2)
                    dist_mat = torch.sqrt((diff_rigid ** 2).sum(dim=-1) + 1e-6)
                    
                    dist_t0 = dist_mat[:, 0]
                    dist_t1 = dist_mat[:, 1]
                    
                    vis_both = is_visible[:, 0] * is_visible[:, 1]
                    delta = torch.abs(dist_t0 - dist_t1).mean(dim=(1, 2))
                    total_rigid_loss += (delta * vis_both).sum()

        # Normalize
        if valid_items > 0:
            total_center_loss /= valid_items
            total_spread_loss /= valid_items
            total_diversity_loss /= valid_items
            total_rigid_loss /= (valid_items / self.horizon + 1e-6)

        # NEW WEIGHTS - This is the key change!
        # Center = 0.3 (REDUCED from 1.0 - weaker centroid attraction)
        # Spread = 0.5 (REDUCED from 1.0 - less strict size matching)
        # Diversity = 2.0 (NEW - prevents collapse)
        # Rigidity = 2.0 (SAME - temporal consistency)
        
        return (
            total_center_loss * 0.3,    # Weak centroid guide
            total_spread_loss * 0.5,     # Loose size matching
            total_diversity_loss * 2.0,  # Strong anti-collapse
            total_rigid_loss * 2.0       # Strong temporal consistency
        )

class SpatioTemporalRigidityLoss(nn.Module):
    def __init__(self, num_cameras=2, horizon=2, sep_threshold=0.1):
        super().__init__()
        self.num_cams = num_cameras
        self.horizon = horizon
        self.sep_threshold = sep_threshold

    def forward(self, keypoints, masks, id_to_kp_group):
        """
        keypoints: (B*T, Flat_Kps) or (B*T, N_cams, Kps_per_cam, 2)
        masks:     (B*T, Cams, H, W)
        """
        # 1. Recover the Dimensions
        # We know input is flattened batch * horizon
        # But here we might receive keypoints already reshaped or not.
        # Assuming flattened output from encoder: (B*T, Flat_Dim)
        
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon 
        
        # Determine number of keypoints
        # keypoints might be flattened (B*T, num_cams * kps_per_cam * 2) 
        # or (B*T, num_cams, kps_per_cam, 2)
        
        if keypoints.dim() == 2:
            num_kps_per_cam = keypoints.shape[1] // (self.num_cams * 2)
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        elif keypoints.dim() == 4: # (B*T, num_cams, kps_per_cam, 2)
            num_kps_per_cam = keypoints.shape[2]
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        else:
            raise ValueError(f"Unexpected keypoints shape: {keypoints.shape}")

        # Reshape masks: (B, Time, Cam, H, W)
        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)

        total_mask_loss = torch.tensor(0.0, device=keypoints.device)
        total_sep_loss = torch.tensor(0.0, device=keypoints.device)
        total_dynamic_rigid_loss = torch.tensor(0.0, device=keypoints.device)

        # 2. Iterate Semantic Groups
        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)
            # 3. Iterate Cameras (Stereo Independence)
            for c in range(self.num_cams):
                # Extract (B, T, N_sub, 2)
                cam_kps = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor)
                cam_mask = masks_5d[:, :, c, :, :] # (B, T, H, W)

                # --- A. Mask Constraint (Same as before, but over B*T) ---
                # Flatten B and T for grid sampling efficiently
                flat_kps = cam_kps.view(-1, 1, len(kp_indices), 2) # (B*T, 1, N, 2)
                flat_mask = cam_mask.reshape(-1, H, W) # (B*T, H, W)
                
                # Binary mask creation
                binary_mask = (torch.abs(flat_mask - class_id) < 0.1).float().unsqueeze(1)

                # --- SOFT MASK FOR GRADIENTS ---
                # Binary mask has 0 gradients. We blur it to create an attraction field.
                # Kernel size controls attraction radius. 
                # Max(binary, soft) ensures we target 1.0 inside the object.
                k_size = 31
                # Check if kernel size is too large for image
                if k_size > H or k_size > W:
                     k_size = min(H, W)
                     if k_size % 2 == 0: k_size -= 1
                
                if k_size > 1:
                    soft_mask = F.avg_pool2d(binary_mask, kernel_size=k_size, stride=1, padding=k_size//2)
                    attraction_mask = torch.max(binary_mask, soft_mask)
                else:
                    attraction_mask = binary_mask
                
                # Sample
                # F.grid_sample expects coords in [-1, 1]. 
                # Assuming keypoints are in [-1, 1].
                sampled_val = F.grid_sample(attraction_mask, flat_kps, align_corners=False)
                total_mask_loss += (1.0 - sampled_val).mean()
                
                # --- B. Separation (Prevent Collapse) ---
                # Calculate pairwise dists for every frame
                diff = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2) # (B, T, N, 1, 2) - (B, T, 1, N, 2)
                dist_matrix = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6) # (B, T, N, N)
                
                # Penalty (averaged over B and T)
                # Diagonal masking
                eye = torch.eye(len(kp_indices), device=keypoints.device).view(1, 1, len(kp_indices), len(kp_indices))
                dist_masked = dist_matrix + (eye * 10.0)
                total_sep_loss += F.relu(self.sep_threshold - dist_masked).mean()

                # --- C. DYNAMIC RIGIDITY (The Temporal Hack) ---
                # We want the distance matrix structure at T=0 to match T=1
                # dist_matrix shape: (B, T, N, N)
                if self.horizon >= 2:
                    dist_t0 = dist_matrix[:, 0, :, :] # (B, N, N)
                    dist_t1 = dist_matrix[:, 1, :, :] # (B, N, N)
                    
                    # The change in structural distance should be ZERO
                    structural_delta = torch.abs(dist_t0 - dist_t1)
                    
                    total_dynamic_rigid_loss += structural_delta.mean()

        # Weighted Sum (Dynamic rigidity weighted * 2.0 as per original code)
        return total_mask_loss, total_sep_loss, total_dynamic_rigid_loss * 2.0
class SpatioTemporalRigidityLossPretrain(nn.Module):
    def __init__(self, num_cameras=2, horizon=2, sep_threshold=0.1):
        super().__init__()
        self.num_cams = num_cameras
        self.horizon = horizon
        self.sep_threshold = sep_threshold

    def forward(self, keypoints, masks, id_to_kp_group):
        # 1. Recover Dimensions
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon 
        
        if keypoints.dim() == 2:
            num_kps_per_cam = keypoints.shape[1] // (self.num_cams * 2)
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        elif keypoints.dim() == 4: # (B*T, num_cams, kps_per_cam, 2)
            num_kps_per_cam = keypoints.shape[2]
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        else:
            raise ValueError(f"Unexpected keypoints shape: {keypoints.shape}")
        
        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)

        total_mask_loss = torch.tensor(0.0, device=keypoints.device)
        total_sep_loss = torch.tensor(0.0, device=keypoints.device)
        total_dynamic_rigid_loss = torch.tensor(0.0, device=keypoints.device)
        total_magnet_loss = torch.tensor(0.0, device=keypoints.device) # <--- NEW

        # Pre-compute Meshgrid for Centroids (do once)
        y_grid, x_grid = torch.meshgrid(torch.arange(H, device=keypoints.device), 
                                        torch.arange(W, device=keypoints.device), indexing='ij')

        valid_items_rigidity = 0
        valid_items_mask = 0
        
        # 2. Iterate Semantic Groups
        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)
            
            for c in range(self.num_cams):
                cam_kps_5d = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor)
                cam_mask_5d = masks_5d[:, :, c, :, :] 

                # --- VISIBILITY CHECK ---
                # Check for pixel count in each (Batch, Time)
                # (B, T) boolean
                binary_mask_5d = (torch.abs(cam_mask_5d - class_id) < 0.1).float()
                pixel_count = binary_mask_5d.sum(dim=(2, 3)) # (B, T)
                is_visible = (pixel_count > 10).float() # (B, T)

                # --- A. Magnet Loss (The Fix) ---
                # We calculate the Center of Mass for the mask
                
                # Sum of pixels (Mass)
                mass = pixel_count + 1e-6 # (B, T)
                
                # Weighted Sum of Coordinates
                centroid_y = (binary_mask_5d * y_grid).sum(dim=(2, 3)) / mass
                centroid_x = (binary_mask_5d * x_grid).sum(dim=(2, 3)) / mass
                
                # Normalize Centroid to [-1, 1] (Match Spatial Softmax!)
                # Note: grid_sample coords are (x, y)
                centroid_x_norm = (centroid_x / (W - 1)) * 2 - 1
                centroid_y_norm = (centroid_y / (H - 1)) * 2 - 1
                
                target_centroid = torch.stack([centroid_x_norm, centroid_y_norm], dim=-1) # (B, T, 2)
                
                # Pull the MEAN of all keypoints for this object to the centroid
                # We don't want to collapse them all to a point, just the group center.
                kps_mean = cam_kps_5d.mean(dim=2) # (B, T, 2)
                
                # This loss ALWAYS has a gradient, even if points are far away
                magnet_dist = F.mse_loss(kps_mean, target_centroid, reduction='none')
                magnet_loss_masked = magnet_dist.mean(dim=-1) * is_visible
                total_magnet_loss += magnet_loss_masked.sum()

                # --- B. Existing Mask Constraint ---
                flat_kps = cam_kps_5d.view(-1, 1, len(kp_indices), 2)
                flat_mask = cam_mask_5d.reshape(-1, H, W)
                binary_mask_flat = (torch.abs(flat_mask - class_id) < 0.1).float().unsqueeze(1)
                
                # Sample
                sampled_val = F.grid_sample(binary_mask_flat, flat_kps, align_corners=False)
                
                # Mask Loss per item
                # sampled_val: [0, 1]. We want 1 (inside). loss = 1 - val.
                loss_per_item = (1.0 - sampled_val).squeeze() # (B*T, N)
                loss_per_item = loss_per_item.mean(dim=-1) # (B*T,) avg over N points
                
                # Apply Visibility
                visible_flat = is_visible.view(-1) # (B*T,)
                masked_loss = loss_per_item * visible_flat
                
                total_mask_loss += masked_loss.sum()
                valid_items_mask += visible_flat.sum()
                
                # --- C. Separation ---
                diff = cam_kps_5d.unsqueeze(3) - cam_kps_5d.unsqueeze(2)
                dist_matrix = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
                eye = torch.eye(len(kp_indices), device=keypoints.device).view(1, 1, len(kp_indices), len(kp_indices))
                dist_masked = dist_matrix + (eye * 10.0)
                
                sep_loss_raw = F.relu(self.sep_threshold - dist_masked).mean(dim=(2,3)) # (B, T)
                sep_loss_masked = sep_loss_raw * is_visible
                total_sep_loss += sep_loss_masked.sum()

                # --- D. Dynamic Rigidity ---
                dist_t0 = dist_matrix[:, 0, :, :]
                dist_t1 = dist_matrix[:, 1, :, :]
                
                vis_t0 = is_visible[:, 0] # (B,)
                vis_t1 = is_visible[:, 1] # (B,)
                both_visible = (vis_t0 * vis_t1) # (B,)

                structural_delta = torch.abs(dist_t0 - dist_t1).mean(dim=(1,2))
                
                rigid_loss_masked = structural_delta * both_visible
                total_dynamic_rigid_loss += rigid_loss_masked.sum()
                valid_items_rigidity += both_visible.sum()

        if valid_items_mask > 0:
            total_mask_loss /= valid_items_mask
            total_sep_loss /= valid_items_mask
            total_magnet_loss /= valid_items_mask
        
        if valid_items_rigidity > 0:
            total_dynamic_rigid_loss /= valid_items_rigidity

        # Weighted Sum
        # Give Magnet Loss a high weight (e.g., 10.0) initially to snap points into place
        return total_mask_loss, total_sep_loss, total_magnet_loss, total_dynamic_rigid_loss

class SimpleBlobLoss(nn.Module):
    def __init__(self, num_cameras=2, horizon=2):
        super().__init__()
        self.num_cams = num_cameras
        self.horizon = horizon

    def forward(self, keypoints, masks, id_to_kp_group):
        """
        An "Easy" loss that treats objects as Blobs.
        1. Centroid Loss: Pulls the MEAN of keypoints to the Mask Center. (Global Gradient)
        2. Spread Loss: Forces keypoints to match the Mask's SIZE (Standard Deviation).
        3. Rigidity Loss: Forces temporal consistency.
        """
        # --- 1. Recover Dimensions ---
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon

        if keypoints.dim() == 2:
            num_kps_per_cam = keypoints.shape[1] // (self.num_cams * 2)
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        elif keypoints.dim() == 4: # (B*T, num_cams, kps_per_cam, 2)
            num_kps_per_cam = keypoints.shape[2]
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        else:
            raise ValueError(f"Unexpected keypoints shape: {keypoints.shape}")

        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)

        # Grid for calculating Mask Moments (Centroid & Size)
        y_grid, x_grid = torch.meshgrid(torch.arange(H, device=keypoints.device),
                                        torch.arange(W, device=keypoints.device), indexing='ij')

        total_center_loss = torch.tensor(0.0, device=keypoints.device)
        total_spread_loss = torch.tensor(0.0, device=keypoints.device)
        total_rigid_loss = torch.tensor(0.0, device=keypoints.device)
        valid_items = 0

        # --- 2. Iterate Semantic Groups ---
        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)

            for c in range(self.num_cams):
                cam_kps = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor) # (B, T, N, 2)
                cam_mask = masks_5d[:, :, c, :, :] # (B, T, H, W)

                # --- A. Compute Mask Statistics (The Target) ---
                binary_mask = (torch.abs(cam_mask - class_id) < 0.1).float()
                mass = binary_mask.sum(dim=(2, 3)) + 1e-6 # (B, T)

                # Visibility Check
                is_visible = (mass > 10).float() # (B, T)

                # Target Centroid (Mean)
                # Note: We compute this in Pixel Space first, then Normalize
                cent_y_px = (binary_mask * y_grid).sum(dim=(2, 3)) / mass
                cent_x_px = (binary_mask * x_grid).sum(dim=(2, 3)) / mass

                target_cent_x = (cent_x_px / (W - 1)) * 2 - 1 # Normalize [-1, 1]
                target_cent_y = (cent_y_px / (H - 1)) * 2 - 1
                target_centroid = torch.stack([target_cent_x, target_cent_y], dim=-1) # (B, T, 2)

                # Target Spread (Standard Deviation / Size)
                # We approximate radius as sqrt(Area / Pi) -> Scale to [-1, 1] range
                # Image width is 2.0 units in [-1, 1] space.
                target_radius_norm = torch.sqrt(mass / 3.14159) / W * 2.0
                # Relax it slightly (0.8x) so points don't hug the very edge
                target_std = target_radius_norm * 0.8 # (B, T)

                # --- B. Compute Keypoint Statistics (The Prediction) ---
                pred_centroid = cam_kps.mean(dim=2) # (B, T, 2)

                # Pred Spread: Mean distance from centroid
                # (B, T, N, 2) - (B, T, 1, 2) -> (B, T, N) -> Mean -> (B, T)
                pred_std = (cam_kps - pred_centroid.unsqueeze(2)).norm(dim=-1).mean(dim=2)

                # --- C. The "Easy" Losses ---

                # 1. Centroid Loss: "Go to the center of the blob"
                # This works EVERYWHERE. No vanishing gradients.
                center_loss = F.mse_loss(pred_centroid, target_centroid, reduction='none').mean(dim=-1)
                total_center_loss += (center_loss * is_visible).sum()

                # 2. Spread Loss: "Expand to match the blob size"
                # If pred_std < target_std, push out. If pred_std > target_std, pull in.
                spread_loss = F.mse_loss(pred_std, target_std, reduction='none')
                total_spread_loss += (spread_loss * is_visible).sum()

                valid_items += is_visible.sum()

                # --- D. Rigidity (Unchanged) ---
                # This is what actually learns the structure.
                # Center/Spread just keeps it on the object.
                if self.horizon > 1:
                    # Calculate pairwise distances matrix
                    diff = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2)
                    dist_mat = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6) # (B, T, N, N)

                    dist_t0 = dist_mat[:, 0]
                    dist_t1 = dist_mat[:, 1]

                    vis_both = is_visible[:, 0] * is_visible[:, 1]
                    delta = torch.abs(dist_t0 - dist_t1).mean(dim=(1, 2))
                    total_rigid_loss += (delta * vis_both).sum()

        # Normalize
        if valid_items > 0:
            total_center_loss /= valid_items
            total_spread_loss /= valid_items
            # Rigidity validity is slightly different (pairs), but approx ok for scaling
            total_rigid_loss /= (valid_items / self.horizon + 1e-6)

        # Weights:
        # Center = 1.0 (Guide)
        # Spread = 1.0 (Guide)
        # Rigidity = 2.0 (The Teacher)
        return total_center_loss, total_spread_loss, (total_rigid_loss * 2.0)
    
class MaskImagePretrainingPolicy(BaseImagePolicy):
    def __init__(self, 
            shape_meta: dict,
            obs_encoder: MultiImageObsEncoder,
            kp_per_object: List[int]=[2, 1, 1, 2, 2],
            kp_object_ids: List[int]=[10, 12, 13, 18, 19],
            kp_object_names: List[str]=None,
            match_keywords_to_ids: bool=False,
            horizon: int=2,
            num_cameras: int=None,
            loss_type: str="spatio_temporal_rigidity",
            **kwargs):
        super().__init__()
        
        self.obs_encoder = obs_encoder
        self.normalizer = LinearNormalizer()
        self.shape_meta = shape_meta
        self.kwargs = kwargs
        
        # Determine num_cameras from shape_meta if not provided
        if num_cameras is None:
            # Heuristic: count number of RGB keys in shape_meta['obs']
            # or try to get it from obs_encoder attributes
            num_cameras = 0
            for k, v in shape_meta['obs'].items():
                if v.get('type') == 'rgb':
                    num_cameras += 1
            if num_cameras == 0:
                num_cameras = 1 # Fallback
        
        self.num_cameras = num_cameras
        self.horizon = horizon

        # Identify segmentation keys
        self.seg_keys = []
        for k, v in shape_meta['obs'].items():
            if v.get('type') == 'segmentation':
                self.seg_keys.append(k)
        self.seg_keys.sort()
        
        # Setup ID mapping
        self.id_to_kp_group = {}
        self.kp_per_object_list = kp_per_object
        self.kp_object_ids_list = kp_object_ids
        self.kp_object_names = kp_object_names
        self.match_keywords_to_ids = match_keywords_to_ids
        
        if kp_object_names is None:
            # Traditional ID-based init
            current_idx = 0
            for i, count in enumerate(kp_per_object):
                oid = kp_object_ids[i]
                indices = list(range(current_idx, current_idx + count))
                self.id_to_kp_group[oid] = indices
                current_idx += count
        else:
            # Will be initialized later via update_id_mapping
            pass
        self.loss_type = loss_type
        if loss_type == "spatio_temporal_rigidity":
            self.loss_fn = SpatioTemporalRigidityLoss(
                num_cameras=num_cameras,
                horizon=horizon,
                sep_threshold=0.1
            )
        elif loss_type == "str_pretrain":
            self.loss_fn = SpatioTemporalRigidityLossPretrain(
                num_cameras=num_cameras,
                horizon=horizon,
                sep_threshold=0.1
            )
        elif loss_type == "simple_blob":
            self.loss_fn = SimpleBlobLoss(
                num_cameras=num_cameras,
                horizon=horizon,
                use_center_loss=kwargs.get('use_center_loss', True),
                use_spread_loss=kwargs.get('use_spread_loss', True),
                use_diversity_loss=kwargs.get('use_diversity_loss', True),
                use_rigid_loss=kwargs.get('use_rigid_loss', True)
            )
        elif loss_type == "improved_blob":
            self.loss_fn = ImprovedBlobLoss(
                num_cameras=num_cameras,
                horizon=horizon
            )
        elif loss_type == "simple_blob_fixed":
            self.loss_fn = SimpleBlobLossFixed(
                num_cameras=num_cameras,
                horizon=horizon,
                use_center_loss=kwargs.get('use_center_loss', True),
                use_spread_loss=kwargs.get('use_spread_loss', True),
                use_diversity_loss=kwargs.get('use_diversity_loss', True),
                use_rigid_loss=kwargs.get('use_rigid_loss', True)
            )
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

    def update_id_mapping(self, name_to_id_map: Dict[str, List[int]]):
        """
        Updates the internal id_to_kp_group based on object names and the provided mapping.
        name_to_id_map comes from the environment: instance_name -> list of geom_ids
        """
        if self.kp_object_names is None:
            return

        self.id_to_kp_group = {}
        current_kp_idx = 0
        
        # We need to decide how to assign KP counts.
        # If kp_per_object is provided and matches length of kp_object_names: 1-to-1
        # If match_keywords_to_ids is True: one name might match multiple IDs.
        if self.match_keywords_to_ids:
            # Treat names as keywords.
            # We assume a FIXED number of keypoints per distinct OBJECT (ID) found.
            # Defaulting to 1st element of kp_per_object, or 2 if empty.
            default_kps = self.kp_per_object_list[0] if len(self.kp_per_object_list) > 0 else 2
            
            # Find all relevant IDs
            found_ids = []
            for keyword in self.kp_object_names:
                for name, ids in name_to_id_map.items():
                     # Check substring
                     if keyword.lower() in name.lower():
                         found_ids.extend(ids)
            
            # Unique IDs
            found_ids = sorted(list(set(found_ids)))
            for oid in found_ids:
                 indices = list(range(current_kp_idx, current_kp_idx + default_kps))
                 self.id_to_kp_group[oid] = indices
                 current_kp_idx += default_kps
                 
        else:
            # Exact match, 1-to-1 with kp_object_names and kp_per_object
            if len(self.kp_per_object_list) != len(self.kp_object_names):
                # Fallback: repeat the first count
                default_kps = self.kp_per_object_list[0] if len(self.kp_per_object_list) > 0 else 2
                kp_counts = [default_kps] * len(self.kp_object_names)
            else:
                kp_counts = self.kp_per_object_list
            
            for i, name_key in enumerate(self.kp_object_names):
                # Resolve name_key to ID(s)
                # We expect name_key to be an EXACT instance name or similar
                # But name_to_id_map keys are usually instance names.
                # If the map has exactly this key:
                if name_key in name_to_id_map:
                     ids = name_to_id_map[name_key]
                     # Assign keypoints to THESE ids (jointly? or separately?)
                     # Usually an "object" has one ID or multiple geoms treated as one.
                     # STRL treats each ID in keys() as a rigid body.
                     # If an object has multiple geoms (IDs), they are usually rigidly attached.
                     # So we should probably share the KPs or split them?
                     # Let's assume 1 ID per object for now or take the first.
                     # PROPER WAY: Add all IDs to the group?
                     # STRL iterates: for class_id, kp_indices in id_to_kp_group.items()
                     # If we put multiple IDs, they become separate rigid bodies.
                     # If they are part of same object, they SHOULD be separate rigid bodies in STRL if they verify rigidity.
                     
                     for oid in ids:
                         indices = list(range(current_kp_idx, current_kp_idx + kp_counts[i]))
                         self.id_to_kp_group[oid] = indices
                         # Note: This reuses/advances KPs for each Geom. 
                         # If one logical object has 2 geoms, they get separate KPs and are treated as separate rigid bodies.
                         current_kp_idx += kp_counts[i]


    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        raise NotImplementedError("Pretraining policy does not support action prediction")

    def compute_loss(self, batch):
        # normalize input
        nobs = self.normalizer.normalize(batch['obs'])
        # 1. Extract Images
        rgb_keys = self.obs_encoder.rgb_keys
        imgs = []
        for key in rgb_keys:
             img = nobs[key] # (B, C, H, W) or (B, T, C, H, W)
             imgs.append(img)
        
        if not imgs:
             return torch.tensor(0.0, device=nobs[list(nobs.keys())[0]].device, requires_grad=True)

        # 1. Flatten Images
        imgs_flat_list = []
        
        # --- AUGMENTATION SETUP ---
        spatial_aug_params = [] 
        # ==========================

        for img in imgs:
            # img is (B, T, C, H, W)
            # Flatten to (B*T, C, H, W)
            if img.dim() == 5:
                img_flat = img.flatten(0, 1)
            else:
                img_flat = img # Assume already flat (B, C, H, W)

            # === IMAGE AUGMENTATION (LESS HEAVY) ===
            aug_param = None
            if self.training:
                # Denorm [-1,1] -> [0,1]
                img_flat = (img_flat + 1.0) / 2.0
                
                # 1. Light Color Jitter (Prob 0.5)
                if torch.rand(1) < 0.5:
                     # Contrast: [0.8, 1.2]
                     img_flat = TF.adjust_contrast(img_flat, 1.0 + (torch.rand(1).item()-0.5)*0.4)
                     
                     # Brightness: [0.8, 1.2]
                     img_flat = TF.adjust_brightness(img_flat, 1.0 + (torch.rand(1).item()-0.5)*0.4)
                     
                     # Saturation: [0.5, 1.5]
                     sat_factor = 1.0 + (torch.rand(1).item()-0.5)*1.0
                     img_flat = TF.adjust_saturation(img_flat, max(0.0, sat_factor))
                     
                     # Hue: [-0.05, 0.05]
                     img_flat = TF.adjust_hue(img_flat, (torch.rand(1).item()-0.5)*0.1)

                # 2. Random Grayscale (Prob 0.1)
                if torch.rand(1) < 0.1:
                    img_flat = TF.rgb_to_grayscale(img_flat, num_output_channels=3)

                # 3. Light Blur (Prob 0.1)
                if torch.rand(1) < 0.1:
                     # Gaussian Blur with small sigma
                     sigma = torch.rand(1).item() * 1.0 + 0.1
                     k_size = int(sigma * 6) + 1
                     if k_size % 2 == 0: k_size += 1
                     img_flat = TF.gaussian_blur(img_flat, kernel_size=k_size, sigma=sigma)

                # 4. Light Gaussian Noise (Prob 0.1)
                if torch.rand(1) < 0.1:
                    noise = torch.randn_like(img_flat) * 0.05 # Up to 5% noise
                    img_flat = img_flat + noise
                
                # Clamp to valid range [0, 1] before re-norm
                img_flat = torch.clamp(img_flat, 0, 1)

                # Renorm [0,1] -> [-1,1]
                img_flat = img_flat * 2.0 - 1.0

                # 5. Mild Random Crop (5% padding)
                N, C, H, W = img_flat.shape
                pad = max(int(H * 0.05), 4) 
                padded_img = F.pad(img_flat, (pad, pad, pad, pad), mode='replicate')
                
                # Consistent crop for batch
                i = torch.randint(0, 2*pad + 1, (1,)).item()
                j = torch.randint(0, 2*pad + 1, (1,)).item()
                
                img_flat = padded_img[..., i:i+H, j:j+W]
                
                # 6. Random Horizontal/Vertical Flip (Prob 0.2)
                h_flip = torch.rand(1).item() < 0.2
                v_flip = torch.rand(1).item() < 0.2
                
                if h_flip:
                    img_flat = TF.hflip(img_flat)
                if v_flip:
                    img_flat = TF.vflip(img_flat)
                
                aug_param = {'i': i, 'j': j, 'pad': pad, 'h': H, 'w': W, 'h_flip': h_flip, 'v_flip': v_flip}
            
            spatial_aug_params.append(aug_param)
            # ==========================

            imgs_flat_list.append(img_flat)
            
        img_batch_channel_concat_flat = torch.cat(imgs_flat_list, dim=0) # (B*T*N, C, H, W)
        
        # Compute keypoints per camera
        keypoints_list = []
        # rgb_keys is available from self.obs_encoder.rgb_keys (accessed earlier to get imgs)
        if not hasattr(self, '_cached_rgb_keys'):
             self._cached_rgb_keys = self.obs_encoder.rgb_keys
        
        for i, key in enumerate(self._cached_rgb_keys):
             img_flat = imgs_flat_list[i]
             
             # Resolve model
             if 'rgb' in self.obs_encoder.key_model_map:
                 model = self.obs_encoder.key_model_map['rgb']
             else:
                 model = self.obs_encoder.key_model_map[key]
            
             try:
                 ret = model(img_flat, return_heatmaps=True)
                 if len(ret) >= 2:
                     kps = ret[1] # (BT, K*2) or (BT, K, 2)
                     
                     if kps.dim() == 2:
                         K = kps.shape[1] // 2
                         kps = kps.view(kps.shape[0], K, 2)
                     
                     keypoints_list.append(kps)
                 else:
                     raise RuntimeError(f"Model for {key} returned {len(ret)} items, expected >=2")
             except TypeError:
                 raise RuntimeError(f"The RGB model for {key} does not support 'return_heatmaps=True'.")

        # Stack: (N, BT, K, 2) -> (BT, N, K, 2)
        keypoints = torch.stack(keypoints_list, dim=0).transpose(0, 1).contiguous()


        # 2. Extract Masks
        mask = None
        if len(self.seg_keys) > 0:
             # Stack segmentation masks found in batch
             seg_map_list = []
             for idx, k in enumerate(self.seg_keys):
                 seg = batch['obs'][k] 
                 # (B, T, 1, H, W)
                 if seg.shape[2] == 1:
                    seg = seg.squeeze(2) # (B, T, H, W)

                 # === MASK AUGMENTATION (MUST MATCH IMAGE) ===
                 if self.training and idx < len(spatial_aug_params):
                     params = spatial_aug_params[idx]
                     if params is not None:
                         B, T, H, W = seg.shape
                         seg_flat = seg.view(B*T, 1, H, W)
                         
                         # Apply same spatial transform
                         # use value=0 (background) for padding
                         seg_padded = F.pad(seg_flat, (params['pad'],)*4, mode='constant', value=0)
                         i, j = params['i'], params['j']
                         seg_flat = seg_padded[..., i:i+params['h'], j:j+params['w']]
                         
                         # Apply Flips
                         if params['h_flip']:
                             seg_flat = TF.hflip(seg_flat)
                         if params['v_flip']:
                             seg_flat = TF.vflip(seg_flat)
                         
                         seg = seg_flat.view(B, T, H, W)
                 # ===============================================

                 seg_map_list.append(seg)
             mask = torch.stack(seg_map_list, dim=2) # (B, T, N_cams, H, W)
        elif 'warmup_segmentation' in batch['obs']:
            mask = batch['obs']['warmup_segmentation']
        elif 'segmentation' in batch['obs']:
            mask = batch['obs']['segmentation']
        
        if mask is None:
             # Can't compute loss without masks
             return torch.tensor(0.0, device=img_batch_channel_concat_flat.device, requires_grad=True)
        
        # 2. Flatten Mask
        # mask is (B, T, N_cams, H, W)
        if mask.dim() == 5:
           # (B, T, N_cams, H, W) -> (B*T, N_cams, H, W)
           mask_flat = mask.flatten(0, 1)
        elif mask.dim() == 4:
           # (B, N_cams, H, W) - assume T=1 or already flattened
           mask_flat = mask
        else:
            raise ValueError(f"Unexpected mask shape: {mask.shape}")

        if not self.id_to_kp_group:
             if self.kp_object_names is not None:
                 print(f"WARNING: kp_object_names={self.kp_object_names} is set but id_to_kp_group is empty. "
                       "Ensure update_id_mapping is called or utilize kp_object_ids instead.")
             # Return dummy loss attached to graph to avoid 'does not require grad' error
             return (keypoints * 0.0).sum() + (mask_flat * 0.0).sum()

        
             
        

        loss_components = self.loss_fn(keypoints, mask_flat, self.id_to_kp_group)
        
        # Determine if loss_fn returns a single value or tuple
        if isinstance(loss_components, tuple):
            loss = sum(loss_components)
            
        else:
            loss = loss_components
            
        # DEBUG: Verify Augmentations
        # Saves an image+mask overlay every ~500 steps to ./debug_aug/
        if self.training and torch.rand(1) < 0.002:
             try:
                 import os
                 import torchvision
                 debug_dir = "debug_aug_3"
                 os.makedirs(debug_dir, exist_ok=True)
                 
                 # Take 1st batch, 1st camera
                 # img: (C, H, W), mask: (H, W)
                 vis_img = imgs_flat_list[0][0].detach().cpu() 
                 vis_mask = mask_flat[0, 0].detach().cpu() 
                 
                 # Denormalize Image: [-1, 1] -> [0, 1]
                 vis_img = (vis_img + 1) / 2.0
                 vis_img = torch.clamp(vis_img, 0, 1)

                 # Create Mask Overlay (Red)
                 vis_mask_exp = vis_mask.unsqueeze(0).repeat(3, 1, 1)
                 overlay = vis_img.clone()
                 
                 # FIX: Only visualize IDs that are being trained on
                 relevant_mask = torch.zeros_like(vis_mask, dtype=torch.bool)
                 if self.id_to_kp_group:
                     for target_id in self.id_to_kp_group.keys():
                         # Check if pixel equals target ID (with small epsilon for float safety)
                         relevant_mask = relevant_mask | (torch.abs(vis_mask - target_id) < 0.1)
                 else:
                     # Fallback if no groups defined (show everything distinct from 0)
                     relevant_mask = (vis_mask > 0.5)

                 # Set Red channel to 1 where RELEVANT mask is active
                 overlay[0, relevant_mask] = 1.0 
                 overlay[1, relevant_mask] = 0.0
                 overlay[2, relevant_mask] = 0.0
                 
                 # Save side-by-side: [Image, Image+Mask]
                 fname = os.path.join(debug_dir, f"aug_{torch.randint(0, 99999, (1,)).item()}.png")
                 torchvision.utils.save_image([vis_img, overlay], fname)
                 print(f"Saved debug augmentation viz to {fname}")
             except Exception as e:
                 print(f"Debug viz failed: {e}")

        return loss

    def visualize(self, batch):
        import matplotlib.pyplot as plt
        import numpy as np
        
        # Ensure eval mode
        self.eval()
        with torch.no_grad():
             # 1. Forward Pass (Get Keypoints)
             nobs = self.normalizer.normalize(batch['obs'])
             rgb_keys = self.obs_encoder.rgb_keys
             if not rgb_keys: return {}
             
             keypoints_list = []
             
             for key in rgb_keys:
                 img_seq = nobs[key]
                 if img_seq.dim() == 5:
                     img = img_seq.flatten(0, 1)
                 else:
                     img = img_seq
                     
                 # Resolve model
                 if 'rgb' in self.obs_encoder.key_model_map:
                     rgb_model = self.obs_encoder.key_model_map['rgb']
                 else:
                     if key not in self.obs_encoder.key_model_map:
                         continue
                     rgb_model = self.obs_encoder.key_model_map[key]
                 
                 # Run backbone
                 ret = rgb_model(img, return_heatmaps=True)
                 if len(ret) >= 2:
                     kps = ret[1]
                     if kps.dim() == 2:
                         K = kps.shape[1] // 2
                         kps = kps.view(kps.shape[0], K, 2)
                     keypoints_list.append(kps)
                 else:
                     return {}

             if not keypoints_list:
                 return {}

             # Stack
             keypoints_reshaped = torch.stack(keypoints_list, dim=0).transpose(0, 1) # (BT, N, K, 2)
             
             # 2. Plotting (Visualize Sample 0, Last Timestep)
             # Assume batch layout is (B, T, ...)
             if batch['obs'][rgb_keys[0]].dim() == 5:
                T = batch['obs'][rgb_keys[0]].shape[1]
                target_idx = T - 1 
             else:
                target_idx = 0

             N = len(rgb_keys)
             fig, axes = plt.subplots(1, N, figsize=(4*N, 4), squeeze=False)
             
             for i, key in enumerate(rgb_keys):
                 ax = axes[0, i]
                 # Background Image (Raw / Un-normalized for display)
                 raw_img = batch['obs'][key][0, -1].detach().cpu() # (C, H, W)
                 raw_img = raw_img.permute(1, 2, 0).numpy()
                 
                 # Clip and Scale
                 if raw_img.max() > 1.1:
                     raw_img = raw_img / 255.0
                 raw_img = np.clip(raw_img, 0, 1)
                 
                 ax.imshow(raw_img)
                 ax.set_title(key)
                 ax.axis('off')
                 
                 # Plot Keypoints

                 kps = keypoints_reshaped[target_idx, i].detach().cpu().numpy() # (K, 2)
                 H, W = raw_img.shape[:2]
                 
                 import matplotlib.cm as cm
                 # Use a distinct colormap
                 cmap = cm.get_cmap('gist_ncar')
                 
                 for k in range(K):
                     kx, ky = kps[k]
                     # Map [-1, 1] to [0, W]
                     cx = (kx + 1) / 2 * W
                     cy = (ky + 1) / 2 * H
                     
                     # Assign unique color from colormap
                     color = cmap(k / max(K, 1))
                     ax.plot(cx, cy, marker='+', color=color, markersize=10, markeredgewidth=2, label=str(k))
                     # Optional: Add text label to know which ID is which
                     ax.text(cx+2, cy+2, str(k), color=color, fontsize=8, fontweight='bold')

             plt.tight_layout()
             
             # Convert to numpy array
             fig.canvas.draw()
             img_data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
             img_data = img_data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
             plt.close(fig)
             
             # Switch back to train if needed, though usually handled by loop
             self.train()
             
             return {'keypoints': img_data}

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())


