from typing import Dict, Optional, Sequence

from torch import nn
import torch.nn.functional as F
import torch


def fusion_token_reconstruction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    MSE between CLS-decoded token predictions and per-view fused tokens (targets
    are expected detached upstream). Trains the multi-view transformer + recon MLP.
    """
    return F.mse_loss(pred, target)


class GAPLoss(nn.Module):
    def __init__(self, num_cameras=2, horizon=2, 
                 use_center_loss=True, use_spread_loss=True, 
                 use_diversity_loss=True, use_rigid_loss=True, use_visibility_loss=True,
                 center_weight=0.3, spread_weight=0.5,
                 diversity_weight=2.0, rigid_weight=2.0, visibility_weight=1.0):
        super().__init__()
        self.num_cams = num_cameras
        self.horizon = horizon
        self.use_center_loss = use_center_loss
        self.use_spread_loss = use_spread_loss
        self.use_diversity_loss = use_diversity_loss
        self.use_rigid_loss = use_rigid_loss
        self.use_visibility_loss = use_visibility_loss
        
        self.center_weight = center_weight
        self.spread_weight = spread_weight
        self.diversity_weight = diversity_weight
        self.rigid_weight = rigid_weight
        self.visibility_weight = visibility_weight

    def forward(self, keypoints, masks, id_to_kp_group):
        # --- 1. Recover Dimensions ---
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon 
        
        # Dynamically detect if we have [u, v] (dim=2) or [u, v, V] (dim=3)
        token_dim = keypoints.shape[-1]
        
        if keypoints.dim() == 2:
            num_kps_per_cam = keypoints.shape[1] // (self.num_cams * token_dim)
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, token_dim)
        elif keypoints.dim() == 3: 
            num_kps_per_cam = keypoints.shape[1] // self.num_cams
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, token_dim)
        elif keypoints.dim() == 4: 
            num_kps_per_cam = keypoints.shape[2]
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, token_dim)
        else:
            raise ValueError(f"Unexpected keypoints shape: {keypoints.shape}")
        
        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)
        
        y_grid, x_grid = torch.meshgrid(torch.arange(H, device=keypoints.device), 
                                        torch.arange(W, device=keypoints.device), indexing='ij')
        
        total_center_loss = torch.tensor(0.0, device=keypoints.device)
        total_spread_loss = torch.tensor(0.0, device=keypoints.device)
        total_rigid_loss = torch.tensor(0.0, device=keypoints.device)
        total_diversity_loss = torch.tensor(0.0, device=keypoints.device)
        total_visibility_loss = torch.tensor(0.0, device=keypoints.device) # NEW
        
        valid_items = 0
        total_vis_elements = 0
        # --- 2. Iterate Semantic Groups ---
        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)
            
            for c in range(self.num_cams):
                # Slice out the tokens for this specific camera and class
                cam_tokens = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor)
                
                # Split tokens into Coordinates and Visibility Predictor
                cam_kps = cam_tokens[..., :2]
                cam_vis_pred = cam_tokens[..., 2] if token_dim == 3 else None
                
                cam_mask = masks_5d[:, :, c, :, :]
                
                # --- A. Compute Mask Statistics ---
                binary_mask = (torch.abs(cam_mask - class_id) < 0.1).float()
                mass = binary_mask.sum(dim=(2, 3)) + 1e-6
                
                # GROUND TRUTH VISIBILITY (1.0 if mass > 10 pixels, else 0.0)
                is_visible = (mass > 10).float()

                cent_y_px = (binary_mask * y_grid).sum(dim=(2, 3)) / mass
                cent_x_px = (binary_mask * x_grid).sum(dim=(2, 3)) / mass
                
                target_cent_x = (cent_x_px / (W - 1)) * 2 - 1
                target_cent_y = (cent_y_px / (H - 1)) * 2 - 1
                target_centroid = torch.stack([target_cent_x, target_cent_y], dim=-1)

                target_radius_norm = torch.sqrt(mass / 3.14159) / W * 2.0 
                target_std = target_radius_norm * 0.8

                # --- B. Compute Keypoint Statistics ---
                pred_centroid = cam_kps.mean(dim=2)
                pred_std = (cam_kps - pred_centroid.unsqueeze(2)).norm(dim=-1).mean(dim=2)
                
                # --- C. MODIFIED LOSSES ---
                
                # 1. NEW: Visibility BCE Loss
                if self.use_visibility_loss and cam_vis_pred is not None:
                    # is_visible is [B, T]. We expand it to match cam_vis_pred [B, T, K]
                    is_visible_expanded = is_visible.unsqueeze(-1).expand_as(cam_vis_pred)
                    
                    # Binary Cross Entropy between the head's Sigmoid output and the GT mask
                    vis_loss = F.binary_cross_entropy(cam_vis_pred, is_visible_expanded, reduction='none')
                    total_visibility_loss += vis_loss.sum()
                    total_vis_elements += cam_vis_pred.numel()
                # 2. Centroid Loss (Masked by GT Visibility)
                if self.use_center_loss:
                    center_loss = F.mse_loss(pred_centroid, target_centroid, reduction='none').mean(dim=-1)
                    total_center_loss += (center_loss * is_visible).sum()
                
                # 3. Spread Loss (Masked by GT Visibility)
                if self.use_spread_loss:
                    spread_loss = F.mse_loss(pred_std, target_std, reduction='none')
                    total_spread_loss += (spread_loss * is_visible).sum()
                
                # 4. Diversity Loss (Masked by GT Visibility)
                if self.use_diversity_loss:
                    diff = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2) 
                    pairwise_dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
                    N = cam_kps.shape[2]
                    mask = 1.0 - torch.eye(N, device=keypoints.device).unsqueeze(0).unsqueeze(0)
                    pairwise_dist = pairwise_dist * mask + (1 - mask) * 999
                    min_dists, _ = pairwise_dist.min(dim=-1) 
                    min_separation = 0.05
                    violation = F.relu(min_separation - min_dists) 
                    diversity_loss = (violation ** 2).mean(dim=-1) 
                    total_diversity_loss += (diversity_loss * is_visible).sum()
                
                valid_items += is_visible.sum()

                # --- D. Rigidity ---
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
            
        if total_vis_elements > 0:
            total_visibility_loss /= total_vis_elements

        return (
            total_center_loss * self.center_weight,
            total_spread_loss * self.spread_weight,
            total_diversity_loss * self.diversity_weight,
            total_rigid_loss * self.rigid_weight,
            total_visibility_loss * self.visibility_weight # Return the 5th loss
        )


class GAPLossAdaptiveDiversity(nn.Module):
    """
    GAP loss variant with adaptive diversity threshold.

    Diversity threshold is computed from:
    1) image resolution term: alpha * (2 / min(H, W))
    2) object-size term: beta * target_radius_norm
    and then clamped between [min_separation, max_separation].
    """
    def __init__(self, num_cameras=2, horizon=2,
                 use_center_loss=True, use_spread_loss=True,
                 use_diversity_loss=True, use_rigid_loss=True, use_visibility_loss=True,
                 center_weight=0.3, spread_weight=0.5,
                 diversity_weight=2.0, rigid_weight=2.0, visibility_weight=1.0,
                 diversity_alpha=1.0, diversity_beta=0.35,
                 min_separation=0.01, max_separation=0.20):
        super().__init__()
        self.num_cams = num_cameras
        self.horizon = horizon
        self.use_center_loss = use_center_loss
        self.use_spread_loss = use_spread_loss
        self.use_diversity_loss = use_diversity_loss
        self.use_rigid_loss = use_rigid_loss
        self.use_visibility_loss = use_visibility_loss

        self.center_weight = center_weight
        self.spread_weight = spread_weight
        self.diversity_weight = diversity_weight
        self.rigid_weight = rigid_weight
        self.visibility_weight = visibility_weight

        self.diversity_alpha = diversity_alpha
        self.diversity_beta = diversity_beta
        self.min_separation = min_separation
        self.max_separation = max_separation

    def forward(self, keypoints, masks, id_to_kp_group):
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon

        token_dim = keypoints.shape[-1]

        if keypoints.dim() == 2:
            num_kps_per_cam = keypoints.shape[1] // (self.num_cams * token_dim)
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, token_dim)
        elif keypoints.dim() == 3:
            num_kps_per_cam = keypoints.shape[1] // self.num_cams
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, token_dim)
        elif keypoints.dim() == 4:
            num_kps_per_cam = keypoints.shape[2]
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, token_dim)
        else:
            raise ValueError(f"Unexpected keypoints shape: {keypoints.shape}")

        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)

        y_grid, x_grid = torch.meshgrid(
            torch.arange(H, device=keypoints.device),
            torch.arange(W, device=keypoints.device),
            indexing='ij'
        )

        total_center_loss = torch.tensor(0.0, device=keypoints.device)
        total_spread_loss = torch.tensor(0.0, device=keypoints.device)
        total_rigid_loss = torch.tensor(0.0, device=keypoints.device)
        total_diversity_loss = torch.tensor(0.0, device=keypoints.device)
        total_visibility_loss = torch.tensor(0.0, device=keypoints.device)

        valid_items = 0
        total_vis_elements = 0

        img_term = self.diversity_alpha * (2.0 / float(min(H, W)))

        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)

            for c in range(self.num_cams):
                cam_tokens = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor)
                cam_kps = cam_tokens[..., :2]
                cam_vis_pred = cam_tokens[..., 2] if token_dim == 3 else None

                cam_mask = masks_5d[:, :, c, :, :]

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

                pred_centroid = cam_kps.mean(dim=2)
                pred_std = (cam_kps - pred_centroid.unsqueeze(2)).norm(dim=-1).mean(dim=2)

                if self.use_visibility_loss and cam_vis_pred is not None:
                    is_visible_expanded = is_visible.unsqueeze(-1).expand_as(cam_vis_pred)
                    vis_loss = F.binary_cross_entropy(cam_vis_pred, is_visible_expanded, reduction='none')
                    total_visibility_loss += vis_loss.sum()
                    total_vis_elements += cam_vis_pred.numel()

                if self.use_center_loss:
                    center_loss = F.mse_loss(pred_centroid, target_centroid, reduction='none').mean(dim=-1)
                    total_center_loss += (center_loss * is_visible).sum()

                if self.use_spread_loss:
                    spread_loss = F.mse_loss(pred_std, target_std, reduction='none')
                    total_spread_loss += (spread_loss * is_visible).sum()

                if self.use_diversity_loss:
                    diff = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2)
                    pairwise_dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
                    N = cam_kps.shape[2]
                    mask = 1.0 - torch.eye(N, device=keypoints.device).unsqueeze(0).unsqueeze(0)
                    pairwise_dist = pairwise_dist * mask + (1 - mask) * 999
                    min_dists, _ = pairwise_dist.min(dim=-1)

                    min_separation = torch.clamp(
                        self.diversity_beta * target_radius_norm + img_term,
                        min=self.min_separation,
                        max=self.max_separation
                    ).unsqueeze(-1)

                    violation = F.relu(min_separation - min_dists)
                    diversity_loss = (violation ** 2).mean(dim=-1)
                    total_diversity_loss += (diversity_loss * is_visible).sum()

                valid_items += is_visible.sum()

                if self.horizon > 1 and self.use_rigid_loss:
                    diff_rigid = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2)
                    dist_mat = torch.sqrt((diff_rigid ** 2).sum(dim=-1) + 1e-6)
                    dist_t0 = dist_mat[:, 0]
                    dist_t1 = dist_mat[:, 1]
                    vis_both = is_visible[:, 0] * is_visible[:, 1]
                    delta = torch.abs(dist_t0 - dist_t1).mean(dim=(1, 2))
                    total_rigid_loss += (delta * vis_both).sum()

        if valid_items > 0:
            total_center_loss /= valid_items
            total_spread_loss /= valid_items
            total_diversity_loss /= valid_items
            total_rigid_loss /= (valid_items / self.horizon + 1e-6)

        if total_vis_elements > 0:
            total_visibility_loss /= total_vis_elements

        return (
            total_center_loss * self.center_weight,
            total_spread_loss * self.spread_weight,
            total_diversity_loss * self.diversity_weight,
            total_rigid_loss * self.rigid_weight,
            total_visibility_loss * self.visibility_weight
        )


class GAPLossCameraAwareAdaptiveDiversity(nn.Module):
    """
    GAP loss variant that can use camera-specific segmentation IDs.

     Supports two camera-aware override modes:
     1) camera_class_ids: one class ID per camera, applied to all groups.
     2) camera_class_id_map: per-group per-camera IDs, e.g.
         {canonical_id: [cam0_id, cam1_id, ...]}.
    """
    def __init__(self, num_cameras=2, horizon=2,
                 use_center_loss=True, use_spread_loss=True,
                 use_diversity_loss=True, use_rigid_loss=True, use_visibility_loss=True,
                 center_weight=0.3, spread_weight=0.5,
                 diversity_weight=2.0, rigid_weight=2.0, visibility_weight=1.0,
                 diversity_alpha=1.0, diversity_beta=0.35,
                 min_separation=0.01, max_separation=0.20,
                 camera_class_ids: Optional[Sequence[int]] = None,
                 camera_class_id_map: Optional[Dict[int, Sequence[int]]] = None):
        super().__init__()
        self.num_cams = num_cameras
        self.horizon = horizon
        self.use_center_loss = use_center_loss
        self.use_spread_loss = use_spread_loss
        self.use_diversity_loss = use_diversity_loss
        self.use_rigid_loss = use_rigid_loss
        self.use_visibility_loss = use_visibility_loss

        self.center_weight = center_weight
        self.spread_weight = spread_weight
        self.diversity_weight = diversity_weight
        self.rigid_weight = rigid_weight
        self.visibility_weight = visibility_weight

        self.diversity_alpha = diversity_alpha
        self.diversity_beta = diversity_beta
        self.min_separation = min_separation
        self.max_separation = max_separation

        if camera_class_ids is not None:
            if len(camera_class_ids) != self.num_cams:
                raise ValueError(
                    f"camera_class_ids must have length {self.num_cams}, got {len(camera_class_ids)}"
                )
            self.camera_class_ids = [int(class_id) for class_id in camera_class_ids]
        else:
            self.camera_class_ids = None

        if camera_class_id_map is not None:
            parsed_map = {}
            for class_id, per_cam_ids in camera_class_id_map.items():
                if len(per_cam_ids) != self.num_cams:
                    raise ValueError(
                        f"camera_class_id_map[{class_id}] must have length {self.num_cams}, got {len(per_cam_ids)}"
                    )
                parsed_map[int(class_id)] = [int(cam_id) for cam_id in per_cam_ids]
            self.camera_class_id_map = parsed_map
        else:
            self.camera_class_id_map = None

    def _resolve_class_id(self, class_id, camera_index):
        if self.camera_class_id_map is not None and int(class_id) in self.camera_class_id_map:
            return self.camera_class_id_map[int(class_id)][camera_index]
        if self.camera_class_ids is None:
            return class_id
        return self.camera_class_ids[camera_index]

    def forward(self, keypoints, masks, id_to_kp_group):
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon

        token_dim = keypoints.shape[-1]

        if keypoints.dim() == 2:
            num_kps_per_cam = keypoints.shape[1] // (self.num_cams * token_dim)
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, token_dim)
        elif keypoints.dim() == 3:
            num_kps_per_cam = keypoints.shape[1] // self.num_cams
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, token_dim)
        elif keypoints.dim() == 4:
            num_kps_per_cam = keypoints.shape[2]
            kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, token_dim)
        else:
            raise ValueError(f"Unexpected keypoints shape: {keypoints.shape}")

        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)

        y_grid, x_grid = torch.meshgrid(
            torch.arange(H, device=keypoints.device),
            torch.arange(W, device=keypoints.device),
            indexing='ij'
        )

        total_center_loss = torch.tensor(0.0, device=keypoints.device)
        total_spread_loss = torch.tensor(0.0, device=keypoints.device)
        total_rigid_loss = torch.tensor(0.0, device=keypoints.device)
        total_diversity_loss = torch.tensor(0.0, device=keypoints.device)
        total_visibility_loss = torch.tensor(0.0, device=keypoints.device)

        valid_items = 0
        total_vis_elements = 0

        img_term = self.diversity_alpha * (2.0 / float(min(H, W)))

        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)

            for c in range(self.num_cams):
                camera_class_id = self._resolve_class_id(class_id, c)

                cam_tokens = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor)
                cam_kps = cam_tokens[..., :2]
                cam_vis_pred = cam_tokens[..., 2] if token_dim == 3 else None

                cam_mask = masks_5d[:, :, c, :, :]

                binary_mask = (torch.abs(cam_mask - camera_class_id) < 0.1).float()
                mass = binary_mask.sum(dim=(2, 3)) + 1e-6
                is_visible = (mass > 10).float()

                cent_y_px = (binary_mask * y_grid).sum(dim=(2, 3)) / mass
                cent_x_px = (binary_mask * x_grid).sum(dim=(2, 3)) / mass

                target_cent_x = (cent_x_px / (W - 1)) * 2 - 1
                target_cent_y = (cent_y_px / (H - 1)) * 2 - 1
                target_centroid = torch.stack([target_cent_x, target_cent_y], dim=-1)

                target_radius_norm = torch.sqrt(mass / 3.14159) / W * 2.0
                target_std = target_radius_norm * 0.8

                pred_centroid = cam_kps.mean(dim=2)
                pred_std = (cam_kps - pred_centroid.unsqueeze(2)).norm(dim=-1).mean(dim=2)

                if self.use_visibility_loss and cam_vis_pred is not None:
                    is_visible_expanded = is_visible.unsqueeze(-1).expand_as(cam_vis_pred)
                    vis_loss = F.binary_cross_entropy(cam_vis_pred, is_visible_expanded, reduction='none')
                    total_visibility_loss += vis_loss.sum()
                    total_vis_elements += cam_vis_pred.numel()

                if self.use_center_loss:
                    center_loss = F.mse_loss(pred_centroid, target_centroid, reduction='none').mean(dim=-1)
                    total_center_loss += (center_loss * is_visible).sum()

                if self.use_spread_loss:
                    spread_loss = F.mse_loss(pred_std, target_std, reduction='none')
                    total_spread_loss += (spread_loss * is_visible).sum()

                if self.use_diversity_loss:
                    diff = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2)
                    pairwise_dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
                    N = cam_kps.shape[2]
                    mask = 1.0 - torch.eye(N, device=keypoints.device).unsqueeze(0).unsqueeze(0)
                    pairwise_dist = pairwise_dist * mask + (1 - mask) * 999
                    min_dists, _ = pairwise_dist.min(dim=-1)

                    min_separation = torch.clamp(
                        self.diversity_beta * target_radius_norm + img_term,
                        min=self.min_separation,
                        max=self.max_separation
                    ).unsqueeze(-1)

                    violation = F.relu(min_separation - min_dists)
                    diversity_loss = (violation ** 2).mean(dim=-1)
                    total_diversity_loss += (diversity_loss * is_visible).sum()

                valid_items += is_visible.sum()

                if self.horizon > 1 and self.use_rigid_loss:
                    diff_rigid = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2)
                    dist_mat = torch.sqrt((diff_rigid ** 2).sum(dim=-1) + 1e-6)
                    dist_t0 = dist_mat[:, 0]
                    dist_t1 = dist_mat[:, 1]
                    vis_both = is_visible[:, 0] * is_visible[:, 1]
                    delta = torch.abs(dist_t0 - dist_t1).mean(dim=(1, 2))
                    total_rigid_loss += (delta * vis_both).sum()

        if valid_items > 0:
            total_center_loss /= valid_items
            total_spread_loss /= valid_items
            total_diversity_loss /= valid_items
            total_rigid_loss /= (valid_items / self.horizon + 1e-6)

        if total_vis_elements > 0:
            total_visibility_loss /= total_vis_elements

        return (
            total_center_loss * self.center_weight,
            total_spread_loss * self.spread_weight,
            total_diversity_loss * self.diversity_weight,
            total_rigid_loss * self.rigid_weight,
            total_visibility_loss * self.visibility_weight
        )