"""GAP geometric losses.

Paper (arXiv 2605.15836, Sec. 3):
    L_GAP = lambda_c * L_center + lambda_s * L_spread + lambda_d * L_div
with lambda_c = 0.3, lambda_s = 0.5, lambda_d = 2.0 and delta_min = 0.15
(normalized image coordinates in [-1, 1]).

An optional temporal rigidity term (L_rigid) is kept for experimentation but is
disabled by default and was not used for the paper results.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class GAPLoss(nn.Module):
    """GAP push-pull geometric loss applied per entity keypoint subset and camera."""

    def __init__(
        self,
        num_cameras: int = 2,
        horizon: int = 2,
        use_center_loss: bool = True,
        use_spread_loss: bool = True,
        use_diversity_loss: bool = True,
        use_rigid_loss: bool = False,
        center_weight: float = 0.3,
        spread_weight: float = 0.5,
        diversity_weight: float = 2.0,
        rigid_weight: float = 2.0,
        diversity_margin: float = 0.15,
        spread_scale: float = 0.8,
    ):
        super().__init__()
        self.num_cams = num_cameras
        self.horizon = horizon
        self.use_center_loss = use_center_loss
        self.use_spread_loss = use_spread_loss
        self.use_diversity_loss = use_diversity_loss
        self.use_rigid_loss = use_rigid_loss
        self.center_weight = center_weight
        self.spread_weight = spread_weight
        self.diversity_weight = diversity_weight
        self.rigid_weight = rigid_weight
        self.diversity_margin = diversity_margin
        self.spread_scale = spread_scale

    def forward(
        self,
        keypoints: torch.Tensor,
        masks: torch.Tensor,
        id_to_kp_group: Dict[int, list],
    ):
        b_flat = keypoints.shape[0]
        batch_size = b_flat // self.horizon
        token_dim = keypoints.shape[-1]

        if keypoints.dim() == 2:
            num_kps_per_cam = keypoints.shape[1] // (self.num_cams * 2)
            kps_5d = keypoints.view(
                batch_size, self.horizon, self.num_cams, num_kps_per_cam, 2
            )
        elif keypoints.dim() == 3:
            num_kps_per_cam = keypoints.shape[1] // self.num_cams
            kps_5d = keypoints.view(
                batch_size, self.horizon, self.num_cams, num_kps_per_cam, token_dim
            )
        elif keypoints.dim() == 4:
            num_kps_per_cam = keypoints.shape[2]
            kps_5d = keypoints.view(
                batch_size, self.horizon, self.num_cams, num_kps_per_cam, token_dim
            )
        else:
            raise ValueError(f"Unexpected keypoints shape: {keypoints.shape}")

        h, w = masks.shape[-2:]
        masks_5d = masks.view(batch_size, self.horizon, self.num_cams, h, w)
        y_grid, x_grid = torch.meshgrid(
            torch.arange(h, device=keypoints.device),
            torch.arange(w, device=keypoints.device),
            indexing="ij",
        )

        total_center = torch.tensor(0.0, device=keypoints.device)
        total_spread = torch.tensor(0.0, device=keypoints.device)
        total_diversity = torch.tensor(0.0, device=keypoints.device)
        total_rigid = torch.tensor(0.0, device=keypoints.device)
        valid_items = 0.0

        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx = torch.tensor(kp_indices, device=keypoints.device)
            for cam in range(self.num_cams):
                cam_kps = kps_5d[:, :, cam, :, :2].index_select(2, kp_idx)
                cam_mask = masks_5d[:, :, cam, :, :]

                binary_mask = (torch.abs(cam_mask - class_id) < 0.1).float()
                mass = binary_mask.sum(dim=(2, 3)) + 1e-6
                is_visible = (mass > 10).float()

                cent_y = (binary_mask * y_grid).sum(dim=(2, 3)) / mass
                cent_x = (binary_mask * x_grid).sum(dim=(2, 3)) / mass
                target_cent = torch.stack(
                    [(cent_x / (w - 1)) * 2 - 1, (cent_y / (h - 1)) * 2 - 1], dim=-1
                )
                # sigma_target = spread_scale * sqrt(A / pi), converted to [-1, 1] coords
                target_std = torch.sqrt(mass / torch.pi) / w * 2.0 * self.spread_scale

                pred_cent = cam_kps.mean(dim=2)
                pred_std = (cam_kps - pred_cent.unsqueeze(2)).norm(dim=-1).mean(dim=2)

                if self.use_center_loss:
                    # ||p_bar - c||^2 (squared L2 over x, y), as in the paper
                    center_loss = ((pred_cent - target_cent) ** 2).sum(dim=-1)
                    total_center += (center_loss * is_visible).sum()

                if self.use_spread_loss:
                    spread_loss = F.mse_loss(pred_std, target_std, reduction="none")
                    total_spread += (spread_loss * is_visible).sum()

                if self.use_diversity_loss:
                    diff = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2)
                    pairwise = torch.sqrt((diff**2).sum(dim=-1) + 1e-6)
                    n_kps = cam_kps.shape[2]
                    eye = 1.0 - torch.eye(n_kps, device=keypoints.device).unsqueeze(0).unsqueeze(0)
                    pairwise = pairwise * eye + (1 - eye) * 999
                    min_dists, _ = pairwise.min(dim=-1)
                    violation = F.relu(self.diversity_margin - min_dists) ** 2
                    total_diversity += (violation.mean(dim=-1) * is_visible).sum()

                valid_items += is_visible.sum()

                if self.horizon > 1 and self.use_rigid_loss:
                    diff_rigid = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2)
                    dist = torch.sqrt((diff_rigid**2).sum(dim=-1) + 1e-6)
                    vis_both = is_visible[:, 0] * is_visible[:, 1]
                    delta = torch.abs(dist[:, 0] - dist[:, 1]).mean(dim=(1, 2))
                    total_rigid += (delta * vis_both).sum()

        if valid_items > 0:
            total_center /= valid_items
            total_spread /= valid_items
            total_diversity /= valid_items
            total_rigid /= valid_items / self.horizon + 1e-6

        center = total_center * self.center_weight
        spread = total_spread * self.spread_weight
        diversity = total_diversity * self.diversity_weight
        rigid = total_rigid * self.rigid_weight
        total = center + spread + diversity + rigid
        return total, center, spread, diversity, rigid
