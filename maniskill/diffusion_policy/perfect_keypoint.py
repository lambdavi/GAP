
from torch import nn
import torch
class PerfectKeypointEncoder(nn.Module):
    def __init__(self, num_objects=3, use_pca=True, noise_std=0.0, virtual_anchor=False, max_pixels=128*128):
        super().__init__()
        self.num_objects = num_objects
        self.use_pca = use_pca
        self.noise_std = noise_std
        self.virtual_anchor = virtual_anchor
        
        # Define Dimensions
        # Standard: [cx, cy, (vx, vy), vis]
        # Virtual Anchor: [(vx, vy), vis] -> Removes cx, cy
        
        raw_node_dim = 3 if use_pca else 1 # Dimension of (vx, vy, vis) or (vis)
        
        if self.virtual_anchor:
            self.node_feat_dim = raw_node_dim # We ONLY keep orientation/vis
        else:
            self.node_feat_dim = 2 + raw_node_dim # We keep cx, cy + others

        node_dim = num_objects * self.node_feat_dim
        edge_dim = (num_objects - 1) * 3 
        self.output_dim = node_dim + edge_dim
        
        # Coordinate grids for PCA calculation (built once to save speed)
        # Assuming 128x128 images. Adjust if needed.
        y_grid, x_grid = torch.meshgrid(
            torch.arange(128), torch.arange(128), indexing='ij'
        )
        # Normalize to [-1, 1] range immediately
        self.register_buffer('pos_x', (x_grid.float() / 64.0) - 1.0)
        self.register_buffer('pos_y', (y_grid.float() / 64.0) - 1.0)

    def forward(self, masks, eval_mode=False):
        """
        masks: (B, Num_Objects, H, W)
        Returns: (B, Output_Dim)
        """
        B, N, H, W = masks.shape
        
        # --- 1. Extract Nodes (Vectorized) ---
        
        # 1. Visibility Check
        mask_sum = masks.sum(dim=(-1, -2)) # (B, N)
        vis_mask = mask_sum >= 5 # (B, N)
        
        # Avoid division by zero
        mask_sum_safe = mask_sum + 1e-6
        weights = masks / mask_sum_safe.unsqueeze(-1).unsqueeze(-1) # (B, N, H, W)
        
        # 2. Centroid (Mean)
        # pos_x, pos_y: (H, W) -> (1, 1, H, W)
        pos_x_expanded = self.pos_x.unsqueeze(0).unsqueeze(0)
        pos_y_expanded = self.pos_y.unsqueeze(0).unsqueeze(0)
        
        c_x = (pos_x_expanded * weights).sum(dim=(-1, -2)) # (B, N)
        c_y = (pos_y_expanded * weights).sum(dim=(-1, -2)) # (B, N)
        
        # Apply visibility mask
        vis_float = vis_mask.float()
        c_x = c_x * vis_float
        c_y = c_y * vis_float
        
        if self.use_pca:
            # 3. Orientation (PCA via Covariance)
            # Center the grid around the centroid
            # c_x: (B, N) -> (B, N, 1, 1)
            diff_x = (pos_x_expanded - c_x.unsqueeze(-1).unsqueeze(-1)) * masks
            diff_y = (pos_y_expanded - c_y.unsqueeze(-1).unsqueeze(-1)) * masks
            
            # Covariance Matrix components
            cov_xx = (diff_x * diff_x).sum(dim=(-1, -2)) / mask_sum_safe
            cov_yy = (diff_y * diff_y).sum(dim=(-1, -2)) / mask_sum_safe
            cov_xy = (diff_x * diff_y).sum(dim=(-1, -2)) / mask_sum_safe
            
            # Eigen decomposition
            delta = torch.sqrt((cov_xx - cov_yy)**2 + 4 * cov_xy**2 + 1e-6)
            eig_val_1 = (cov_xx + cov_yy + delta) / 2
            
            denom = torch.sqrt(cov_xy**2 + (eig_val_1 - cov_xx)**2 + 1e-6)
            v_x = cov_xy / denom
            v_y = (eig_val_1 - cov_xx) / denom
            
            # 4. Handle 180-degree ambiguity
            flip = v_x < 0
            v_x = torch.where(flip, -v_x, v_x)
            v_y = torch.where(flip, -v_y, v_y)
            
            v_x = v_x * vis_float
            v_y = v_y * vis_float
            
            # Stack nodes: (B, N, 5)
            # [c_x, c_y, v_x, v_y, vis]
            nodes = torch.stack([c_x, c_y, v_x, v_y, vis_float], dim=-1)
            
            if self.training and self.noise_std > 0.0 and not eval_mode:
                # Add noise to coordinates and vectors (but not visibility)
                noise = torch.randn_like(nodes[:, :, :4]) * self.noise_std
                nodes[:, :, :4] = nodes[:, :, :4] + noise
            
            # Output Nodes Logic
            if self.virtual_anchor:
                # Remove c_x, c_y (indices 0, 1). Keep [v_x, v_y, vis]
                nodes_out = nodes[:, :, 2:] 
            else:
                nodes_out = nodes # Keep everything
                
        else:
            # Stack nodes: (B, N, 3)
            # [c_x, c_y, vis]
            nodes = torch.stack([c_x, c_y, vis_float], dim=-1)
            
            if self.training and self.noise_std > 0.0 and not eval_mode:
                # Add noise to coordinates (but not visibility)
                noise = torch.randn_like(nodes[:, :, :2]) * self.noise_std
                nodes[:, :, :2] = nodes[:, :, :2] + noise
            
            # Output Nodes Logic
            if self.virtual_anchor:
                # Remove c_x, c_y. Keep [vis]
                nodes_out = nodes[:, :, 2:]
            else:
                nodes_out = nodes
        
        # --- 2. Extract Edges (Graph Features) ---
        gripper_pos = nodes[:, 0, :2] # (B, 2)
        target_pos = nodes[:, 1:, :2] # (B, N-1, 2)
        
        # A. Joint Visibility
        # Last channel is visibility
        gripper_vis = nodes[:, 0, -1] # (B,)
        target_vis = nodes[:, 1:, -1] # (B, N-1)
        joint_vis = gripper_vis.unsqueeze(1) * target_vis # (B, N-1)
        
        # B. Distance Vector
        d_x = (target_pos[:, :, 0] - gripper_pos[:, 0].unsqueeze(1)) * joint_vis
        d_y = (target_pos[:, :, 1] - gripper_pos[:, 1].unsqueeze(1)) * joint_vis
        
        # C. Midpoint - REMOVED to avoid absolute coordinates
        # m_x = ((target_pos[:, :, 0] + gripper_pos[:, 0].unsqueeze(1)) / 2) * joint_vis
        # m_y = ((target_pos[:, :, 1] + gripper_pos[:, 1].unsqueeze(1)) / 2) * joint_vis
        
        # Stack edges: (B, N-1, 3)
        edges = torch.stack([d_x, d_y, joint_vis], dim=-1)
        
        # --- 3. Concatenate Everything ---
        # Flatten Nodes: (B, N*node_feat_dim)
        flat_nodes = nodes_out.reshape(B, -1)
        # Flatten Edges: (B, (N-1)*3)
        flat_edges = edges.reshape(B, -1)
        
        return torch.cat([flat_nodes, flat_edges], dim=1)

class PerfectKeypointBackbone(nn.Module):
    def __init__(self, pk_type="per_id", use_pca=True, noise_std=0.0, virtual_anchor=False):
        super().__init__()
        self.pk_type = pk_type
        
        if pk_type == "per_id":
            # Target IDs: 10-13 (Gripper parts), 18 (CubeA), 19 (CubeB)
            self.target_ids = [10, 11, 12, 13, 18, 19]
            num_objects = 6
        elif pk_type == "grouped_gripper":
            # Target IDs: [10,11,12,13] (Gripper), 18 (CubeA), 19 (CubeB)
            # We will handle the grouping in forward
            self.target_ids = ["gripper", 18, 19]
            num_objects = 3
        else:
            raise ValueError(f"Unknown pk_type: {pk_type}")
            
        self.encoder = PerfectKeypointEncoder(num_objects=num_objects, use_pca=use_pca, noise_std=noise_std, virtual_anchor=virtual_anchor)
        self.out_dim = self.encoder.output_dim

    def forward(self, x, eval_mode=False):
        # x: (B, C, H, W)
        # Assume segmentation is the last channel
        seg = x[:, -1, :, :] # (B, H, W)
        
        masks = []
        if self.pk_type == "per_id":
            for tid in self.target_ids:
                masks.append((seg == tid).float())
        elif self.pk_type == "grouped_gripper":
            # Gripper (IDs 10-13)
            gripper_mask = ((seg >= 10) & (seg <= 13)).float()
            masks.append(gripper_mask)
            # Cube A
            masks.append((seg == 18).float())
            # Cube B
            masks.append((seg == 19).float())

        masks = torch.stack(masks, dim=1) # (B, N, H, W)
        return self.encoder(masks, eval_mode=eval_mode)
