import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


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

        if self.pos_grid.shape[0] != H * W:
            device = features.device
            pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, W), np.linspace(-1.0, 1.0, H))
            pos_x = torch.from_numpy(pos_x.reshape(H * W, 1)).float().to(device)
            pos_y = torch.from_numpy(pos_y.reshape(H * W, 1)).float().to(device)
            self.pos_grid = torch.cat([pos_x, pos_y], dim=1)
            self._in_h, self._in_w = H, W

        expected_xy = attention @ self.pos_grid
        feature_keypoints = expected_xy.view(B, C, 2)

        if eval_mode:
            self.latest_attention = attention.view(B, C, H, W).detach().cpu()

            x_grid = self.pos_grid[:, 0].view(1, 1, -1)
            y_grid = self.pos_grid[:, 1].view(1, 1, -1)

            expected_x = feature_keypoints[:, :, 0].unsqueeze(-1)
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
            return feature_keypoints, attention.view(B, C, H, W)
        return feature_keypoints
