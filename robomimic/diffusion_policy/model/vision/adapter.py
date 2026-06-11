import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion_policy.model.vision.spatial_softmax import SpatialSoftmax
from diffusion_policy.model.vision.afa import AttentionPoolLatent


def make_mlp(dim_in, dims, last_act=False, use_layer_norm=False):
    layers = []
    current_dim = dim_in
    for i, dim_out in enumerate(dims):
        layers.append(nn.Linear(current_dim, dim_out))
        is_last = i == len(dims) - 1
        if is_last:
            if use_layer_norm:
                layers.append(nn.LayerNorm(dim_out))
            if last_act:
                layers.append(nn.ReLU())
        else:
            layers.append(nn.ReLU())
        current_dim = dim_out
    return nn.Sequential(*layers)


class CameraPostAdapter(nn.Module):
    def __init__(
        self,
        feature_dim,
        out_dim,
        use_spatial_softmax=True,
        spatial_softmax_strategy="vanilla",
        spatial_softmax_num_keypoints=32,
        temperature=1.0,
        afa_num_heads=12,
        target_map_size=(32, 32),
        last_act=False,
        use_layer_norm=False,
    ):
        super().__init__()
        self.target_map_size = target_map_size
        self.out_dim = out_dim
        self.decoder = None
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        mlp_in_dim = feature_dim

        if use_spatial_softmax and spatial_softmax_strategy == "vanilla":
            self.decoder = nn.Sequential(
                nn.Conv2d(feature_dim, 256, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(256, spatial_softmax_num_keypoints, kernel_size=1),
            )
            self.pool = SpatialSoftmax(
                input_shape=(spatial_softmax_num_keypoints, *target_map_size),
                num_kp=None,
                temperature=temperature,
            )
            mlp_in_dim = spatial_softmax_num_keypoints * 2
        elif use_spatial_softmax and spatial_softmax_strategy == "afa":
            self.pool = AttentionPoolLatent(
                in_features=feature_dim,
                out_features=feature_dim,
                num_heads=afa_num_heads,
            )
            mlp_in_dim = feature_dim

        self.fc = make_mlp(mlp_in_dim, [out_dim], last_act=last_act, use_layer_norm=use_layer_norm)

    def forward(self, feature_map, segmentation_map=None, return_features=False, eval_mode=False, return_heatmaps=False):
        del segmentation_map  # reserved for future parity extension
        extracted_keypoints = None
        heatmaps = None

        if isinstance(self.pool, SpatialSoftmax):
            pool_input = self.decoder(feature_map) if self.decoder is not None else feature_map
            if pool_input.shape[2:] != self.target_map_size:
                pool_input = F.interpolate(pool_input, size=self.target_map_size, mode="bilinear", align_corners=False)
            if return_heatmaps:
                out, heatmaps = self.pool(pool_input, eval_mode=eval_mode, return_heatmaps=True)
                extracted_keypoints = out
            else:
                out = self.pool(pool_input, eval_mode=eval_mode)
        elif isinstance(self.pool, AttentionPoolLatent):
            tokens = feature_map.flatten(2).transpose(1, 2)
            out, attn = self.pool(tokens)
            if eval_mode:
                bsz, _, h, w = feature_map.shape
                self.pool.latest_attention = attn.mean(dim=1).reshape(bsz, -1, h, w).detach().cpu()
        else:
            pooled = self.pool(feature_map)
            out = pooled.flatten(1)

        out_flat = out.flatten(1)
        action = self.fc(out_flat)
        ret = [action]
        if return_features:
            ret.append(feature_map)
        if return_heatmaps:
            ret.append(extracted_keypoints if extracted_keypoints is not None else out_flat)
            ret.append(heatmaps)
        if len(ret) == 1:
            return ret[0]
        return tuple(ret)
