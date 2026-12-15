import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from diffusion_policy.spatial_softmax import SpatialSoftmax
except ImportError:
    from spatial_softmax import SpatialSoftmax

try:
    from diffusion_policy.afa import AttentionPoolLatent
except ImportError:
    from afa import AttentionPoolLatent


def make_mlp(dim_in, dims, last_act=False, use_layer_norm=False):
    layers = []
    current_dim = dim_in
    for i, dim_out in enumerate(dims):
        layers.append(nn.Linear(current_dim, dim_out))

        if i == len(dims) - 1:
            if use_layer_norm:
                layers.append(nn.LayerNorm(dim_out))
            if last_act:
                layers.append(nn.ReLU())
        else:
            layers.append(nn.ReLU())

        current_dim = dim_out
    return nn.Sequential(*layers)


def should_freeze_adapter_param(param_name: str, spatial_softmax_strategy: str) -> bool:
    """Return True if this parameter should be frozen when freeze_adapters=True."""
    if param_name.startswith(("fc.", "kp_embedding.", "transformer.")):
        return False
    return True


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
        use_post_adapter=False,
        use_transformer=True,
        transformer_num_heads=4,
        transformer_hidden_dim=128,
        transformer_num_layers=1,
        last_act=False,
        use_layer_norm=False,
        **_,
    ):
        super().__init__()

        self.target_map_size = target_map_size
        self.use_spatial_softmax = use_spatial_softmax
        self.feature_dim = feature_dim
        self.out_dim = out_dim
        self.decoder = None
        self.raw_token_dim = 2

        if not use_spatial_softmax:
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            mlp_in_dim = self.feature_dim
        elif spatial_softmax_strategy == "vanilla":
            pool_input_channels = spatial_softmax_num_keypoints
            self.decoder = nn.Sequential(
                nn.Conv2d(self.feature_dim, 256, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(256, pool_input_channels, kernel_size=1),
            )
            self.pool = SpatialSoftmax(
                input_shape=(pool_input_channels, *self.target_map_size),
                num_kp=None if not use_post_adapter else spatial_softmax_num_keypoints,
                temperature=temperature,
            )
            mlp_in_dim = spatial_softmax_num_keypoints * self.raw_token_dim
        elif spatial_softmax_strategy == "afa":
            self.pool = AttentionPoolLatent(
                in_features=self.feature_dim,
                out_features=self.feature_dim,
                num_heads=afa_num_heads,
            )
            mlp_in_dim = self.feature_dim
        else:
            raise ValueError(
                f"Unsupported spatial_softmax_strategy {spatial_softmax_strategy!r}. "
                "Use 'vanilla' or 'afa'."
            )

        self.use_transformer = use_transformer
        if use_transformer and spatial_softmax_strategy == "vanilla":
            self.kp_embedding = nn.Linear(self.raw_token_dim, transformer_hidden_dim)
            transformer_layer = nn.TransformerEncoderLayer(
                d_model=transformer_hidden_dim,
                nhead=transformer_num_heads,
                dim_feedforward=transformer_hidden_dim * 4,
                batch_first=True,
                dropout=0.1,
            )
            self.transformer = nn.TransformerEncoder(
                transformer_layer,
                num_layers=transformer_num_layers,
            )
            mlp_in_dim = spatial_softmax_num_keypoints * transformer_hidden_dim

        self.fc = make_mlp(mlp_in_dim, [out_dim], last_act=last_act, use_layer_norm=use_layer_norm)

    def freeze_backbone_func(self):
        pass

    def _forward_to_out_flat(
        self,
        feature_map,
        segmentation_map=None,
        eval_mode=False,
        return_heatmaps=False,
    ):
        del segmentation_map
        extracted_keypoints = None
        heatmaps = None

        if isinstance(self.pool, SpatialSoftmax):
            pool_input = self.decoder(feature_map) if self.decoder is not None else feature_map
            if pool_input.shape[2:] != self.target_map_size:
                pool_input = F.interpolate(
                    pool_input.float(), size=self.target_map_size, mode="bilinear", align_corners=False
                )
            if return_heatmaps:
                out, heatmaps = self.pool(pool_input, eval_mode=eval_mode, return_heatmaps=True)
                extracted_keypoints = out
            else:
                out = self.pool(pool_input, eval_mode=eval_mode)

        elif isinstance(self.pool, AttentionPoolLatent):
            tokens = feature_map.flatten(2).transpose(1, 2)
            B, H, W = feature_map.shape[0], feature_map.shape[2], feature_map.shape[3]
            out, attn = self.pool(tokens)
            if eval_mode:
                attn_mh = attn.mean(dim=1).reshape(B, -1, H, W)
                self.pool.latest_attention = attn_mh.detach().cpu()
            elif getattr(self.pool, "latest_attention", None) is not None:
                self.pool.latest_attention = None
        else:
            out = self.pool(feature_map)

        if self.use_transformer and isinstance(self.pool, SpatialSoftmax):
            kp_tokens = self.kp_embedding(out)
            transformer_out = self.transformer(kp_tokens)
            out_flat = transformer_out.flatten(1)
        else:
            out_flat = out.flatten(1)
        return out_flat, extracted_keypoints, heatmaps

    def forward_pre_mlp(
        self,
        feature_map,
        segmentation_map=None,
        eval_mode=False,
    ):
        out_flat, _, _ = self._forward_to_out_flat(
            feature_map,
            segmentation_map=segmentation_map,
            eval_mode=eval_mode,
            return_heatmaps=False,
        )
        return out_flat

    def forward(
        self,
        feature_map,
        segmentation_map=None,
        return_features=False,
        eval_mode=False,
        return_heatmaps=False,
    ):
        out_flat, extracted_keypoints, heatmaps = self._forward_to_out_flat(
            feature_map,
            segmentation_map=segmentation_map,
            eval_mode=eval_mode,
            return_heatmaps=return_heatmaps,
        )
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
