import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from diffusion_policy.spatial_softmax import (
        SpatialSoftmax, 
        GaussianSpatialSoftmax, 
        SpatialSoftmaxWithFeatures, 
        SpatialSoftmaxWithSegmentationV2 as SpatialSoftmaxWithSegmentation,
        TopologicalSpatialSoftmax,
        AFATopologicalSpatialSoftmax,
        AFAObjectTokenizer,
        AFAObjectTokenizerV2,
        AFADustbinObjectTokenizerV2,
        AFADustbinObjectTokenizer,
        AFADustbinSpatialSoftmax,
        SpatialSoftmaxWithVisibility
    )
except ImportError:
    print("Warning: diffusion_policy.spatial_softmax not found. SpatialSoftmax variants will be placeholders.")
    from spatial_softmax import SpatialSoftmax, GaussianSpatialSoftmax, SpatialSoftmaxWithFeatures, SpatialSoftmaxWithSegmentation, TopologicalSpatialSoftmax, AFATopologicalSpatialSoftmax, AFAObjectTokenizer, AFAObjectTokenizerV2, AFADustbinObjectTokenizerV2, AFADustbinObjectTokenizer, AFADustbinSpatialSoftmax, SpatialSoftmaxWithVisibility

try:
    from diffusion_policy.afa import AttentionPoolLatent, AFADecoder
except ImportError:
    from afa import AttentionPoolLatent, AFADecoder

"""def make_mlp(dim_in, dims, last_act=None):
    layers = []
    current_dim = dim_in
    for dim_out in dims:
        layers.append(nn.Linear(current_dim, dim_out))
        if last_act:
            if last_act == "relu":
                layers.append(nn.ReLU())
            else:
                layers.append()
        current_dim = dim_out
    return nn.Sequential(*layers)
"""

def make_mlp(dim_in, dims, last_act=False, use_layer_norm=False):
    """
    Safely constructs an MLP for conditioning vectors.
    - Applies ReLU to all hidden layers.
    - Applies LayerNorm to the final output if use_layer_norm=True.
    - Leaves the final layer linear unless last_act=True.
    """
    layers = []
    current_dim = dim_in
    for i, dim_out in enumerate(dims):
        layers.append(nn.Linear(current_dim, dim_out))
        
        # Check if we are at the final layer
        if i == len(dims) - 1:
            if use_layer_norm:
                layers.append(nn.LayerNorm(dim_out))
            if last_act:
                layers.append(nn.ReLU())
        else:
            # Hidden layers always get ReLU
            layers.append(nn.ReLU()) 
            
        current_dim = dim_out
    return nn.Sequential(*layers)


def should_freeze_adapter_param(param_name: str, spatial_softmax_strategy: str) -> bool:
    """
    When training with freeze_adapters=True, return True if this parameter should be frozen
    (requires_grad cleared). Return False for heads/layers that must stay trainable.
    """
    if param_name.startswith(("fc.", "kp_embedding.", "transformer.")):
        return False
    if spatial_softmax_strategy == "visibility" and param_name.startswith("pool.vis_head."):
        return False
    if spatial_softmax_strategy == "afa_topological":
        # GAP pretrain calibrates cross-attn "eyes" to segmentation; keep them frozen on small demos.
        # Also trainable (handled above, before this block): fc., kp_embedding., transformer.
        # Below: value projection + topological fusion ("body") inside pool.
        _afa_trainable = (
            "pool.v.",
            "pool.coord_encoder.",
            "pool.semantic_encoder.",
            "pool.relational_transformer.",
        )
        if param_name.startswith(_afa_trainable):
            return False
        _afa_frozen_eyes = ("pool.q.", "pool.q_norm.", "pool.k.", "pool.k_norm.")
        if param_name == "pool.latent" or param_name.startswith(_afa_frozen_eyes):
            return True
        if param_name.startswith("pool."):
            return True
    if spatial_softmax_strategy in ("afa_object", "afa_object_v2", "afa_db_object", "afa_db_object_v2"):
        _afa_trainable = (
            "pool.v.",
            "pool.token_fusion.",
            "pool.coord_encoder.",
            "pool.semantic_encoder.",
            "pool.img_pos_embed",
            "pool.query_pos_proj.",
        )
        if param_name.startswith(_afa_trainable) or param_name == "pool.dustbin_logit":
            return False
        _afa_frozen_eyes = ("pool.q.", "pool.q_norm.", "pool.k.", "pool.k_norm.")
        if param_name == "pool.latent" or param_name.startswith(_afa_frozen_eyes):
            return True
        if param_name.startswith("pool."):
            return True
    if spatial_softmax_strategy == "afa_spatial":
        if param_name.startswith(("decoder.v.", "decoder.out_proj.")):
            return False
    if spatial_softmax_strategy == "afa_db_spatial":
        if param_name == "pool.dustbin_logit":
            return False
        _eyes = ("pool.q.", "pool.q_norm.", "pool.k.", "pool.k_norm.")
        if param_name == "pool.latent" or param_name.startswith(_eyes):
            return True
        if param_name.startswith("pool."):
            return True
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
        segmentation_num_classes=2,
        afa_num_heads=12,
        target_map_size=(32, 32),
        use_post_adapter=False,
        use_transformer=True,
        transformer_num_heads=4,
        transformer_hidden_dim=128,
        transformer_num_layers=1,
        last_act=False,
        use_layer_norm=False,
        afa_object_top_k_ratio=1.0,
        afa_use_2d_positional_priors=False,
    ):
        super().__init__()
        
        self.target_map_size = target_map_size 
        self.use_spatial_softmax = use_spatial_softmax
        self.feature_dim = feature_dim
        self.segmentation_num_classes = segmentation_num_classes
        self.out_dim = out_dim
        self.decoder = None
        pool_input_channels = self.feature_dim

        if use_spatial_softmax and spatial_softmax_strategy in ["vanilla", "gaussian", "topological", "visibility", "segmentation", "afa_object_v2", "afa_db_object_v2"]:
            pool_input_channels = spatial_softmax_num_keypoints if "afa" not in spatial_softmax_strategy else self.feature_dim

            self.decoder = nn.Sequential(
                nn.Conv2d(self.feature_dim, 256, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(256, pool_input_channels, kernel_size=1)
            )

        if use_spatial_softmax:
            if spatial_softmax_strategy == "gaussian":
                self.pool = GaussianSpatialSoftmax(
                    input_shape=(pool_input_channels, *self.target_map_size), 
                    num_kp=spatial_softmax_num_keypoints,
                    temperature=temperature
                )
                mlp_in_dim = spatial_softmax_num_keypoints * 5
                print("Using GaussianSpatialSoftmax. Each keypoint has (x, y, V, sigma_x, sigma_y), so token_dim=5.")
            elif spatial_softmax_strategy == "vanilla":
                self.pool = SpatialSoftmax(
                    input_shape=(pool_input_channels, *self.target_map_size), 
                    num_kp=None if not use_post_adapter else spatial_softmax_num_keypoints,
                    temperature=temperature
                )
                self.raw_token_dim = 2 # We are passing (x,y) coordinates for each keypoint
                mlp_in_dim = spatial_softmax_num_keypoints * self.raw_token_dim
                print("Using Vanilla SpatialSoftmax. Each keypoint has (x, y), so token_dim=2.")
            elif spatial_softmax_strategy == "dense":
                self.pool = SpatialSoftmaxWithFeatures(
                    input_shape=(self.feature_dim, *self.target_map_size), 
                    num_kp=spatial_softmax_num_keypoints,
                    temperature=temperature
                )
                mlp_in_dim = spatial_softmax_num_keypoints * (2 + self.feature_dim)
                print("Using Dense SpatialSoftmax. Each keypoint has (x, y) + feature descriptor of dim {}, so token_dim={}".format(self.feature_dim, 2 + self.feature_dim))
            elif spatial_softmax_strategy == "visibility":
                self.pool = SpatialSoftmaxWithVisibility(
                    input_shape=(pool_input_channels, *self.target_map_size), 
                    num_kp=None if not use_post_adapter else spatial_softmax_num_keypoints,
                    temperature=temperature
                )
                self.raw_token_dim = 3 # We are now passing [x, y, V]
                mlp_in_dim = spatial_softmax_num_keypoints * self.raw_token_dim
                print("Using Visibility SpatialSoftmax. Each keypoint has (x, y, V), so token_dim=3.")
            elif spatial_softmax_strategy == "segmentation":
                self.pool = SpatialSoftmaxWithSegmentation(
                    input_shape=(pool_input_channels, *self.target_map_size), 
                    num_kp=None if not use_post_adapter else spatial_softmax_num_keypoints,
                    temperature=temperature,
                    segmentation_num_classes=segmentation_num_classes,
                )
                self.raw_token_dim = 2 + segmentation_num_classes # We are now passing [x, y, one-hot(segmentation_id)]
                mlp_in_dim = spatial_softmax_num_keypoints * self.raw_token_dim
                print("Using Segmentation SpatialSoftmax. Each keypoint has (x, y, one-hot(segmentation_id)), so token_dim={}.".format(self.raw_token_dim))
            elif spatial_softmax_strategy == "topological":
                latent_dim = 64
                self.pool = TopologicalSpatialSoftmax(
                    input_shape=(pool_input_channels, *self.target_map_size), 
                    num_kp=None if not use_post_adapter else spatial_softmax_num_keypoints,
                    temperature=temperature,
                    pool_input_channels=self.feature_dim,
                    latent_dim=latent_dim
                )
                mlp_in_dim = spatial_softmax_num_keypoints * latent_dim
                print("Using Topological SpatialSoftmax. Each keypoint is influenced by a latent vector of dim {}, so token_dim={}".format(latent_dim, latent_dim))
            elif spatial_softmax_strategy == "afa_topological":
                latent_dim = 64
                self.pool = AFATopologicalSpatialSoftmax(
                    in_features=self.feature_dim,
                    num_kp=spatial_softmax_num_keypoints,
                    temperature=temperature,
                    latent_dim=latent_dim,
                    target_map_size=self.target_map_size
                )
                # The U-Net gets (K * 2) coordinates PLUS the GAP semantic vector (latent_dim)
                mlp_in_dim = (spatial_softmax_num_keypoints * 2) + latent_dim
                print("Using AFA-Topological SpatialSoftmax. Each keypoint has (x, y) plus a global semantic vector of dim {}, so token_dim={}".format(latent_dim, (2 + latent_dim)))
            elif spatial_softmax_strategy == "afa_object":
                latent_dim = 64
                self.pool = AFAObjectTokenizer(
                    in_features=self.feature_dim,
                    num_kp=spatial_softmax_num_keypoints,
                    temperature=temperature,
                    latent_dim=latent_dim,
                    target_map_size=self.target_map_size
                )
                mlp_in_dim = (spatial_softmax_num_keypoints * 2) + latent_dim
                print("Using AFAObjectTokenizer (strategy 'afa_object'). Each keypoint has (x, y) plus fused semantics of dim {}, so token_dim={}.".format(latent_dim, (2 + latent_dim)))
            elif spatial_softmax_strategy == "afa_object_v2":
                latent_dim = 8
                self.pool = AFAObjectTokenizerV2(
                    in_features=self.feature_dim,
                    num_kp=spatial_softmax_num_keypoints,
                    temperature=temperature,
                    latent_dim=latent_dim,
                    target_map_size=self.target_map_size,
                    top_k_ratio=afa_object_top_k_ratio,
                    use_2d_positional_priors=afa_use_2d_positional_priors,
                )
                mlp_in_dim = spatial_softmax_num_keypoints * (2 + latent_dim)
                print("Using AFAObjectTokenizerV2 (strategy 'afa_object_v2'). Each keypoint has (x, y) plus fused semantics of dim {}, so token_dim={}.".format(latent_dim, (2 + latent_dim)))
            elif spatial_softmax_strategy == "afa_db_object":
                latent_dim = 64
                self.pool = AFADustbinObjectTokenizer(
                    in_features=self.feature_dim,
                    num_kp=spatial_softmax_num_keypoints,
                    temperature=temperature,
                    latent_dim=latent_dim,
                    target_map_size=self.target_map_size
                )
                mlp_in_dim = (spatial_softmax_num_keypoints * 2) + latent_dim
                print("Using AFADustbinObjectTokenizer (strategy 'afa_db_object'). Each keypoint has (x, y) plus fused semantics of dim {}, so token_dim={}.".format(latent_dim, (2 + latent_dim)))
            elif spatial_softmax_strategy == "afa_db_object_v2":
                latent_dim = 8
                self.pool = AFADustbinObjectTokenizerV2(
                    in_features=self.feature_dim,
                    num_kp=spatial_softmax_num_keypoints,
                    temperature=temperature,
                    latent_dim=latent_dim,
                    target_map_size=self.target_map_size
                )
                mlp_in_dim = spatial_softmax_num_keypoints * (2 + latent_dim)
                print("Using AFADustbinObjectTokenizerV2 (strategy 'afa_db_object_v2'). Each keypoint has (x, y) plus fused semantics of dim {}, so token_dim={}.".format(latent_dim, (2 + latent_dim)))
            elif spatial_softmax_strategy == "afa":
                self.pool = AttentionPoolLatent(
                    in_features=self.feature_dim,
                    out_features=self.feature_dim,
                    num_heads=afa_num_heads,
                )
                mlp_in_dim = self.feature_dim
            elif spatial_softmax_strategy == "afa_spatial":
                self.decoder = AFADecoder(
                    in_features=self.feature_dim,
                    num_keypoints=spatial_softmax_num_keypoints
                )
                self.pool = SpatialSoftmax(
                    input_shape=(spatial_softmax_num_keypoints, *self.target_map_size),
                    num_kp=None if not use_post_adapter else spatial_softmax_num_keypoints,
                    temperature=temperature
                )
                mlp_in_dim = spatial_softmax_num_keypoints * 2
                print("Using AFA-Spatial SpatialSoftmax. Each keypoint has (x, y) coordinates, so token_dim=2.")
            elif spatial_softmax_strategy == "afa_db_spatial":
                self.pool = AFADustbinSpatialSoftmax(
                    in_features=self.feature_dim,
                    num_kp=spatial_softmax_num_keypoints,
                    temperature=temperature,
                    target_map_size=self.target_map_size,
                )
                self.raw_token_dim = 3
                mlp_in_dim = spatial_softmax_num_keypoints * 3
                print(
                    "Using AFADustbinSpatialSoftmax (strategy 'afa_db_spatial'). "
                    "Each keypoint outputs (x, y, v); policy input dim is K*3 (no DINO in vector)."
                )
            else:
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                mlp_in_dim = self.feature_dim
        else:
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            mlp_in_dim = self.feature_dim

        # Create transformer encoder block before FC
        self.use_transformer = use_transformer
        print(f"Using transformer encoder: {use_transformer}")
        if use_transformer:
            self.kp_embedding = nn.Linear(self.raw_token_dim, transformer_hidden_dim) # this works because the spatial softmax outputs (x,y) coordinates for each keypoint. If using a different pool that outputs different features, this will need to be modified.
            transformer_layer = nn.TransformerEncoderLayer(
                d_model=transformer_hidden_dim,
                nhead=transformer_num_heads,
                dim_feedforward=transformer_hidden_dim * 4,
                batch_first=True,
                dropout=0.1
            )
            self.transformer = nn.TransformerEncoder(
                transformer_layer,
                num_layers=transformer_num_layers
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
        """
        Runs pool (+ optional transformer encoder) and returns the vector fed into ``self.fc``,
        i.e. the conditioning representation **before** the final MLP projection to ``out_dim``.
        """
        extracted_keypoints = None
        heatmaps = None

        if isinstance(self.pool, SpatialSoftmaxWithSegmentation):
            pool_input = self.decoder(feature_map) if self.decoder is not None else feature_map
            if pool_input.shape[2:] != self.target_map_size:
                print("Warning: Pool input size {} is different from target_map_size {}. Interpolating.".format(pool_input.shape[2:], self.target_map_size))
                pool_input = F.interpolate(pool_input, size=self.target_map_size, mode='bilinear', align_corners=False)
            if segmentation_map is None:
                raise ValueError("SpatialSoftmaxWithSegmentation requires segmentation_map to be passed into CameraPostAdapter.forward().")
            if segmentation_map.shape[2:] != self.target_map_size:
                segmentation_map = F.interpolate(segmentation_map.float(), size=self.target_map_size, mode='nearest')
            if return_heatmaps:
                out, heatmaps, extracted_keypoints = self.pool(
                    pool_input,
                    segmentation_map=segmentation_map,
                    eval_mode=eval_mode,
                    return_heatmaps=True,
                )
            else:
                out = self.pool(pool_input, segmentation_map=segmentation_map, eval_mode=eval_mode)

        elif isinstance(self.pool, AFADustbinSpatialSoftmax):
            fm = feature_map
            if fm.shape[2:] != self.target_map_size:
                fm = F.interpolate(fm, size=self.target_map_size, mode="bilinear", align_corners=False)
            if return_heatmaps:
                out, heatmaps = self.pool(fm, eval_mode=eval_mode, return_heatmaps=True)
                extracted_keypoints = out
            else:
                out = self.pool(fm, eval_mode=eval_mode)

        elif isinstance(self.pool, SpatialSoftmax) or isinstance(self.pool, GaussianSpatialSoftmax):
            pool_input = self.decoder(feature_map) if self.decoder is not None else feature_map
            if pool_input.shape[2:] != self.target_map_size:
                print("Warning: Pool input size {} is different from target_map_size {}. Interpolating.".format(pool_input.shape[2:], self.target_map_size))
                pool_input = F.interpolate(pool_input, size=self.target_map_size, mode='bilinear', align_corners=False)
            if return_heatmaps:
                out, heatmaps = self.pool(pool_input, eval_mode=eval_mode, return_heatmaps=True)
                extracted_keypoints = out
            else:
                out = self.pool(pool_input, eval_mode=eval_mode)
                
        elif isinstance(self.pool, SpatialSoftmaxWithFeatures):
            out, descriptors = self.pool(feature_map, eval_mode=eval_mode, return_descriptors=True)
            extracted_keypoints = out
            out = torch.cat([out, descriptors], dim=-1)
            
        elif isinstance(self.pool, AttentionPoolLatent):
            tokens = feature_map.flatten(2).transpose(1, 2)
            B, H, W = feature_map.shape[0], feature_map.shape[2], feature_map.shape[3]
            out, attn = self.pool(tokens)
            if eval_mode:
                # attn: (B, num_heads, latent_len, H*W) — store mean over heads for viz
                attn_mh = attn.mean(dim=1).reshape(B, -1, H, W)
                self.pool.latest_attention = attn_mh.detach().cpu()
            elif getattr(self.pool, "latest_attention", None) is not None:
                self.pool.latest_attention = None

        elif isinstance(
            self.pool,
            (AFATopologicalSpatialSoftmax, AFAObjectTokenizer, AFADustbinObjectTokenizer),
        ):
            # No self.decoder needed! The cross-attention handles the feature mapping natively.
            if feature_map.shape[2:] != self.target_map_size:
                feature_map = F.interpolate(feature_map, size=self.target_map_size, mode='bilinear', align_corners=False)
            
            if return_heatmaps:
                keypoints, relational_tokens, heatmaps = self.pool(feature_map, eval_mode=eval_mode, return_heatmaps=True)
            else:
                keypoints, relational_tokens = self.pool(feature_map, eval_mode=eval_mode)
            
            extracted_keypoints = keypoints

            # --- THE DUAL STREAM DISENTANGLEMENT ---
            # 1. Geometry Stream: Flatten K points of (x,y) into -> (B, K*2)
            flat_spatial = keypoints.flatten(1)
            
            # 2. Semantic Stream: Compress K object parts into a global scene context -> (B, latent_dim)
            global_semantics = relational_tokens.mean(dim=1) 
            
            # 3. Combine them for the U-Net FC layer
            out = torch.cat([flat_spatial, global_semantics], dim=-1)
        elif isinstance(self.pool, (AFAObjectTokenizerV2, AFADustbinObjectTokenizerV2)):
            pool_input = self.decoder(feature_map) if self.decoder is not None else feature_map
            if pool_input.shape[2:] != self.target_map_size:
                print("Warning: Pool input size {} is different from target_map_size {}. Interpolating.".format(pool_input.shape[2:], self.target_map_size))
                pool_input = F.interpolate(pool_input, size=self.target_map_size, mode='bilinear', align_corners=False)
            
            if return_heatmaps:
                keypoints, relational_tokens, heatmaps = self.pool(pool_input, eval_mode=eval_mode, return_heatmaps=True)
            else:
                keypoints, relational_tokens = self.pool(pool_input, eval_mode=eval_mode)
            
            extracted_keypoints = keypoints
            combined_tokens = torch.cat([keypoints, relational_tokens], dim=-1)
            out = combined_tokens.flatten(1)
        elif isinstance(self.pool, TopologicalSpatialSoftmax):
            spatial_heatmaps = self.decoder(feature_map) if self.decoder is not None else feature_map
            if spatial_heatmaps.shape[2:] != self.target_map_size:
                spatial_heatmaps = F.interpolate(spatial_heatmaps, size=self.target_map_size, mode='bilinear', align_corners=False)
            if return_heatmaps:
                out, heatmaps, extracted_keypoints = self.pool(
                    semantic_features=feature_map, 
                    spatial_features=spatial_heatmaps, 
                    eval_mode=eval_mode, 
                    return_heatmaps=True
                )
            else:
                out = self.pool(
                    semantic_features=feature_map, 
                    spatial_features=spatial_heatmaps, 
                    eval_mode=eval_mode
                )
        else:
            out = self.pool(feature_map)

        # Apply transformer encoder if enabled
        if self.use_transformer:
            # Add sequence dimension for transformer (B, 1, D)
            kp_tokens = self.kp_embedding(out) 
    
            # 2. Pass the sequence of K tokens through the transformer
            # Now self-attention actually works! Keypoint 1 talks to Keypoint 2.
            transformer_out = self.transformer(kp_tokens) 
            
            # 3. Flatten the sequence for the final FC layer: [B, K, 128] -> [B, K * 128]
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
        """Return the pre-MLP flat vector ``out_flat`` (same tensor that would feed ``self.fc``)."""
        out_flat, _, _ = self._forward_to_out_flat(
            feature_map,
            segmentation_map=segmentation_map,
            eval_mode=eval_mode,
            return_heatmaps=False,
        )
        return out_flat

    def forward(self, feature_map, segmentation_map=None, return_features=False, eval_mode=False, return_heatmaps=False):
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
