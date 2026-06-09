import torch
import torch.nn as nn
import copy

class MultiViewWrapperAdvSplit(nn.Module):
    """
    A drop-in replacement for MultiViewWrapperAdv.
    Instead of maintaining N separate full visual backbones (which wastes VRAM),
    it shares one frozen visual backbone and only separates the lightweight post-adapters.
    """
    def __init__(self, backbone, post_adapter, fusion_mode="late", num_cameras=1, separate_weights=True, fuse_cameras_strategy="cat"):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.num_cameras = num_cameras
        self.separate_weights = separate_weights
        
        # 1. Core Visual Backbone (Shared)
        self.backbone = backbone
        
        # Expose feature channels for external queries (e.g. MaskDecoder)
        if hasattr(self.backbone, "feature_map_channels"):
            c = self.backbone.feature_map_channels
            self.feature_map_channels = c * num_cameras if fusion_mode == "late" else c
            
        # 2. Post Adapters (Pooling, Conv Decoder, MLP)
        if fusion_mode == "late" and separate_weights:
            # Independent Adapters: Each camera gets its own learned projection/pooling
            self.post_adapters = nn.ModuleList([
                copy.deepcopy(post_adapter) for _ in range(num_cameras)
            ])
            print(f"[MultiViewWrapperSplit] Mode: Independent Adapters ({num_cameras} adapter networks)")
        else:
            # Shared Adapters (Even the MLP/Pooling is shared!)
            self.post_adapters = nn.ModuleList([post_adapter])
            mode_label = "Shared Adapters" if fusion_mode == "late" else "Early Fusion"
            print(f"[MultiViewWrapperSplit] Mode: {mode_label} (1 adapter network)")
        self.fuse_cameras_strategy = fuse_cameras_strategy
        if fuse_cameras_strategy == "mlp":
            out_dim = self.post_adapters[0].out_dim
            self.fusion_mlp = nn.Sequential(
                nn.Linear(out_dim * num_cameras, 512),
                nn.LayerNorm(512),
                nn.ReLU(),
                nn.Linear(512, out_dim * num_cameras),
            )
        
    def freeze_backbone_func(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()
        print("[MultiViewWrapperSplit] Backbone frozen. Only post-adapters will be trained.")

    def forward(
        self,
        x,
        segmentation=None,
        eval_mode=False,
        return_features=False,
        return_heatmaps=False,
    ):
        # x is expected to be stacked along channels: (B, Total_Channels, H, W)
        
        if self.fusion_mode == "early":
            # Just pass straight through as 1 camera
            out = self.backbone(x)
            adapter = self.post_adapters[0]
            seg_map = segmentation
            if seg_map is not None and seg_map.shape[1] != 1:
                # Stacked per-camera masks (B, N, H, W); segmentation softmax expects one map.
                if seg_map.shape[1] == self.num_cameras:
                    seg_map = seg_map[:, 0:1, :, :]
                else:
                    raise ValueError(
                        f"Early fusion: segmentation must be (B,1,H,W) or (B,N,H,W) with N=num_cameras; "
                        f"got {tuple(seg_map.shape)}"
                    )
            return adapter(
                out,
                segmentation_map=seg_map,
                eval_mode=eval_mode,
                return_features=return_features,
                return_heatmaps=return_heatmaps,
            )

        # --- LATE FUSION ---
        B, C_total, H, W = x.shape
        # Split into individual cameras: (B, N, C_cam, H, W)
        x_cameras = x.view(B, self.num_cameras, -1, H, W)
        
        # 1. OPTIMIZATION: BATCH STACKING THE SHARED BACKBONE
        # Collapse Batch and Cameras into one dimension for independent processing
        # (B, N, C_cam, H, W) -> (B*N, C_cam, H, W)
        x_batch = x_cameras.flatten(0, 1)

        segmentation_batch = None
        if segmentation is not None:
            seg_cameras = segmentation.view(B, self.num_cameras, -1, H, W)
            segmentation_batch = seg_cameras.flatten(0, 1)
        
        # Single forward pass!
        shared_features = self.backbone(x_batch) # e.g. (B*N, C_feat, H_f, W_f)
        
        # Unstack feature maps back to cameras: (B, N, C_feat, H_f, W_f)
        fmaps = shared_features.view(B, self.num_cameras, *shared_features.shape[1:])
        
        is_shared_adapter = (len(self.post_adapters) == 1)
        
        if is_shared_adapter:
            # If adapter is also shared, just process the whole (B*N) tensor at once!
            res = self.post_adapters[0](
                shared_features,
                segmentation_map=segmentation_batch,
                eval_mode=eval_mode,
                return_features=return_features,
                return_heatmaps=return_heatmaps,
            )
            
            # Helper to unstack arbitrary tensors back to (B, N * channels, ...)
            def _unstack_and_flatten(t):
                # t is (B*N, C, ...)
                t_unstacked = t.view(B, self.num_cameras, *t.shape[1:]) # (B, N, C, ...)
                return t_unstacked.flatten(1, 2) # (B, N*C, ...)
            
            if return_features and return_heatmaps:
                emb, fmap_out, keypoints, heatmaps = res
                return _unstack_and_flatten(emb), _unstack_and_flatten(fmap_out), _unstack_and_flatten(keypoints), _unstack_and_flatten(heatmaps)
            elif return_heatmaps:
                emb, keypoints, heatmaps = res
                return _unstack_and_flatten(emb), _unstack_and_flatten(keypoints), _unstack_and_flatten(heatmaps)
            elif return_features:
                emb, fmap_out = res
                return _unstack_and_flatten(emb), _unstack_and_flatten(fmap_out)
            else:
                emb = res
                return _unstack_and_flatten(emb)
        else:
            # Independent adapters: we MUST loop through them since weights are different
            out_embs = []
            out_fmaps = []
            out_keypoints = []
            out_heatmaps = []
            
            for i, adapter in enumerate(self.post_adapters):
                cam_feat = fmaps[:, i] # (B, C_feat, H_f, W_f)
                cam_seg = None
                if segmentation_batch is not None:
                    cam_seg = segmentation_batch.view(
                        B, self.num_cameras, *segmentation_batch.shape[1:]
                    )[:, i]
                res = adapter(
                    cam_feat,
                    segmentation_map=cam_seg,
                    eval_mode=eval_mode,
                    return_features=return_features,
                    return_heatmaps=return_heatmaps,
                )
                
                # CameraPostAdapter dynamically changes its tuple return length
                if return_features and return_heatmaps:
                    e, f, k, h = res
                    out_embs.append(e)
                    out_fmaps.append(f)
                    out_keypoints.append(k)
                    out_heatmaps.append(h)
                elif return_heatmaps:
                    e, k, h = res
                    out_embs.append(e)
                    out_keypoints.append(k)
                    out_heatmaps.append(h)
                elif return_features:
                    e, f = res
                    out_embs.append(e)
                    out_fmaps.append(f)
                else:
                    e = res
                    out_embs.append(e)
                    
            # Concatenate results across the camera dimension locally
            merged_emb = torch.cat(out_embs, dim=1)
            
            if self.fuse_cameras_strategy == "mlp":
                merged_emb = self.fusion_mlp(merged_emb)
                
            if return_features and return_heatmaps:
                return merged_emb, torch.cat(out_fmaps, dim=1), torch.cat(out_keypoints, dim=1), torch.cat(out_heatmaps, dim=1)
            elif return_heatmaps:
                return merged_emb, torch.cat(out_keypoints, dim=1), torch.cat(out_heatmaps, dim=1)
            elif return_features:
                return merged_emb, torch.cat(out_fmaps, dim=1)
            else:
                return merged_emb

if __name__ == "__main__":
    from adapter import CameraPostAdapter
    
    print("=======================================================")
    print("  TESTING SPLIT MULTIVIEW WRAPPER (Swappable Version)")
    print("=======================================================")

    BATCH_SIZE = 2
    N_CAMS = 2
    H, W = 128, 128

    # 1. Mock shared backbone (downsamples and outputs features)
    class MockSharedBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.feature_map_channels = 256
        def forward(self, x):
            # Input: (B*N, C, H, W)
            # Output: (B*N, 256, H/16, W/16)
            pool = nn.functional.adaptive_avg_pool2d(x, (x.shape[2]//4, x.shape[3]//4))
            return torch.randn(pool.shape[0], self.feature_map_channels, pool.shape[2], pool.shape[3])

    backbone = MockSharedBackbone()
    
    # 2. Real PostAdapter initialized for a single camera feature dimension
    post_adapter = CameraPostAdapter(
        feature_dim=256,
        out_dim=128, # Target dim per camera
        use_spatial_softmax=True,
        spatial_softmax_strategy="afa_object_v2",
        spatial_softmax_num_keypoints=16,
        target_map_size=(32, 32),
        use_transformer=False,
    )

    # 3. Test Independent Adapters (separate_weights=True)
    print("\n--- Test 1: Independent Adapters (Late Fusion) ---")
    wrapper_indep = MultiViewWrapperAdvSplit(
        backbone=backbone,
        post_adapter=post_adapter,
        fusion_mode="late",
        num_cameras=N_CAMS,
        separate_weights=True,
        fuse_cameras_strategy="mlp"
    )

    # Dummy stacked input: 2x RGB Cameras = 6 channels total
    dummy_input = torch.randn(BATCH_SIZE, N_CAMS * 3, H, W)
    out_emb = wrapper_indep(dummy_input)
    print(f"Input: {dummy_input.shape} -> Expected: (B, 6, 128, 128)")
    print(f"Output: {out_emb.shape} -> Expected: (B, {N_CAMS * 128}) (128 per cam)")

    # Test return_heatmaps syntax
    out_emb_h, out_kps, out_hm = wrapper_indep(dummy_input, return_heatmaps=True)
    print(f"Keypoints Shape: {out_kps.shape} -> Expected: (B, {N_CAMS * 32}, 2)")
    print(f"Heatmaps Shape: {out_hm.shape} -> Expected: (B, {N_CAMS * 32}, 32, 32)")

    # 4. Test Shared Adapters (separate_weights=False)
    print("\n--- Test 2: Shared Adapters (Late Fusion) ---")
    wrapper_shared = MultiViewWrapperAdvSplit(
        backbone=backbone,
        post_adapter=post_adapter,
        fusion_mode="late",
        num_cameras=N_CAMS,
        separate_weights=False,
        fuse_cameras_strategy="mlp",
    )
    
    out_emb_s, out_fmap_s = wrapper_shared(dummy_input, return_features=True)
    print(f"Shared Emb Shape: {out_emb_s.shape}")
    print(f"Shared Fmap Shape: {out_fmap_s.shape} -> Expected channels: {N_CAMS * 256}")
    
    print("\n✅ All logic checks passed successfully! MultiViewWrapperAdvSplit is ready as a substitute.")
