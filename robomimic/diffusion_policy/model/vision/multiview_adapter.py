import copy

import torch
import torch.nn as nn


class MultiViewWrapperAdvSplit(nn.Module):
    """
    Shared-backbone + per-camera post-adapter wrapper.
    Input is channel-stacked cameras: (B, N*C, H, W).
    """

    def __init__(
        self,
        backbone,
        post_adapter,
        fusion_mode="late",
        num_cameras=1,
        separate_weights=True,
        fuse_cameras_strategy="cat",
    ):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.num_cameras = num_cameras
        self.separate_weights = separate_weights
        self.fuse_cameras_strategy = fuse_cameras_strategy
        self.backbone = backbone

        if fusion_mode == "late" and separate_weights:
            self.post_adapters = nn.ModuleList([copy.deepcopy(post_adapter) for _ in range(num_cameras)])
        else:
            self.post_adapters = nn.ModuleList([post_adapter])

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

    def forward(self, x, segmentation=None, eval_mode=False, return_features=False, return_heatmaps=False):
        if self.fusion_mode == "early":
            out = self.backbone(x)
            return self.post_adapters[0](
                out,
                segmentation_map=segmentation,
                eval_mode=eval_mode,
                return_features=return_features,
                return_heatmaps=return_heatmaps,
            )

        bsz, c_total, height, width = x.shape
        x_cameras = x.view(bsz, self.num_cameras, -1, height, width)
        x_batch = x_cameras.flatten(0, 1)

        segmentation_batch = None
        if segmentation is not None:
            seg_cameras = segmentation.view(bsz, self.num_cameras, -1, height, width)
            segmentation_batch = seg_cameras.flatten(0, 1)

        shared_features = self.backbone(x_batch)
        fmaps = shared_features.view(bsz, self.num_cameras, *shared_features.shape[1:])

        if len(self.post_adapters) == 1:
            res = self.post_adapters[0](
                shared_features,
                segmentation_map=segmentation_batch,
                eval_mode=eval_mode,
                return_features=return_features,
                return_heatmaps=return_heatmaps,
            )

            def _unstack_and_flatten(t):
                t_unstacked = t.view(bsz, self.num_cameras, *t.shape[1:])
                return t_unstacked.flatten(1, 2)

            if return_features and return_heatmaps:
                emb, fmap_out, keypoints, heatmaps = res
                return _unstack_and_flatten(emb), _unstack_and_flatten(fmap_out), _unstack_and_flatten(keypoints), _unstack_and_flatten(heatmaps)
            if return_heatmaps:
                emb, keypoints, heatmaps = res
                return _unstack_and_flatten(emb), _unstack_and_flatten(keypoints), _unstack_and_flatten(heatmaps)
            if return_features:
                emb, fmap_out = res
                return _unstack_and_flatten(emb), _unstack_and_flatten(fmap_out)
            emb = res
            return _unstack_and_flatten(emb)

        out_embs = []
        out_fmaps = []
        out_keypoints = []
        out_heatmaps = []
        for idx, adapter in enumerate(self.post_adapters):
            cam_feat = fmaps[:, idx]
            cam_seg = None
            if segmentation_batch is not None:
                cam_seg = segmentation_batch.view(bsz, self.num_cameras, *segmentation_batch.shape[1:])[:, idx]
            res = adapter(
                cam_feat,
                segmentation_map=cam_seg,
                eval_mode=eval_mode,
                return_features=return_features,
                return_heatmaps=return_heatmaps,
            )
            if return_features and return_heatmaps:
                emb, fmap_out, keypoints, heatmaps = res
                out_embs.append(emb)
                out_fmaps.append(fmap_out)
                out_keypoints.append(keypoints)
                out_heatmaps.append(heatmaps)
            elif return_heatmaps:
                emb, keypoints, heatmaps = res
                out_embs.append(emb)
                out_keypoints.append(keypoints)
                out_heatmaps.append(heatmaps)
            elif return_features:
                emb, fmap_out = res
                out_embs.append(emb)
                out_fmaps.append(fmap_out)
            else:
                out_embs.append(res)

        merged_emb = torch.cat(out_embs, dim=1)
        if self.fuse_cameras_strategy == "mlp":
            merged_emb = self.fusion_mlp(merged_emb)

        if return_features and return_heatmaps:
            return merged_emb, torch.cat(out_fmaps, dim=1), torch.cat(out_keypoints, dim=1), torch.cat(out_heatmaps, dim=1)
        if return_heatmaps:
            return merged_emb, torch.cat(out_keypoints, dim=1), torch.cat(out_heatmaps, dim=1)
        if return_features:
            return merged_emb, torch.cat(out_fmaps, dim=1)
        return merged_emb
