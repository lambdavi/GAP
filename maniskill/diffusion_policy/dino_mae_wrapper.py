"""
Masked autoencoder-style reconstruction on dense **backbone** DINO spatial features.

- ``DINOFeatMaskedAEWrapper``: separate ``AFAObjectTokenizerV2Simple`` bottleneck.
- ``DINOAdapterTokenMAEWrapper``: reuses each camera's ``CameraPostAdapter`` up to the
  final MLP (pool + optional transformer), then the same MAE Transformer decoder.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion_policy.spatial_softmax import AFAObjectTokenizerV2Simple


def feature_coverage_loss(
    target_dino_features: torch.Tensor,
    extracted_query_features: torch.Tensor,
    hard_ratio: float = 0.15,
) -> torch.Tensor:
    """
    Encourage bottleneck queries to cover diverse DINO patch semantics.

    Args:
        target_dino_features: [B, C, H, W] frozen backbone DINO map.
        extracted_query_features: [B, K, C] query vectors in the same channel space as DINO.
        hard_ratio: fraction of spatial patches (highest cosine distance to nearest query) to average.

    Returns:
        Scalar coverage loss (higher means worse-covered hard patches).
    """
    if target_dino_features.ndim != 4:
        raise ValueError(f"target_dino_features must be [B,C,H,W], got {tuple(target_dino_features.shape)}")
    if extracted_query_features.ndim != 3:
        raise ValueError(
            f"extracted_query_features must be [B,K,C], got {tuple(extracted_query_features.shape)}"
        )

    B, C, H, W = target_dino_features.shape
    if extracted_query_features.shape[2] != C:
        raise ValueError(
            f"Channel mismatch: target C={C}, queries last dim={extracted_query_features.shape[2]}"
        )

    target_flat = target_dino_features.reshape(B, C, H * W).transpose(1, 2)
    target_norm = F.normalize(target_flat.detach(), p=2, dim=-1, eps=1e-8)
    query_norm = F.normalize(extracted_query_features, p=2, dim=-1, eps=1e-8)

    sim = torch.bmm(target_norm, query_norm.transpose(1, 2))
    dist = 1.0 - sim
    min_dist_to_query, _ = torch.min(dist, dim=2)

    hw = H * W
    num_hard = max(1, min(hw, int(round(hw * float(hard_ratio)))))
    sorted_dist, _ = torch.sort(min_dist_to_query, dim=1, descending=True)
    hardest = sorted_dist[:, :num_hard]
    return hardest.mean()


class DINOFeatMaskedAEWrapper(nn.Module):
    """
    Corrupts **frozen backbone** DINO spatial features (not post-adapter conv outputs) with a learnable
    mask token, compresses through ``AFAObjectTokenizerV2Simple``, then decodes to a full dense feature map
    via a Transformer decoder that cross-attends spatial queries to object memory.
    """

    def __init__(
        self,
        dino_channels: int,
        latent_dim: int = 128,
        num_queries: int = 32,
        grid_hw: Tuple[int, int] = (32, 32),
        decoder_layers: int = 3,
        decoder_heads: int = 8,
        decoder_dim: Optional[int] = None,
        temperature: float = 1.0,
        mask_ratio_min: float = 0.6,
        mask_ratio_max: float = 0.75,
        dropout: float = 0.0,
        afa_object_top_k_ratio: float = 1.0,
        afa_use_2d_positional_priors: bool = False,
    ):
        super().__init__()
        self.dino_channels = dino_channels
        self.latent_dim = latent_dim
        self.grid_hw = grid_hw
        h, w = grid_hw
        self._spatial_tokens = h * w

        self.mask_ratio_min = mask_ratio_min
        self.mask_ratio_max = mask_ratio_max

        dec_dim = decoder_dim if decoder_dim is not None else dino_channels
        self.decoder_dim = dec_dim
        if dec_dim % decoder_heads != 0:
            raise ValueError(
                f"decoder_dim ({dec_dim}) must be divisible by decoder_heads ({decoder_heads}); "
                "adjust --mae-decoder-dim or --mae-decoder-heads."
            )

        self.mask_token = nn.Parameter(torch.zeros(1, 1, dino_channels))
        nn.init.normal_(self.mask_token, std=0.02)

        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self._spatial_tokens, dec_dim))
        nn.init.normal_(self.decoder_pos_embed, std=0.02)

        self.tokenizer = AFAObjectTokenizerV2Simple(
            in_features=dino_channels,
            num_kp=num_queries,
            temperature=temperature,
            latent_dim=latent_dim,
            target_map_size=grid_hw,
            top_k_ratio=afa_object_top_k_ratio,
            use_2d_positional_priors=afa_use_2d_positional_priors,
        )

        self.latent_proj = nn.Linear(latent_dim, dec_dim)

        layer = nn.TransformerDecoderLayer(
            d_model=dec_dim,
            nhead=decoder_heads,
            dim_feedforward=max(dec_dim * 4, 256),
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=decoder_layers)
        self.out_proj = nn.Linear(dec_dim, dino_channels)
        self.register_buffer("dataset_mean_dino", torch.empty(0), persistent=True)

    def set_dataset_mean_dino(self, dataset_mean: torch.Tensor) -> None:
        """
        Store frozen dataset-level mean DINO feature map.
        Accepts [C,H,W] or [1,C,H,W], stores as [1,C,H,W].
        """
        if dataset_mean.ndim == 3:
            dataset_mean = dataset_mean.unsqueeze(0)
        if dataset_mean.ndim != 4:
            raise ValueError(
                f"dataset_mean_dino must have shape [C,H,W] or [1,C,H,W], got {tuple(dataset_mean.shape)}."
            )
        self.dataset_mean_dino = dataset_mean.detach().clone()

    def sample_patch_mask(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        ratio_low: Optional[float] = None,
        ratio_high: Optional[float] = None,
    ) -> torch.Tensor:
        """Boolean mask [B, H, W]: True at masked (hidden) patches."""
        hw = height * width
        low = ratio_low if ratio_low is not None else self.mask_ratio_min
        high = ratio_high if ratio_high is not None else self.mask_ratio_max
        if low >= high:
            ratio = float(low + high) * 0.5
        else:
            ratio = float(low + (high - low) * torch.rand((), device=device).item())
        num_masked = max(1, min(hw - 1, int(round(hw * ratio))))

        mask_flat = torch.zeros(batch_size, hw, dtype=torch.bool, device=device)
        for b in range(batch_size):
            perm = torch.randperm(hw, device=device)
            mask_flat[b, perm[:num_masked]] = True
        return mask_flat.view(batch_size, height, width)

    def corrupt_features(
        self,
        feats: torch.Tensor,
        mask_hw: torch.Tensor,
    ) -> torch.Tensor:
        """Replace masked patch vectors with ``mask_token``."""
        b, c, h, w = feats.shape
        flat = feats.permute(0, 2, 3, 1).reshape(b, h * w, c)
        m_bool = mask_hw.reshape(b, h * w)
        mt = self.mask_token.expand(b, h * w, c)
        mixed = torch.where(m_bool.unsqueeze(-1), mt, flat)
        return mixed.reshape(b, h, w, c).permute(0, 3, 1, 2)

    def forward(
        self,
        dino_feats: torch.Tensor,
        ratio_min_override: Optional[float] = None,
        ratio_max_override: Optional[float] = None,
        return_keypoints: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Args:
            dino_feats: [B, C, H, W] dense features from the frozen DINO backbone (**before** ``CameraPostAdapter``).
            return_keypoints: If True, also return expected (x, y) keypoints in [-1,1] from the AFA tokenizer
                (``feature_keypoints`` [B, K, 2]), aligned with the same mask and corruption as ``recon``.

        Returns:
            recon: [B, C, H, W] predicted dense map.
            mask_hw: [B, H, W] bool, True where patches were masked out (training targets for loss).
            Optionally ``mae_keypoints``: [B, K, 2] when ``return_keypoints=True``.
        """
        b, _, h, w = dino_feats.shape
        device = dino_feats.device
        assert h * w == self._spatial_tokens, (
            f"DINO feature grid {(h, w)} does not match wrapper grid_hw={self.grid_hw} ({self._spatial_tokens} tokens)."
        )

        mask_hw = self.sample_patch_mask(
            b, h, w, device, ratio_low=ratio_min_override, ratio_high=ratio_max_override
        )

        corrupted = self.corrupt_features(dino_feats, mask_hw)

        feature_kp, memory_tokens = self.tokenizer(corrupted, eval_mode=False, return_heatmaps=False)
        memory = self.latent_proj(memory_tokens)

        tgt = self.decoder_pos_embed.expand(b, -1, -1)
        decoded = self.decoder(tgt=tgt, memory=memory)
        recon_flat = self.out_proj(decoded)
        recon = recon_flat.reshape(b, h, w, self.dino_channels).permute(0, 3, 1, 2)

        if return_keypoints:
            return recon, mask_hw, feature_kp
        return recon, mask_hw

    @staticmethod
    def masked_reconstruction_loss(
        recon: torch.Tensor,
        target: torch.Tensor,
        mask_hw: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """Classic masked MSE averaged over masked patches only."""
        err = (recon - target) ** 2  # [B, C, H, W]
        err_patch = err.mean(dim=1)  # [B, H, W]
        num = (mask_hw.float() * err_patch).sum()
        den = mask_hw.float().sum().clamp(min=eps)
        return num / den

    @staticmethod
    def masked_reconstruction_loss_anomaly_weighted(
        recon: torch.Tensor,
        target: torch.Tensor,
        mask_hw: torch.Tensor,
        dataset_mean: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """
        Masked anomaly-weighted MSE on DINO features.
        Weight is semantic anomaly score ||target - dataset_mean||_2 over channels.
        """
        err = (recon - target) ** 2  # [B, C, H, W]
        err_patch = err.mean(dim=1)  # [B, H, W]
        if dataset_mean.ndim == 3:
            dataset_mean = dataset_mean.unsqueeze(0)
        anomaly_score = torch.norm(target - dataset_mean, dim=1).detach()  # [B, H, W]
        weighted_err = err_patch * anomaly_score
        num = (mask_hw.float() * weighted_err).sum()
        den = mask_hw.float().sum().clamp(min=eps)
        return num / den


class DINOAdapterTokenMAEWrapper(nn.Module):
    """
    RGB MAE on **frozen DINO backbone** feature maps: targets are dense backbone outputs;
    the bottleneck is the existing ``CameraPostAdapter`` path **without** ``fc`` (per-camera
    when ``post_adapters`` has multiple modules). A Transformer decoder reconstructs the grid.
    """

    def __init__(
        self,
        dino_channels: int,
        post_adapters: nn.ModuleList,
        pre_mlp_dim: int,
        num_memory_tokens: int,
        grid_hw: Tuple[int, int] = (32, 32),
        decoder_layers: int = 3,
        decoder_heads: int = 8,
        decoder_dim: Optional[int] = None,
        mask_ratio_min: float = 0.6,
        mask_ratio_max: float = 0.75,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dino_channels = dino_channels
        self.post_adapters = post_adapters
        self.pre_mlp_dim = pre_mlp_dim
        self.grid_hw = grid_hw
        h, w = grid_hw
        self._spatial_tokens = h * w

        if pre_mlp_dim % num_memory_tokens == 0:
            self.num_memory_tokens = num_memory_tokens
            token_chunk = pre_mlp_dim // num_memory_tokens
            self._memory_uniform_tokens = True
        else:
            self.num_memory_tokens = 1
            token_chunk = pre_mlp_dim
            self._memory_uniform_tokens = False

        self.mask_ratio_min = mask_ratio_min
        self.mask_ratio_max = mask_ratio_max

        dec_dim = decoder_dim if decoder_dim is not None else dino_channels
        self.decoder_dim = dec_dim
        if dec_dim % decoder_heads != 0:
            raise ValueError(
                f"decoder_dim ({dec_dim}) must be divisible by decoder_heads ({decoder_heads}); "
                "adjust --mae-decoder-dim or --mae-decoder-heads."
            )

        self.mask_token = nn.Parameter(torch.zeros(1, 1, dino_channels))
        nn.init.normal_(self.mask_token, std=0.02)

        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self._spatial_tokens, dec_dim))
        nn.init.normal_(self.decoder_pos_embed, std=0.02)

        self.mem_proj = nn.Linear(token_chunk, dec_dim)

        layer = nn.TransformerDecoderLayer(
            d_model=dec_dim,
            nhead=decoder_heads,
            dim_feedforward=max(dec_dim * 4, 256),
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=decoder_layers)
        self.out_proj = nn.Linear(dec_dim, dino_channels)
        self.coverage_query_proj = (
            nn.Identity() if dec_dim == dino_channels else nn.Linear(dec_dim, dino_channels)
        )
        self.register_buffer("dataset_mean_dino", torch.empty(0), persistent=True)

    def set_dataset_mean_dino(self, dataset_mean: torch.Tensor) -> None:
        if dataset_mean.ndim == 3:
            dataset_mean = dataset_mean.unsqueeze(0)
        if dataset_mean.ndim != 4:
            raise ValueError(
                f"dataset_mean_dino must have shape [C,H,W] or [1,C,H,W], got {tuple(dataset_mean.shape)}."
            )
        self.dataset_mean_dino = dataset_mean.detach().clone()

    def sample_patch_mask(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        ratio_low: Optional[float] = None,
        ratio_high: Optional[float] = None,
    ) -> torch.Tensor:
        hw = height * width
        low = ratio_low if ratio_low is not None else self.mask_ratio_min
        high = ratio_high if ratio_high is not None else self.mask_ratio_max
        if low >= high:
            ratio = float(low + high) * 0.5
        else:
            ratio = float(low + (high - low) * torch.rand((), device=device).item())
        num_masked = max(1, min(hw - 1, int(round(hw * ratio))))

        mask_flat = torch.zeros(batch_size, hw, dtype=torch.bool, device=device)
        for b in range(batch_size):
            perm = torch.randperm(hw, device=device)
            mask_flat[b, perm[:num_masked]] = True
        return mask_flat.view(batch_size, height, width)

    def corrupt_features(
        self,
        feats: torch.Tensor,
        mask_hw: torch.Tensor,
    ) -> torch.Tensor:
        b, c, h, w = feats.shape
        flat = feats.permute(0, 2, 3, 1).reshape(b, h * w, c)
        m_bool = mask_hw.reshape(b, h * w)
        mt = self.mask_token.expand(b, h * w, c)
        mixed = torch.where(m_bool.unsqueeze(-1), mt, flat)
        return mixed.reshape(b, h, w, c).permute(0, 3, 1, 2)

    def forward(
        self,
        dino_feats: torch.Tensor,
        ratio_min_override: Optional[float] = None,
        ratio_max_override: Optional[float] = None,
        return_coverage_queries: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        b, _, h, w = dino_feats.shape
        device = dino_feats.device
        assert h * w == self._spatial_tokens, (
            f"DINO feature grid {(h, w)} does not match wrapper grid_hw={self.grid_hw} ({self._spatial_tokens} tokens)."
        )

        mask_hw = self.sample_patch_mask(
            b, h, w, device, ratio_low=ratio_min_override, ratio_high=ratio_max_override
        )
        corrupted = self.corrupt_features(dino_feats, mask_hw)

        if len(self.post_adapters) == 1:
            pre_mlp = self.post_adapters[0].forward_pre_mlp(corrupted, eval_mode=False)
        else:
            idx = torch.arange(b, device=device)
            cam_ids = idx % len(self.post_adapters)
            pre_mlp = torch.empty(b, self.pre_mlp_dim, device=device, dtype=corrupted.dtype)
            for c in range(len(self.post_adapters)):
                sel = cam_ids == c
                if not sel.any():
                    continue
                pre_mlp[sel] = self.post_adapters[c].forward_pre_mlp(corrupted[sel], eval_mode=False)

        memory = pre_mlp.view(b, self.num_memory_tokens, -1) if self._memory_uniform_tokens else pre_mlp.unsqueeze(1)
        memory = self.mem_proj(memory)

        tgt = self.decoder_pos_embed.expand(b, -1, -1)
        decoded = self.decoder(tgt=tgt, memory=memory)
        recon_flat = self.out_proj(decoded)
        recon = recon_flat.reshape(b, h, w, self.dino_channels).permute(0, 3, 1, 2)
        if return_coverage_queries:
            queries_bc = self.coverage_query_proj(memory)
            return recon, mask_hw, queries_bc
        return recon, mask_hw

    @staticmethod
    def masked_reconstruction_loss(
        recon: torch.Tensor,
        target: torch.Tensor,
        mask_hw: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        err = (recon - target) ** 2
        err_patch = err.mean(dim=1)
        num = (mask_hw.float() * err_patch).sum()
        den = mask_hw.float().sum().clamp(min=eps)
        return num / den

    @staticmethod
    def masked_reconstruction_loss_anomaly_weighted(
        recon: torch.Tensor,
        target: torch.Tensor,
        mask_hw: torch.Tensor,
        dataset_mean: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        err = (recon - target) ** 2
        err_patch = err.mean(dim=1)
        if dataset_mean.ndim == 3:
            dataset_mean = dataset_mean.unsqueeze(0)
        anomaly_score = torch.norm(target - dataset_mean, dim=1).detach()
        weighted_err = err_patch * anomaly_score
        num = (mask_hw.float() * weighted_err).sum()
        den = mask_hw.float().sum().clamp(min=eps)
        return num / den
