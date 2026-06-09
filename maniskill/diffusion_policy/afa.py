from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import math
import warnings
import matplotlib.pyplot as plt
import numpy as np
import cv2
def visualize_attn_maps(input_img, attn_weights, grid_size=(14, 14)):
    """
    Args:
        input_img: Original image tensor or ndarray (H, W, 3)
        attn_weights: Tensor (num_heads, latent_len, N)
        grid_size: Spatial dimensions of the tokens (e.g., 14x14)
    """
    num_heads = attn_weights.shape[0]
    attn_map = attn_weights.mean(dim=1) # Shape: (num_heads, N)
    
    # --- Dynamic Grid Calculation ---
    cols = int(np.ceil(np.sqrt(num_heads)))
    rows = int(np.ceil(num_heads / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    fig.suptitle("Attention Maps per Head", fontsize=16)
    
    # Flatten axes array for safe and easy iteration
    # If there's only 1 row/col, axes isn't a 2D array, so np.atleast_1d helps
    axes = np.atleast_1d(axes).flatten()
    
    # Rescale image
    if isinstance(input_img, torch.Tensor):
        img_np = input_img.permute(1, 2, 0).cpu().numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
    else:
        img_np = input_img

    for i in range(num_heads):
        ax = axes[i]
        
        # Reshape attention to 2D
        head_attn = attn_map[i].view(*grid_size).detach().cpu().numpy()
        
        # Resize attention map
        head_attn_resized = cv2.resize(head_attn, (img_np.shape[1], img_np.shape[0]))
        
        # Normalize
        head_attn_resized = (head_attn_resized - head_attn_resized.min()) / (head_attn_resized.max() - head_attn_resized.min() + 1e-8)
        
        ax.imshow(img_np)
        ax.imshow(head_attn_resized, cmap='inferno', alpha=0.6) # Overlay
        ax.set_title(f"Head {i}")
        ax.axis('off')

    # Hide any unused subplots (e.g., if grid is 4x4 but num_heads is 12)
    for j in range(num_heads, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()
    plt.savefig("attention_maps.png")  # Save the figure for later reference

def visualize_single_combined_map(input_img, attn_weights, grid_size=(14, 14), mode="mean"):
    """
    Shows a single summary attention map across all heads.
    mode: 'mean' or 'max'
    """
    attn = attn_weights[0] # Take first item in batch

    # Select combining mode
    if mode == "mean":
        attn_map = attn.mean(dim=0) # Average heads
    elif mode == "max":
        attn_map, _ = attn.max(dim=0) # Max across heads

    # Average or max across latent length if latent_len > 1
    attn_map = attn_map.mean(dim=0)
        
    head_attn = attn_map.view(*grid_size).detach().cpu().numpy()
    
    # Rest of the image scaling and display
    if isinstance(input_img, torch.Tensor):
        img_np = input_img.permute(1, 2, 0).cpu().numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
    else:
        img_np = input_img
        
    head_attn_resized = cv2.resize(head_attn, (img_np.shape[1], img_np.shape[0]))
    head_attn_resized = (head_attn_resized - head_attn_resized.min()) / (head_attn_resized.max() - head_attn_resized.min() + 1e-8)
    
    plt.figure(figsize=(6, 6))
    plt.imshow(img_np)
    plt.imshow(head_attn_resized, cmap='inferno', alpha=0.6)
    plt.title(f"Combined Attention Map ({mode})")
    plt.axis('off')
    plt.show()

def mean_attention_heads(attn_weights):
    """
    Computes the mean attention map across all heads.

    Args:
        attn_weights: Tensor of shape (B, num_heads, latent_len, N)

    Returns:
        Tensor of shape (B, latent_len, N) — mean over the num_heads dimension
    """
    return attn_weights.mean(dim=1)

def visualize_mean_attention_heads(input_img, attn_weights, grid_size=(14, 14)):
    """
    Visualizes the mean attention map averaged across all heads.

    Args:
        input_img: Original image tensor (C, H, W) or ndarray (H, W, 3)
        attn_weights: Tensor of shape (num_heads, latent_len, N)
        grid_size: Spatial dimensions of the tokens (e.g., 14x14)
    """
    # Mean over heads -> (latent_len, N)
    attn_map = attn_weights.mean(dim=0)
    # Mean over latent queries -> (N,)
    attn_map = attn_map.mean(dim=0)

    head_attn = attn_map.view(*grid_size).detach().cpu().numpy()

    if isinstance(input_img, torch.Tensor):
        img_np = input_img.permute(1, 2, 0).cpu().numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
    else:
        img_np = input_img

    head_attn_resized = cv2.resize(head_attn, (img_np.shape[1], img_np.shape[0]))
    head_attn_resized = (head_attn_resized - head_attn_resized.min()) / (head_attn_resized.max() - head_attn_resized.min() + 1e-8)

    plt.figure(figsize=(6, 6))
    plt.imshow(img_np)
    plt.imshow(head_attn_resized, cmap='inferno', alpha=0.6)
    plt.title("Mean Attention Map (across heads)")
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    plt.savefig("mean_attention_heads.png")

"""
https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/attention_pool.py
"""


def _trunc_normal_(tensor, mean, std, a, b):
    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn(
            "mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
            "The distribution of values may be incorrect.",
            stacklevel=2,
        )

    # Values are generated by using a truncated uniform distribution and
    # then using the inverse CDF for the normal distribution.
    # Get upper and lower cdf values
    l = norm_cdf((a - mean) / std)
    u = norm_cdf((b - mean) / std)

    # Uniformly fill tensor with values from [l, u], then translate to
    # [2l-1, 2u-1].
    tensor.uniform_(2 * l - 1, 2 * u - 1)

    # Use inverse cdf transform for normal distribution to get truncated
    # standard normal
    tensor.erfinv_()

    # Transform to proper mean, std
    tensor.mul_(std * math.sqrt(2.0))
    tensor.add_(mean)

    # Clamp to ensure it's in the proper range
    tensor.clamp_(min=a, max=b)
    return tensor


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    # type: (Tensor, float, float, float, float) -> Tensor
    r"""Fills the input Tensor with values drawn from a truncated
    normal distribution. The values are effectively drawn from the
    normal distribution :math:`\mathcal{N}(\text{mean}, \text{std}^2)`
    with values outside :math:`[a, b]` redrawn until they are within
    the bounds. The method used for generating the random values works
    best when :math:`a \leq \text{mean} \leq b`.

    NOTE: this impl is similar to the PyTorch trunc_normal_, the bounds [a, b] are
    applied while sampling the normal with mean/std applied, therefore a, b args
    should be adjusted to match the range of mean, std args.

    Args:
        tensor: an n-dimensional `torch.Tensor`
        mean: the mean of the normal distribution
        std: the standard deviation of the normal distribution
        a: the minimum cutoff value
        b: the maximum cutoff value
    Examples:
        >>> w = torch.empty(3, 5)
        >>> nn.init.trunc_normal_(w)
    """
    with torch.no_grad():
        return _trunc_normal_(tensor, mean, std, a, b)


def trunc_normal_tf_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    # type: (Tensor, float, float, float, float) -> Tensor
    r"""Fills the input Tensor with values drawn from a truncated
    normal distribution. The values are effectively drawn from the
    normal distribution :math:`\mathcal{N}(\text{mean}, \text{std}^2)`
    with values outside :math:`[a, b]` redrawn until they are within
    the bounds. The method used for generating the random values works
    best when :math:`a \leq \text{mean} \leq b`.

    NOTE: this 'tf' variant behaves closer to Tensorflow / JAX impl where the
    bounds [a, b] are applied when sampling the normal distribution with mean=0, std=1.0
    and the result is subsquently scaled and shifted by the mean and std args.

    Args:
        tensor: an n-dimensional `torch.Tensor`
        mean: the mean of the normal distribution
        std: the standard deviation of the normal distribution
        a: the minimum cutoff value
        b: the maximum cutoff value
    Examples:
        >>> w = torch.empty(3, 5)
        >>> nn.init.trunc_normal_(w)
    """
    with torch.no_grad():
        _trunc_normal_(tensor, 0, 1.0, a, b)
        tensor.mul_(std).add_(mean)
    return tensor


class AttentionPoolLatent(nn.Module):
    """Attention pooling w/ latent query"""

    fused_attn: torch.jit.Final[bool]

    def __init__(
        self,
        in_features: int,
        out_features: int = None,
        embed_dim: int = None,
        num_heads: int = 8,
        feat_size: Optional[int] = None,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        latent_len: int = 1,
        latent_dim: int = None,
        pos_embed: str = "",
        # pool_type: str = "token",
        norm_layer: Optional[nn.Module] = None,
        drop: float = 0.0,
        positional_encoding: bool = False,
        external_query: bool = False,
    ):  
        super().__init__()
        embed_dim = embed_dim or in_features
        out_features = out_features or in_features
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.feat_size = feat_size
        self.scale = self.head_dim**-0.5
        self.external_query = external_query
        # Set during CameraPostAdapter forward when eval_mode (mean over heads, spatial grid).
        self.latest_attention = None

        print(f"Number of heads: {num_heads}")

        self.positional_encoding = positional_encoding
        if self.positional_encoding:
            # assert feat_size is not None
            feat_size = 14 * 14
            self.pos_embed = nn.Parameter(torch.zeros(feat_size, in_features))
        else:
            self.pos_embed = None

        self.latent_dim = latent_dim or embed_dim
        self.latent_len = latent_len

        if not external_query:
            #! Query is trainable (else, it's an input from a trainable func)
            self.latent = nn.Parameter(torch.zeros(1, self.latent_len, embed_dim))

        norm_layer = lambda dim: nn.LayerNorm(dim)
        qk_norm = True
        qk_norm = True

        self.q = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.kv = nn.Linear(embed_dim, embed_dim * 2, bias=qkv_bias)

        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()

        self.norm = (
            norm_layer(out_features) if norm_layer is not None else nn.Identity()
        )

        self.init_weights()

    def init_weights(self):
        if self.pos_embed is not None:
            trunc_normal_tf_(self.pos_embed, std=self.pos_embed.shape[1] ** -0.5)

        if not self.external_query:
            trunc_normal_tf_(self.latent, std=self.latent_dim**-0.5)

    def forward(self, x, query=None):
        B, N, C = x.shape

        # Make sure query is None when external_query is False
        assert query is None or self.external_query
        # Make sure query is not None when external_query is True
        assert query is not None or not self.external_query

        x = x / x.norm(dim=-1, keepdim=True)  # .clamp(min=1e-6)

        if self.positional_encoding:
            x = x + self.pos_embed.unsqueeze(0).to(x.dtype)

        if query is None:
            q_latent = self.latent.expand(B, -1, -1)
        else:
            q_latent = query

        q = (
            self.q(q_latent)
            .reshape(B, self.latent_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        kv = (
            self.kv(x)
            .reshape(B, N, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        k, v = kv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # Shape: [B, num_heads, latent_len, N]
        attn = attn.softmax(dim=-1)
        x = attn @ v

        x = x.transpose(1, 2).reshape(B, self.latent_len, C)
        
        # Return the pooling result and the attention maps
        # Flattened only if latent_len is 1 for convenience, otherwise preserved
        return x.reshape(B, -1), attn 

    def get_number_of_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
class AFADecoder(nn.Module):
    """
    Attentive Feature Aggregation Decoder.
    Replaces standard convolutional decoders with Cross-Attention.
    Uses K learned latent queries to search the visual feature map.
    Outputs K spatial heatmaps (logits) designed perfectly for a Spatial Softmax.
    """
    def __init__(self, in_features, num_keypoints, qk_norm=True):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.in_features = in_features

        # 1. Learned latent queries (one distinct query per keypoint)
        self.latent = nn.Parameter(torch.zeros(1, num_keypoints, in_features))
        trunc_normal_tf_(self.latent, std=in_features**-0.5)

        # 2. Linear Projections for Queries and Keys
        self.q = nn.Linear(in_features, in_features, bias=True)
        self.k = nn.Linear(in_features, in_features, bias=True)

        # 3. Normalization (stabilizes attention)
        norm_layer = nn.LayerNorm
        self.q_norm = norm_layer(in_features) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(in_features) if qk_norm else nn.Identity()

        self.scale = in_features ** -0.5

    def forward(self, features):
        """
        features: [B, C, H, W] dense visual features from VC-1/DINO
        Returns:  [B, K, H, W] spatial heatmap logits
        """
        B, C, H, W = features.shape

        # Flatten spatial dimensions to tokens: [B, H*W, C]
        x = features.flatten(2).transpose(1, 2)

        # Expand latent queries for the batch: [B, K, C]
        q_latent = self.latent.expand(B, -1, -1)

        # Project queries and keys
        q = self.q(q_latent) # [B, K, C]
        k = self.k(x)        # [B, H*W, C]

        # Apply LayerNorm
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Compute cross-attention logits (BEFORE Softmax)
        # Shape: [B, K, C] @ [B, C, H*W] -> [B, K, H*W]
        attn_logits = (q @ k.transpose(-2, -1)) * self.scale

        # Reshape the 1D sequence back to a 2D spatial grid: [B, K, H, W]
        heatmap_logits = attn_logits.reshape(B, self.num_keypoints, H, W)

        return heatmap_logits
if __name__ == "__main__":
    # --- TEST CODE ---
    # 1. Setup layer
    layer = AttentionPoolLatent(in_features=384, num_heads=12, out_features=384)

    # 2. Create dummy input (Batch=1, Tokens=196 (14x14), Dim=384)
    dummy_x = torch.randn(1, 196, 384)
    dummy_img = torch.randn(3, 224, 224) # Corresponding "image"

    # 3. Forward pass
    output, weights = layer(dummy_x)

    # 4. Visualize (Batch index 0)
    visualize_attn_maps(dummy_img, weights[0])
    visualize_mean_attention_heads(dummy_img, weights[0])