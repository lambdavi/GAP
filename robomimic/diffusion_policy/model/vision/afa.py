from typing import Optional

import math
import warnings

import torch
import torch.nn as nn


def _trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn(
            "mean is more than 2 std from [a, b] in nn.init.trunc_normal_.",
            stacklevel=2,
        )

    l = norm_cdf((a - mean) / std)
    u = norm_cdf((b - mean) / std)

    tensor.uniform_(2 * l - 1, 2 * u - 1)
    tensor.erfinv_()
    tensor.mul_(std * math.sqrt(2.0))
    tensor.add_(mean)
    tensor.clamp_(min=a, max=b)
    return tensor


def trunc_normal_tf_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    with torch.no_grad():
        _trunc_normal_(tensor, 0, 1.0, a, b)
        tensor.mul_(std).add_(mean)
    return tensor


class AttentionPoolLatent(nn.Module):
    """Cross-attention pooling with a learned latent query."""

    def __init__(
        self,
        in_features: int,
        out_features: Optional[int] = None,
        embed_dim: Optional[int] = None,
        num_heads: int = 8,
        latent_len: int = 1,
        qkv_bias: bool = True,
    ):
        super().__init__()
        embed_dim = embed_dim or in_features
        out_features = out_features or in_features
        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.latent_len = latent_len
        self.latest_attention = None

        self.latent = nn.Parameter(torch.zeros(1, latent_len, embed_dim))
        self.q = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.kv = nn.Linear(embed_dim, embed_dim * 2, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.out_norm = nn.LayerNorm(out_features)

        trunc_normal_tf_(self.latent, std=embed_dim**-0.5)

    def forward(self, x, query=None):
        # x: [B, N, C]
        bsz, n_tokens, channels = x.shape
        assert query is None, "External query is not supported in this branch."

        x = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        q_latent = self.latent.expand(bsz, -1, -1)

        q = self.q(q_latent).reshape(bsz, self.latent_len, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(x).reshape(bsz, n_tokens, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(bsz, self.latent_len, channels)
        out = self.out_norm(out).reshape(bsz, -1)
        return out, attn
