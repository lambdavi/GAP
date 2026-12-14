"""Image augmentations for GAP pre-training.

Every image (each frame of each camera) gets its own random parameters. Photometric transforms
change only the RGB; spatial transforms (random crop = shift with replicate padding, flips) are
applied identically to the segmentation so the GAP targets stay aligned with the image.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

_LUMA = (0.299, 0.587, 0.114)
_RGB_TO_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])


@dataclass
class AugmentConfig:
    enabled: bool = True
    # colour jitter (applied with probability color_p; factors drawn uniformly)
    color_p: float = 0.8
    brightness: float = 0.4                       # factor in [1 - b, 1 + b]
    contrast: float = 0.4                         # factor in [1 - c, 1 + c]
    saturation: Tuple[float, float] = (0.3, 1.7)  # factor range
    hue: float = 0.1                              # shift in [-h, h] of a full turn
    grayscale_p: float = 0.2
    solarize_p: float = 0.1                       # invert pixels >= 0.5
    blur_p: float = 0.3
    blur_sigma: Tuple[float, float] = (0.1, 1.5)
    noise_p: float = 0.3
    noise_std: float = 0.05
    # spatial (image + segmentation)
    crop_pad: float = 0.2                         # random crop after padding by crop_pad * size
    hflip_p: float = 0.5
    vflip_p: float = 0.5

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "AugmentConfig":
        d = dict(d or {})
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown augmentation keys: {sorted(unknown)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def _pick(n: int, p: float, device) -> torch.Tensor:
    return torch.rand(n, device=device) < p


def _uniform(n: int, lo: float, hi: float, device) -> torch.Tensor:
    return torch.empty(n, device=device).uniform_(lo, hi)


def _gray(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x.unbind(1)
    return (_LUMA[0] * r + _LUMA[1] * g + _LUMA[2] * b).unsqueeze(1)


def _where(mask: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.where(mask.view(-1, 1, 1, 1), a, b)


def _rotate_hue(x: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
    """Hue rotation in YIQ space by `turns` (fraction of a full turn) per image."""
    m = _RGB_TO_YIQ.to(x)
    yiq = torch.einsum("ij,njhw->nihw", m, x)
    a = turns * 2 * math.pi
    cos, sin = a.cos().view(-1, 1, 1), a.sin().view(-1, 1, 1)
    i, q = yiq[:, 1], yiq[:, 2]
    yiq = torch.stack([yiq[:, 0], cos * i - sin * q, sin * i + cos * q], dim=1)
    return torch.einsum("ij,njhw->nihw", torch.linalg.inv(m), yiq)


def _gaussian_blur(x: torch.Tensor, sigma: torch.Tensor, max_sigma: float) -> torch.Tensor:
    """Separable Gaussian blur with a different sigma per image."""
    n, c, h, w = x.shape
    radius = int(math.ceil(3 * max_sigma))
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t.view(1, -1) / sigma.view(-1, 1)) ** 2)
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(c, 0)  # (n*c, 2r+1)
    y = x.reshape(1, n * c, h, w)
    y = F.pad(y, (radius, radius, 0, 0), mode="replicate")
    y = F.conv2d(y, k.view(n * c, 1, 1, -1), groups=n * c)
    y = F.pad(y, (0, 0, radius, radius), mode="replicate")
    y = F.conv2d(y, k.view(n * c, 1, -1, 1), groups=n * c)
    return y.view(n, c, h, w)


def photometric(x: torch.Tensor, cfg: AugmentConfig) -> torch.Tensor:
    """x: (N, 3, H, W) RGB in [0, 1]."""
    n, dev = x.shape[0], x.device
    on = _pick(n, cfg.color_p, dev)
    f = _uniform(n, 1 - cfg.brightness, 1 + cfg.brightness, dev).view(-1, 1, 1, 1)
    x = _where(on, (x * f).clamp(0, 1), x)
    f = _uniform(n, 1 - cfg.contrast, 1 + cfg.contrast, dev).view(-1, 1, 1, 1)
    mean = _gray(x).mean((2, 3), keepdim=True)
    x = _where(on, ((x - mean) * f + mean).clamp(0, 1), x)
    f = _uniform(n, *cfg.saturation, dev).view(-1, 1, 1, 1)
    g = _gray(x)
    x = _where(on, ((x - g) * f + g).clamp(0, 1), x)
    x = _where(on, _rotate_hue(x, _uniform(n, -cfg.hue, cfg.hue, dev)).clamp(0, 1), x)

    x = _where(_pick(n, cfg.grayscale_p, dev), _gray(x).expand_as(x), x)
    x = _where(_pick(n, cfg.solarize_p, dev), torch.where(x >= 0.5, 1 - x, x), x)
    blur = _pick(n, cfg.blur_p, dev)
    if blur.any():
        sigma = _uniform(n, *cfg.blur_sigma, dev)
        x = _where(blur, _gaussian_blur(x, sigma, cfg.blur_sigma[1]), x)
    noise = _pick(n, cfg.noise_p, dev).view(-1, 1, 1, 1)
    x = x + noise * torch.randn_like(x) * cfg.noise_std
    return x.clamp(0, 1)


def spatial(x: torch.Tensor, seg: torch.Tensor, cfg: AugmentConfig):
    """Same random crop (integer-pixel shift) and flips for image and segmentation.

    x: (N, 3, H, W); seg: (N, H, W). Image borders are replicated, segmentation borders are 0.
    """
    n, _, h, w = x.shape
    dev = x.device
    pad_h, pad_w = int(round(cfg.crop_pad * h)), int(round(cfg.crop_pad * w))
    dy = torch.randint(-pad_h, pad_h + 1, (n,), device=dev)
    dx = torch.randint(-pad_w, pad_w + 1, (n,), device=dev)
    ys = torch.arange(h, device=dev).view(1, h) + dy.view(-1, 1)            # (N, H)
    xs = torch.arange(w, device=dev).view(1, w) + dx.view(-1, 1)            # (N, W)
    ys = torch.where(_pick(n, cfg.vflip_p, dev).view(-1, 1), ys.flip(1), ys)
    xs = torch.where(_pick(n, cfg.hflip_p, dev).view(-1, 1), xs.flip(1), xs)
    inside = ((ys >= 0) & (ys < h)).view(n, h, 1) & ((xs >= 0) & (xs < w)).view(n, 1, w)
    yi = ys.clamp(0, h - 1).view(n, 1, h, 1).expand(n, 1, h, w)
    xi = xs.clamp(0, w - 1).view(n, 1, 1, w).expand(n, 1, h, w)
    idx = (yi * w + xi).flatten(2)                                           # (N, 1, H*W)
    x = x.flatten(2).gather(2, idx.expand(n, x.shape[1], h * w)).view_as(x)
    seg = seg.flatten(1).gather(1, idx.view(n, h * w)).view(n, h, w)
    seg = torch.where(inside, seg, torch.zeros_like(seg))
    return x, seg


def augment(x: torch.Tensor, seg: torch.Tensor, cfg: AugmentConfig):
    """x: (N, 3, H, W) RGB in [0, 1]; seg: (N, H, W) element IDs."""
    if not cfg.enabled:
        return x, seg
    x = photometric(x, cfg)
    return spatial(x, seg, cfg)
