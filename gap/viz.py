"""Keypoint and spatial-softmax visualizations for GAP pretraining."""

from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import torch.nn as nn


def _to_display_rgb(rgb: np.ndarray) -> np.ndarray:
    """(3, H, W) or (H, W, 3) float/uint8 -> (H, W, 3) float in [0, 1]."""
    if rgb.ndim == 3 and rgb.shape[0] in (1, 3):
        rgb = np.transpose(rgb, (1, 2, 0))
    if rgb.dtype == np.uint8 or rgb.max() > 1.1:
        rgb = rgb.astype(np.float32) / 255.0
    return np.clip(rgb, 0.0, 1.0)


def _fig_to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[..., :3].copy()


def render_keypoint_overlay(
    rgb_cams: np.ndarray,
    keypoints_cams: np.ndarray,
    camera_titles: Optional[List[str]] = None,
) -> np.ndarray:
    """
    rgb_cams: (N, 3, H, W)
    keypoints_cams: (N, K, 2) in [-1, 1]
    Returns RGB uint8 image.
    """
    n_cams = rgb_cams.shape[0]
    if camera_titles is None:
        camera_titles = [f"Cam {i}" for i in range(n_cams)]

    fig, axes = plt.subplots(1, n_cams, figsize=(4 * n_cams, 4), squeeze=False)
    cmap = cm.get_cmap("gist_ncar")
    k_total = keypoints_cams.shape[1]

    for i in range(n_cams):
        ax = axes[0, i]
        img = _to_display_rgb(rgb_cams[i])
        h, w = img.shape[:2]
        ax.imshow(img)
        ax.set_title(camera_titles[i])
        ax.axis("off")

        kps = keypoints_cams[i]
        for k in range(kps.shape[0]):
            kx, ky = kps[k]
            cx = (kx + 1) / 2 * w
            cy = (ky + 1) / 2 * h
            color = cmap(k / max(k_total, 1))
            ax.plot(cx, cy, marker="+", color=color, markersize=10, markeredgewidth=2)
            ax.text(cx + 2, cy + 2, str(k), color=color, fontsize=8, fontweight="bold")

    plt.tight_layout()
    img_data = _fig_to_rgb(fig)
    plt.close(fig)
    return img_data


def _stats_for_camera(
    encoder: nn.Module,
    cam_idx: int,
    num_cameras: int,
    time_idx: int,
    separate_weights: bool,
) -> Optional[Dict[str, torch.Tensor]]:
    if not hasattr(encoder, "post_adapters"):
        return None

    adapters = encoder.post_adapters
    if separate_weights and len(adapters) == num_cameras:
        adapter = adapters[cam_idx]
    else:
        adapter = adapters[0]

    pool = getattr(adapter, "pool", None)
    if pool is None or not hasattr(pool, "latest_stats") or pool.latest_stats is None:
        return None

    full_stats = pool.latest_stats
    if separate_weights and len(adapters) == num_cameras:
        idx = time_idx
    else:
        idx = time_idx * num_cameras + cam_idx

    if full_stats["expected_xy"].shape[0] <= idx:
        return None
    return {k: v[idx] for k, v in full_stats.items()}


def render_spatial_softmax_viz(
    rgb_cams: np.ndarray,
    encoder: nn.Module,
    num_cameras: int,
    time_idx: int,
    separate_weights: bool,
    camera_titles: Optional[List[str]] = None,
) -> Optional[np.ndarray]:
    """Overlay spatial-softmax means and variance ellipses (ManiSkill-style)."""
    n_cams = rgb_cams.shape[0]
    if camera_titles is None:
        camera_titles = [f"Cam {i}" for i in range(n_cams)]

    fig, axes = plt.subplots(1, n_cams, figsize=(4 * n_cams, 4), squeeze=False)
    any_panel = False

    for cam_idx in range(n_cams):
        ax = axes[0, cam_idx]
        img = _to_display_rgb(rgb_cams[cam_idx])
        h, w = img.shape[:2]
        ax.imshow(img, alpha=0.5)
        ax.set_title(camera_titles[cam_idx])
        ax.axis("off")

        stats = _stats_for_camera(encoder, cam_idx, num_cameras, time_idx, separate_weights)
        if stats is None:
            continue

        any_panel = True
        expected_xy = stats["expected_xy"]
        var_x = stats["var_x"]
        var_y = stats["var_y"]
        cov_xy = stats["cov_xy"]
        k = expected_xy.shape[0]

        for ki in range(k):
            ex_norm = expected_xy[ki, 0].item()
            ey_norm = expected_xy[ki, 1].item()
            ex = (ex_norm + 1) / 2 * w
            ey = (ey_norm + 1) / 2 * h

            scale_x_sq = (w / 2) ** 2
            scale_y_sq = (h / 2) ** 2
            scale_xy = (w / 2) * (h / 2)
            vx = var_x[ki].item() * scale_x_sq
            vy = var_y[ki].item() * scale_y_sq
            vxy = cov_xy[ki].item() * scale_xy

            metric_norm = var_x[ki].item() + var_y[ki].item()
            is_confused = metric_norm > 0.05
            color = "red" if is_confused else "green"
            ax.plot(ex, ey, "+", color=color, markersize=8, markeredgewidth=1.5)

            if is_confused:
                cov = np.array([[vx, vxy], [vxy, vy]])
                eigvals, eigvecs = np.linalg.eig(cov)
                eigvals = np.sqrt(np.abs(eigvals))
                angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
                ell = patches.Ellipse(
                    xy=(ex, ey),
                    width=eigvals[0] * 4,
                    height=eigvals[1] * 4,
                    angle=angle,
                    edgecolor="red",
                    facecolor="none",
                    linestyle="--",
                    linewidth=1,
                )
                ax.add_patch(ell)

    if not any_panel:
        plt.close(fig)
        return None

    plt.tight_layout()
    img_data = _fig_to_rgb(fig)
    plt.close(fig)
    return img_data


def split_keypoints_by_camera(
    keypoints: torch.Tensor, num_cameras: int, num_keypoints: int
) -> np.ndarray:
    """(K_total, 2) or (N*K, 2) -> (N, K, 2) numpy."""
    if keypoints.dim() == 3:
        keypoints = keypoints[0]
    k_total = keypoints.shape[0]
    k_per_cam = num_keypoints if k_total == num_cameras * num_keypoints else k_total // num_cameras
    return keypoints.view(num_cameras, k_per_cam, 2).detach().cpu().numpy()
