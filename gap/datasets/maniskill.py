"""ManiSkill h5 demo dataset for GAP pretraining."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from gap._paths import ensure_maniskill_on_path


class ManiSkillPretrainDataset(Dataset):
    def __init__(
        self,
        demo_path: str,
        horizon: int = 2,
        num_demos: Optional[int] = None,
        val_ratio: float = 0.02,
        seed: int = 42,
        train: bool = True,
        num_cameras: int = 2,
    ):
        ensure_maniskill_on_path()
        from diffusion_policy.utils import load_demo_dataset

        raw = load_demo_dataset(
            demo_path,
            keys=["observations"],
            num_traj=num_demos,
            concat=False,
        )
        trajectories = raw["observations"]
        n_demos = len(trajectories)
        rng = np.random.default_rng(seed)
        val_mask = np.zeros(n_demos, dtype=bool)
        if val_ratio > 0:
            n_val = max(1, int(n_demos * val_ratio))
            val_mask[rng.choice(n_demos, n_val, replace=False)] = True
        train_mask = ~val_mask

        self.horizon = horizon
        self.num_cameras = num_cameras
        self.rgb_data: List[np.ndarray] = []
        self.seg_data: List[np.ndarray] = []
        self.samples: List[Tuple[int, int]] = []

        for i, obs in enumerate(trajectories):
            use = train_mask[i] if train else val_mask[i]
            if not use:
                continue
            rgb, seg = self._parse_obs(obs)
            self.rgb_data.append(rgb)
            self.seg_data.append(seg)
            ep_len = rgb.shape[0]
            for start in range(0, ep_len - horizon + 1):
                self.samples.append((len(self.rgb_data) - 1, start))

    def _parse_obs(self, obs) -> Tuple[np.ndarray, np.ndarray]:
        """Convert ManiSkill obs dict to (T, N, 3, H, W) rgb and (T, N, H, W) seg."""
        if isinstance(obs, dict) and "sensor_data" in obs:
            sensor = obs["sensor_data"]
            cam_names = sorted(sensor.keys())
            rgb_list, seg_list = [], []
            for cam in cam_names[: self.num_cameras]:
                cam_obs = sensor[cam]
                rgb = cam_obs["rgb"]
                if isinstance(rgb, torch.Tensor):
                    rgb = rgb.cpu().numpy()
                if rgb.ndim == 4 and rgb.shape[-1] == 3:
                    rgb = np.transpose(rgb, (0, 3, 1, 2))
                rgb_list.append(rgb.astype(np.uint8))
                seg = cam_obs.get("segmentation")
                if seg is None:
                    raise KeyError(f"Camera {cam} missing segmentation for GAP pretrain")
                if isinstance(seg, torch.Tensor):
                    seg = seg.cpu().numpy()
                if seg.ndim == 4:
                    seg = seg[..., 0]
                seg_list.append(seg.astype(np.float32))
            rgb = np.stack(rgb_list, axis=1)
            seg = np.stack(seg_list, axis=1)
            return rgb, seg
        raise ValueError(f"Unsupported ManiSkill observation format: {type(obs)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_idx, start = self.samples[idx]
        end = start + self.horizon
        rgb = torch.from_numpy(self.rgb_data[ep_idx][start:end].copy())
        seg = torch.from_numpy(self.seg_data[ep_idx][start:end].copy())
        return {"rgb": rgb, "seg": seg}
