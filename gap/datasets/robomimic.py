"""Lightweight RoboMimic HDF5 dataset for GAP pretraining (RGB + segmentation only)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


RGB_KEYS = ["agentview_image", "robot0_eye_in_hand_image"]
SEG_KEYS = [
    "agentview_segmentation_element",
    "robot0_eye_in_hand_segmentation_element",
]


class RobomimicPretrainDataset(Dataset):
    """
    Loads RoboMimic image_seg.hdf5 episodes into memory and samples short
    observation windows for GAP pretraining.
    """

    def __init__(
        self,
        dataset_path: str,
        horizon: int = 2,
        image_size: int = 84,
        val_ratio: float = 0.02,
        seed: int = 42,
        train: bool = True,
        max_demos: Optional[int] = None,
    ):
        self.horizon = horizon
        self.image_size = image_size
        self.samples: List[Tuple[int, int]] = []

        with h5py.File(dataset_path, "r") as f:
            demo_keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[-1]))
            if max_demos is not None:
                demo_keys = demo_keys[:max_demos]
            n_demos = len(demo_keys)
            rng = np.random.default_rng(seed)
            val_mask = np.zeros(n_demos, dtype=bool)
            if val_ratio > 0:
                n_val = max(1, int(n_demos * val_ratio))
                val_mask[rng.choice(n_demos, n_val, replace=False)] = True
            train_mask = ~val_mask

            self.rgb_data: List[np.ndarray] = []
            self.seg_data: List[np.ndarray] = []

            for i, demo_key in enumerate(demo_keys):
                use = train_mask[i] if train else val_mask[i]
                if not use:
                    continue
                demo = f["data"][demo_key]
                rgb_cams = [demo["obs"][k][:].astype(np.uint8) for k in RGB_KEYS]
                seg_cams = [demo["obs"][k][:].astype(np.float32) for k in SEG_KEYS]
                # (T, H, W, C) -> (T, C, H, W)
                rgb_cams = [np.transpose(x, (0, 3, 1, 2)) for x in rgb_cams]
                seg_cams = [x.squeeze(-1) if x.ndim == 4 else x for x in seg_cams]
                rgb = np.stack(rgb_cams, axis=1)  # (T, N, C, H, W)
                seg = np.stack(seg_cams, axis=1)  # (T, N, H, W)
                self.rgb_data.append(rgb)
                self.seg_data.append(seg)
                ep_len = rgb.shape[0]
                for start in range(0, ep_len - horizon + 1):
                    self.samples.append((len(self.rgb_data) - 1, start))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_idx, start = self.samples[idx]
        end = start + self.horizon
        rgb = torch.from_numpy(self.rgb_data[ep_idx][start:end].copy())
        seg = torch.from_numpy(self.seg_data[ep_idx][start:end].copy())
        return {"rgb": rgb, "seg": seg}
