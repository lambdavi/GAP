#!/usr/bin/env python3
"""Render RGB + per-element segmentation observations for a RoboMimic dataset.

GAP pre-training needs, for every demo step and camera, an RGB frame and the robosuite
"element" segmentation mask (geom IDs). This script replays the simulator states stored in a
robomimic hdf5 (e.g. the official Lift `demo_v15.hdf5` / `low_dim_v15.hdf5`, robosuite 1.5.x)
and writes a new hdf5 with, for each camera:

    data/demo_i/obs/<camera>_image                  (T, H, W, 3) uint8
    data/demo_i/obs/<camera>_segmentation_element   (T, H, W, 1) int32

Low-dim observations, actions, rewards, dones, states, the `mask` group and the env metadata are
copied from the source file. The env metadata gets `camera_segmentations="element"` added.

Example (paper setting: Lift, 100 demos, 84x84, agentview + wrist):

    python scripts/generate_seg_dataset.py \
        --dataset data/robomimic/datasets/lift/ph/low_dim_v15.hdf5 \
        --output data/robomimic/datasets/lift/ph/image_seg.hdf5 \
        --n 100

Segmentation IDs depend on the robosuite version. The ids in configs/conf_pretrain_lift.yaml
(71, 73, 76, 85) correspond to robosuite 1.5.1; use --print-ids to list the ids present.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # robomimic/ (diffusion_policy pkg)
import diffusion_policy.common.mujoco_py_compat  # noqa: F401,E402  (before robomimic imports)

import robomimic.utils.env_utils as EnvUtils  # noqa: E402
import robomimic.utils.file_utils as FileUtils  # noqa: E402
import robomimic.utils.obs_utils as ObsUtils  # noqa: E402


def build_env(env_meta: dict, cameras, height: int, width: int):
    env_meta = json.loads(json.dumps(env_meta))  # deep copy
    env_meta["env_kwargs"]["camera_segmentations"] = "element"
    # Register image keys so robomimic's env wrapper treats them as rgb observations.
    ObsUtils.initialize_obs_modality_mapping_from_dict(
        {"rgb": [f"{c}_image" for c in cameras], "low_dim": []}
    )
    env = EnvUtils.create_env_for_data_processing(
        env_meta=env_meta,
        camera_names=list(cameras),
        camera_height=height,
        camera_width=width,
        reward_shaping=False,
    )
    return env, env_meta


def render_obs(env, cameras):
    """Return {key: array} with vertically flipped (robomimic convention) rgb + seg frames."""
    raw = env.env._get_observations(force_update=True)
    out = {}
    for cam in cameras:
        out[f"{cam}_image"] = raw[f"{cam}_image"][::-1].copy()
        seg = raw[f"{cam}_segmentation_element"][::-1].copy()
        if seg.ndim == 2:
            seg = seg[..., None]
        out[f"{cam}_segmentation_element"] = seg.astype(np.int32)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="source robomimic hdf5 with simulator states")
    parser.add_argument("--output", required=True, help="output hdf5 path")
    parser.add_argument("--n", type=int, default=None, help="only process the first n demos")
    parser.add_argument("--cameras", nargs="+", default=["agentview", "robot0_eye_in_hand"])
    parser.add_argument("--height", type=int, default=84)
    parser.add_argument("--width", type=int, default=84)
    parser.add_argument("--print-ids", action="store_true", help="print the segmentation ids found")
    args = parser.parse_args()

    if os.path.abspath(args.dataset) == os.path.abspath(args.output):
        raise ValueError("--output must differ from --dataset")

    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=args.dataset)
    env, out_meta = build_env(env_meta, args.cameras, args.height, args.width)

    seen_ids = set()
    with h5py.File(args.dataset, "r") as src, h5py.File(args.output, "w") as dst:
        demos = sorted(src["data"].keys(), key=lambda k: int(k.split("_")[-1]))
        if args.n is not None:
            demos = demos[: args.n]
        data_grp = dst.create_group("data")
        total = 0
        for i, ep in enumerate(demos):
            s_ep = src[f"data/{ep}"]
            states = s_ep["states"][()]
            init = {"states": states[0]}
            if "model_file" in s_ep.attrs:
                init["model"] = s_ep.attrs["model_file"]

            env.reset()
            env.reset_to(init)
            frames = []
            for t in range(states.shape[0]):
                if t > 0:
                    env.reset_to({"states": states[t]})
                frames.append(render_obs(env, args.cameras))

            d_ep = data_grp.create_group(ep)
            for key in ("actions", "states", "rewards", "dones"):
                if key in s_ep:
                    d_ep.create_dataset(key, data=s_ep[key][()])
            for key, val in s_ep.attrs.items():
                d_ep.attrs[key] = val
            d_ep.attrs["num_samples"] = states.shape[0]

            obs_grp = d_ep.create_group("obs")
            if "obs" in s_ep:
                for key in s_ep["obs"]:
                    if key.endswith("_image") or "segmentation" in key:
                        continue
                    obs_grp.create_dataset(key, data=s_ep[f"obs/{key}"][()])
            for key in frames[0]:
                arr = np.stack([f[key] for f in frames], axis=0)
                obs_grp.create_dataset(key, data=arr, compression="gzip")
                if args.print_ids and "segmentation" in key:
                    seen_ids.update(np.unique(arr).tolist())

            total += states.shape[0]
            print(f"[{i + 1}/{len(demos)}] {ep}: {states.shape[0]} steps")

        if "mask" in src:
            src.copy("mask", dst)
        data_grp.attrs["total"] = total
        data_grp.attrs["env_args"] = json.dumps(out_meta, indent=4)

    if args.print_ids:
        print("segmentation ids:", sorted(seen_ids))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
