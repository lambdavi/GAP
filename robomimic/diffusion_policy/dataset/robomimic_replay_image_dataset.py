from typing import Dict, List, Optional, Tuple
import torch
import numpy as np
import h5py
from tqdm import tqdm
import zarr
import os
import shutil
import copy
import json
import logging
import hashlib
from filelock import FileLock
from threadpoolctl import threadpool_limits
import concurrent.futures
import multiprocessing
try:
    import cv2
except ImportError:
    cv2 = None
import torchvision.transforms.functional as TF
from omegaconf import OmegaConf
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.dataset.base_dataset import BaseImageDataset, LinearNormalizer
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.model.common.rotation_transformer import RotationTransformer
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, Jpeg2k
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler, get_val_mask, downsample_mask
from diffusion_policy.common.normalize_util import (
    robomimic_abs_action_only_normalizer_from_stat,
    robomimic_abs_action_only_dual_arm_normalizer_from_stat,
    get_range_normalizer_from_stat,
    get_image_range_normalizer,
    get_identity_normalizer_from_stat,
    array_to_stats
)
register_codecs()


def _replay_from_zip_mmap(cache_zarr_path: str):
    """Open on-disk zip cache read-only; avoids decompressing the whole store into RAM."""
    store = zarr.ZipStore(cache_zarr_path, mode="r")
    root = zarr.group(store=store)
    return store, ReplayBuffer.create_from_group(root)


def _subset_episode_indices(
    n_episodes: int,
    val_ratio: float,
    seed: int,
    max_train_episodes: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Same train / val selection as the full-dataset path, but returns only HDF5
    demo indices to load: subsampled train episodes ∪ val-split episodes.

    Returns:
        keep_idx: sorted demo indices to pass to _convert_robomimic_to_replay
        train_mask_remapped: shape (len(keep_idx),) booleans — training mask in
            the compact replay (used instead of recomputing from full n_episodes)
    """
    val_mask = get_val_mask(n_episodes=n_episodes, val_ratio=val_ratio, seed=seed)
    train_pool = ~val_mask
    train_mask_full = downsample_mask(
        mask=train_pool, max_n=max_train_episodes, seed=seed
    )
    keep_idx = np.sort(
        np.union1d(np.nonzero(train_mask_full)[0], np.nonzero(val_mask)[0])
    ).astype(np.int64)
    train_remapped = train_mask_full[keep_idx]
    return keep_idx, train_remapped


def _cache_path_suffix(
    shape_meta: dict,
    cache_subset_episodes: bool,
    max_train_episodes: Optional[int],
    val_ratio: float,
    seed: int,
    n_kept: int,
) -> str:
    parts: List[str] = []
    if cache_subset_episodes:
        m = max_train_episodes if max_train_episodes is not None else "all"
        vr = int(round(float(val_ratio) * 1_000_000))
        parts.append(f".subset_m{m}_vr{vr}_s{seed}_k{n_kept}")
    if shape_meta is not None and "obs" in shape_meta:
        obs_shape_meta = shape_meta["obs"]
        rgb_shapes: List[str] = []
        for key in sorted(obs_shape_meta.keys()):
            attr = obs_shape_meta[key]
            if attr.get("type") == "rgb":
                shape = attr["shape"]
                if len(shape) == 3:
                    rgb_shapes.append(f"{shape[1]}_{shape[2]}")
        if len(rgb_shapes) > 0:
            parts.append(f".rgb_{'_'.join(rgb_shapes)}")
    parts.append(".zarr.zip")
    return "".join(parts)


class RobomimicReplayImageDataset(BaseImageDataset):
    def __init__(self,
            shape_meta: dict,
            dataset_path: str,
            horizon=1,
            pad_before=0,
            pad_after=0,
            n_obs_steps=None,
            abs_action=False,
            rotation_rep='rotation_6d', # ignored when abs_action=False
            use_legacy_normalizer=False,
            use_cache=False,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            cache_subset_episodes: bool = False,
            # If True (default), load *.zarr.zip read-only without copying into RAM
            # (avoids cgroup OOM on Slurm --mem with large image caches).
            cache_mmap: bool = True,
        ):
        rotation_transformer = RotationTransformer(
            from_rep='axis_angle', to_rep=rotation_rep)

        self._zarr_cache_store = None
        self._cache_zarr_path: Optional[str] = None
        self._cache_owner_pid: int = os.getpid()

        episode_indices: Optional[np.ndarray] = None
        remapped_train_mask: Optional[np.ndarray] = None
        if cache_subset_episodes:
            with h5py.File(dataset_path, "r") as f:
                n_episodes = len(f["data"])
            keep_idx, remapped_train_mask = _subset_episode_indices(
                n_episodes=n_episodes,
                val_ratio=val_ratio,
                seed=seed,
                max_train_episodes=max_train_episodes,
            )
            episode_indices = keep_idx
            print(
                f"cache_subset_episodes=True: building replay from "
                f"{len(keep_idx)} / {n_episodes} HDF5 demos "
                f"(subsampled train ∪ val split)."
            )

        replay_buffer = None
        if use_cache:
            n_kept = len(episode_indices) if episode_indices is not None else 0
            cache_zarr_path = dataset_path + _cache_path_suffix(
                shape_meta=shape_meta,
                cache_subset_episodes=cache_subset_episodes,
                max_train_episodes=max_train_episodes,
                val_ratio=val_ratio,
                seed=seed,
                n_kept=n_kept,
            )
            self._cache_zarr_path = cache_zarr_path
            cache_lock_path = cache_zarr_path + ".lock"

            print("Acquiring lock on cache.")
            with FileLock(cache_lock_path):
                if not os.path.exists(cache_zarr_path):
                    # cache does not exists
                    try:
                        print("Cache does not exist. Creating!")
                        replay_buffer = _convert_robomimic_to_replay(
                            store=zarr.MemoryStore(),
                            shape_meta=shape_meta,
                            dataset_path=dataset_path,
                            abs_action=abs_action,
                            rotation_transformer=rotation_transformer,
                            episode_indices=episode_indices,
                        )
                        print("Saving cache to disk.")
                        with zarr.ZipStore(cache_zarr_path) as zip_store:
                            replay_buffer.save_to_store(store=zip_store)
                        del replay_buffer
                        replay_buffer = None
                        if cache_mmap:
                            print("Reopening cache from disk (read-through zip, low RAM).")
                            self._zarr_cache_store, replay_buffer = _replay_from_zip_mmap(
                                cache_zarr_path
                            )
                        else:
                            with zarr.ZipStore(cache_zarr_path, mode="r") as zip_store:
                                replay_buffer = ReplayBuffer.copy_from_store(
                                    src_store=zip_store, store=zarr.MemoryStore()
                                )
                    except Exception as e:
                        if os.path.exists(cache_zarr_path):
                            shutil.rmtree(cache_zarr_path)
                        raise e
                else:
                    print("Loading cached ReplayBuffer from Disk.")
                    try:
                        if cache_mmap:
                            self._zarr_cache_store, replay_buffer = _replay_from_zip_mmap(
                                cache_zarr_path
                            )
                            print("Loaded (mmap from zip)!")
                        else:
                            with zarr.ZipStore(cache_zarr_path, mode="r") as zip_store:
                                replay_buffer = ReplayBuffer.copy_from_store(
                                    src_store=zip_store, store=zarr.MemoryStore()
                                )
                            print("Loaded!")
                    except Exception as e:
                        print(f"Cache file appears corrupted ({e}). Deleting and regenerating...")
                        if os.path.exists(cache_zarr_path):
                            os.remove(cache_zarr_path)
                        replay_buffer = _convert_robomimic_to_replay(
                            store=zarr.MemoryStore(),
                            shape_meta=shape_meta,
                            dataset_path=dataset_path,
                            abs_action=abs_action,
                            rotation_transformer=rotation_transformer,
                            episode_indices=episode_indices,
                        )
                        print("Saving regenerated cache to disk.")
                        try:
                            with zarr.ZipStore(cache_zarr_path) as zip_store:
                                replay_buffer.save_to_store(store=zip_store)
                        except Exception as save_e:
                            if os.path.exists(cache_zarr_path):
                                os.remove(cache_zarr_path)
                            raise save_e
                        print("Regenerated cache saved.")
                        del replay_buffer
                        replay_buffer = None
                        if cache_mmap:
                            print("Reopening regenerated cache from disk (read-through zip).")
                            self._zarr_cache_store, replay_buffer = _replay_from_zip_mmap(
                                cache_zarr_path
                            )
                        else:
                            with zarr.ZipStore(cache_zarr_path, mode="r") as zip_store:
                                replay_buffer = ReplayBuffer.copy_from_store(
                                    src_store=zip_store, store=zarr.MemoryStore()
                                )
        else:
            replay_buffer = _convert_robomimic_to_replay(
                store=zarr.MemoryStore(),
                shape_meta=shape_meta,
                dataset_path=dataset_path,
                abs_action=abs_action,
                rotation_transformer=rotation_transformer,
                episode_indices=episode_indices,
            )

        rgb_keys = list()
        lowdim_keys = list()
        segmentation_keys = list()
        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            type = attr.get('type', 'low_dim')
            if type == 'rgb':
                rgb_keys.append(key)
            elif type == 'low_dim':
                lowdim_keys.append(key)
            elif type == 'segmentation':
                segmentation_keys.append(key)
        
        for key in rgb_keys + lowdim_keys + segmentation_keys:
            if key not in replay_buffer:
                msg = f"Key {key} not found in ReplayBuffer at {dataset_path}. "
                if use_cache:
                    msg += f"This is likely because the cache {dataset_path}.zarr.zip was generated with a different shape_meta. Please delete the cache file and try again."
                else:
                    msg += f"This means the dataset file {dataset_path} does not contain key {key}."
                raise KeyError(msg)
        
        # for key in rgb_keys:
        #     replay_buffer[key].compressor.numthreads=1

        key_first_k = dict()
        if n_obs_steps is not None:
            # only take first k obs from images
            for key in rgb_keys + lowdim_keys + segmentation_keys:
                key_first_k[key] = n_obs_steps

        if remapped_train_mask is not None:
            train_mask = remapped_train_mask
        else:
            val_mask = get_val_mask(
                n_episodes=replay_buffer.n_episodes,
                val_ratio=val_ratio,
                seed=seed,
            )
            train_mask = ~val_mask
            train_mask = downsample_mask(
                mask=train_mask, max_n=max_train_episodes, seed=seed
            )
        print(
            f"Training on {np.sum(train_mask)} episodes out of {replay_buffer.n_episodes} total episodes."
        )
        logging.info(
            f"Training on {np.sum(train_mask)} episodes out of {replay_buffer.n_episodes} total episodes."
        )

        sampler = SequenceSampler(
            replay_buffer=replay_buffer, 
            sequence_length=horizon,
            pad_before=pad_before, 
            pad_after=pad_after,
            episode_mask=train_mask,
            key_first_k=key_first_k)
        
        self.replay_buffer = replay_buffer
        self.sampler = sampler
        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.segmentation_keys = segmentation_keys
        self.abs_action = abs_action
        self.n_obs_steps = n_obs_steps
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.use_legacy_normalizer = use_legacy_normalizer
        self.key_first_k = key_first_k

    def _ensure_local_cache_handle(self):
        """Reopen zip-backed replay in each DataLoader worker process."""
        if self._cache_zarr_path is None:
            return
        current_pid = os.getpid()
        if current_pid == self._cache_owner_pid:
            return

        # Close inherited parent-process handle before reopening.
        if self._zarr_cache_store is not None:
            try:
                self._zarr_cache_store.close()
            except Exception:
                pass
        self._zarr_cache_store, self.replay_buffer = _replay_from_zip_mmap(
            self._cache_zarr_path
        )
        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=self.train_mask,
            key_first_k=self.key_first_k,
        )
        self._cache_owner_pid = current_pid

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=self.horizon,
            pad_before=self.pad_before, 
            pad_after=self.pad_after,
            episode_mask=~self.train_mask
            )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()

        # action
        stat = array_to_stats(self.replay_buffer['action'])
        if self.abs_action:
            if stat['mean'].shape[-1] > 10:
                # dual arm
                this_normalizer = robomimic_abs_action_only_dual_arm_normalizer_from_stat(stat)
            else:
                this_normalizer = robomimic_abs_action_only_normalizer_from_stat(stat)
            
            if self.use_legacy_normalizer:
                this_normalizer = normalizer_from_stat(stat)
        else:
            # already normalized
            this_normalizer = get_identity_normalizer_from_stat(stat)
        normalizer['action'] = this_normalizer

        # obs
        for key in self.lowdim_keys:
            stat = array_to_stats(self.replay_buffer[key])

            if key.endswith('pos'):
                this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith('quat'):
                # quaternion is in [-1,1] already
                this_normalizer = get_identity_normalizer_from_stat(stat)
            elif key.endswith('qpos'):
                this_normalizer = get_range_normalizer_from_stat(stat)
            else:
                raise RuntimeError('unsupported')
            normalizer[key] = this_normalizer

        # image
        for key in self.rgb_keys:
            normalizer[key] = get_image_range_normalizer()
            
        # segmentation
        for key in self.segmentation_keys:
            # Cast to float32 effectively for the stats to avoid dtype mismatch in normalizer
            # We don't need to load the whole array if it's large, but array_to_stats might handle it.
            # Ideally we just construct the identity normalizer manually to be safe.
            
            # Since it is identity, we just need ANY stats with correct shape and float dtype
            sample = self.replay_buffer[key][:1] # (1, H, W, 1) or (1, 1)
            # Make sure it's float32
            dummy_stat = {
                'min': np.zeros_like(sample, dtype=np.float32),
                'max': np.ones_like(sample, dtype=np.float32),
                'mean': np.zeros_like(sample, dtype=np.float32),
                'std': np.ones_like(sample, dtype=np.float32)
            }
            # Remove batch dim if present in stats? array_to_stats reduces over batch.
            # array_to_stats(x) -> min/max/mean/std of shape x.shape[1:] if reduce over 0
            
            # Let's rely on array_to_stats but force float32
            # Use a small slice to avoid OOM if we cast the whole thing
            # But we need real stats if we wanted real normalization. Here we want identity.
            # So creating dummy stats is enough.
            
            # Shape for normalizer is usually (C, H, W) or (D,)
            # replay_buffer[key] is (N, C, H, W) or (N, H, W, C) depending on how it was stored.
            # ReplayBuffer normally stores image as (N, H, W, C).
            # normalize_util usually expects stats to match the tensor shape processed by normalizer.
            # But SingleFieldLinearNormalizer expects input_stats_dict to match input tensor shape.
            
            # Since we cast to float32 in __getitem__, the input to normalizer during training will be float32.
            # So our stats must be float32.
            
            # We can just iterate over the array in chunks if we really wanted stats, but for Identity we don't need real stats.
            # However, the normalizer stores input_stats.
            
            # Use the first element to determine shape
            tensor_shape = self.replay_buffer[key].shape[1:] # (H, W, C)
            dummy_stat = {
                'min': np.zeros(tensor_shape, dtype=np.float32),
                'max': np.ones(tensor_shape, dtype=np.float32),
                'mean': np.zeros(tensor_shape, dtype=np.float32),
                'std': np.ones(tensor_shape, dtype=np.float32)
            }
            normalizer[key] = get_identity_normalizer_from_stat(dummy_stat)
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer['action'])

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._ensure_local_cache_handle()
        threadpool_limits(1)
        data = self.sampler.sample_sequence(idx)

        # to save RAM, only return first n_obs_steps of OBS
        # since the rest will be discarded anyway.
        # when self.n_obs_steps is None
        # this slice does nothing (takes all)
        T_slice = slice(self.n_obs_steps)

        obs_dict = dict()
        for key in self.rgb_keys:
            # move channel last to channel first
            # T,H,W,C
            # convert uint8 image to float32
            obs_dict[key] = np.moveaxis(data[key][T_slice],-1,1
                ).astype(np.float32) / 255.
            # T,C,H,W
            del data[key]
        for key in self.lowdim_keys:
            obs_dict[key] = data[key][T_slice].astype(np.float32)
            del data[key]
        for key in self.segmentation_keys:
            obs_dict[key] = np.moveaxis(data[key][T_slice], -1, 1).astype(np.float32)
            del data[key]

        torch_data = {
            'obs': dict_apply(obs_dict, torch.from_numpy),
            'action': torch.from_numpy(data['action'].astype(np.float32))
        }
        return torch_data


def _convert_actions(raw_actions, abs_action, rotation_transformer):
    actions = raw_actions
    if abs_action:
        is_dual_arm = False
        if raw_actions.shape[-1] == 14:
            # dual arm
            raw_actions = raw_actions.reshape(-1,2,7)
            is_dual_arm = True

        pos = raw_actions[...,:3]
        rot = raw_actions[...,3:6]
        gripper = raw_actions[...,6:]
        rot = rotation_transformer.forward(rot)
        raw_actions = np.concatenate([
            pos, rot, gripper
        ], axis=-1).astype(np.float32)
    
        if is_dual_arm:
            raw_actions = raw_actions.reshape(-1,20)
        actions = raw_actions
    return actions


def _convert_robomimic_to_replay(
    store,
    shape_meta,
    dataset_path,
    abs_action,
    rotation_transformer,
    n_workers=None,
    max_inflight_tasks=None,
    episode_indices: Optional[np.ndarray] = None,
):
    if n_workers is None:
        n_workers = multiprocessing.cpu_count()
    if max_inflight_tasks is None:
        max_inflight_tasks = n_workers * 5

    # parse shape_meta
    rgb_keys = list()
    lowdim_keys = list()
    segmentation_keys = list()
    # construct compressors and chunks
    obs_shape_meta = shape_meta['obs']
    for key, attr in obs_shape_meta.items():
        shape = attr['shape']
        type = attr.get('type', 'low_dim')
        if type == 'rgb':
            rgb_keys.append(key)
        elif type == 'low_dim':
            lowdim_keys.append(key)
        elif type == 'segmentation':
            segmentation_keys.append(key)

    root = zarr.group(store)
    data_group = root.require_group('data', overwrite=True)
    meta_group = root.require_group('meta', overwrite=True)

    with h5py.File(dataset_path) as file:
        demos = file["data"]
        n_total = len(demos)
        if episode_indices is None:
            episode_indices = np.arange(n_total, dtype=np.int64)
        else:
            episode_indices = np.asarray(episode_indices, dtype=np.int64)
        if episode_indices.size == 0:
            raise ValueError("episode_indices is empty; nothing to convert.")
        if np.any(episode_indices < 0) or np.any(episode_indices >= n_total):
            raise ValueError(
                f"episode_indices out of range [0, {n_total - 1}]: {episode_indices}"
            )

        episode_ends = list()
        prev_end = 0
        for i in episode_indices:
            demo = demos[f"demo_{int(i)}"]
            episode_length = demo["actions"].shape[0]
            episode_end = prev_end + episode_length
            prev_end = episode_end
            episode_ends.append(episode_end)
        n_steps = episode_ends[-1]
        episode_starts = [0] + episode_ends[:-1]
        _ = meta_group.array(
            "episode_ends", episode_ends, dtype=np.int64, compressor=None, overwrite=True
        )

        # save lowdim data
        for key in tqdm(lowdim_keys + ["action"], desc="Loading lowdim data"):
            data_key = "obs/" + key
            if key == "action":
                data_key = "actions"
            this_data = list()
            for i in episode_indices:
                demo = demos[f"demo_{int(i)}"]
                this_data.append(demo[data_key][:].astype(np.float32))
            this_data = np.concatenate(this_data, axis=0)
            if key == 'action':
                this_data = _convert_actions(
                    raw_actions=this_data,
                    abs_action=abs_action,
                    rotation_transformer=rotation_transformer
                )
                assert this_data.shape == (n_steps,) + tuple(shape_meta['action']['shape'])
            else:
                assert this_data.shape == (n_steps,) + tuple(shape_meta['obs'][key]['shape'])
            _ = data_group.array(
                name=key,
                data=this_data,
                shape=this_data.shape,
                chunks=this_data.shape,
                compressor=None,
                dtype=this_data.dtype
            )
        
        def img_copy(zarr_arr, zarr_idx, hdf5_arr, hdf5_idx, shape):
            try:
                img = hdf5_arr[hdf5_idx]
                c, h, w = shape
                if (h, w) != img.shape[:2]:
                    # resize
                    # The user confirmed cv2 is available, so we prioritize it.
                    # Fallback to pure python/torch implementation if needed, but cv2 is faster.
                    if cv2 is not None:
                         img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                    else:
                        # Should not happen given user statement, but safe fallback
                        import torchvision.transforms.functional as TF
                        import torch 
                        t_img = torch.from_numpy(img).permute(2, 0, 1)
                        t_img = TF.resize(t_img, (h, w), interpolation=TF.InterpolationMode.BILINEAR)
                        img = t_img.permute(1, 2, 0).numpy()
                        
                zarr_arr[zarr_idx] = img
                # make sure we can successfully decode
                _ = zarr_arr[zarr_idx]
                return True
            except Exception as e:
                return False
        
        # get dtypes for segmentation keys
        seg_dtypes = dict()
        if len(segmentation_keys) > 0:
            first_demo = demos[f"demo_{int(episode_indices[0])}"]
            for key in segmentation_keys:
                seg_dtypes[key] = first_demo['obs'][key].dtype

        with tqdm(total=n_steps*(len(rgb_keys)+len(segmentation_keys)), desc="Loading image data", mininterval=1.0) as pbar:
            # one chunk per thread, therefore no synchronization needed
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = set()
                for key in rgb_keys:
                    data_key = 'obs/' + key
                    shape = tuple(shape_meta['obs'][key]['shape'])
                    c,h,w = shape
                    this_compressor = None # TODO: HERE CHANGED
                    img_arr = data_group.require_dataset(
                        name=key,
                        shape=(n_steps,h,w,c),
                        chunks=(1,h,w,c),
                        compressor=this_compressor,
                        dtype=np.uint8
                    )
                    for local_epi, episode_idx in enumerate(episode_indices):
                        demo = demos[f"demo_{int(episode_idx)}"]
                        hdf5_arr = demo["obs"][key]
                        for hdf5_idx in range(hdf5_arr.shape[0]):
                            if len(futures) >= max_inflight_tasks:
                                # limit number of inflight tasks
                                completed, futures = concurrent.futures.wait(futures, 
                                    return_when=concurrent.futures.FIRST_COMPLETED)
                                for f in completed:
                                    if not f.result():
                                        raise RuntimeError('Failed to encode image!')
                                pbar.update(len(completed))

                            zarr_idx = episode_starts[local_epi] + hdf5_idx
                            futures.add(
                                executor.submit(img_copy, 
                                img_arr, zarr_idx, hdf5_arr, hdf5_idx, shape))

                for key in segmentation_keys:
                    data_key = 'obs/' + key
                    shape = tuple(shape_meta['obs'][key]['shape'])
                    c,h,w = shape
                    this_compressor = None
                    img_arr = data_group.require_dataset(
                        name=key,
                        shape=(n_steps,h,w,c),
                        chunks=(1,h,w,c),
                        compressor=this_compressor,
                        dtype=seg_dtypes[key]
                    )
                    for local_epi, episode_idx in enumerate(episode_indices):
                        demo = demos[f"demo_{int(episode_idx)}"]
                        hdf5_arr = demo["obs"][key]
                        for hdf5_idx in range(hdf5_arr.shape[0]):
                            if len(futures) >= max_inflight_tasks:
                                # limit number of inflight tasks
                                completed, futures = concurrent.futures.wait(futures, 
                                    return_when=concurrent.futures.FIRST_COMPLETED)
                                for f in completed:
                                    if not f.result():
                                        raise RuntimeError('Failed to encode image!')
                                pbar.update(len(completed))

                            zarr_idx = episode_starts[local_epi] + hdf5_idx
                            futures.add(
                                executor.submit(img_copy, 
                                    img_arr, zarr_idx, hdf5_arr, hdf5_idx, shape))

                completed, futures = concurrent.futures.wait(futures)
                for f in completed:
                    if not f.result():
                        raise RuntimeError('Failed to encode image!')
                pbar.update(len(completed))

    replay_buffer = ReplayBuffer(root)
    return replay_buffer

def normalizer_from_stat(stat):
    max_abs = np.maximum(stat['max'].max(), np.abs(stat['min']).max())
    scale = np.full_like(stat['max'], fill_value=1/max_abs)
    offset = np.zeros_like(stat['max'])
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale,
        offset=offset,
        input_stats_dict=stat
    )


