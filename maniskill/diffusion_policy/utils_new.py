import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from h5py import Dataset, File, Group
from torch.utils.data.sampler import Sampler
import copy

class SoftDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(SoftDiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # 1. Apply Sigmoid to model outputs to get probabilities [0, 1]
        probs = torch.sigmoid(logits)
        
        # 2. FLATTEN: (Batch, C, H, W) -> (Batch, -1)
        # We compute Dice per image in the batch, then average. 
        # This is "smarter" than flattening the whole batch because it prevents 
        # one easy image from dominating the loss of a hard image.
        inputs_flat = probs.view(probs.shape[0], -1)
        
        targets_flat = targets.view(targets.shape[0], -1)
        
        # 4. Compute Dice
        intersection = (inputs_flat * targets_flat).sum(1) # Sum over pixels
        union = inputs_flat.sum(1) + targets_flat.sum(1)
        
        dice_score = (2. * intersection + self.smooth) / (union + self.smooth)
        
        # 5. Return 1 - Dice (averaged over batch)
        return 1 - dice_score.mean()

class KeypointRegularizationLoss(nn.Module):
    def __init__(self, separation_threshold=0.3):
        super().__init__()
        self.sep_threshold = separation_threshold # Pixels

    def forward(self, keypoints, heatmaps, masks):
        """
        keypoints: (B, K, 2) - Coordinates [0..32]
        heatmaps: (B, K, H, W) - Spatial probs
        masks: (B, 1, H, W) - GT Masks
        """
        print(keypoints.shape, heatmaps.shape, masks.shape)
        # 1. Mask Loss (Force them onto the object)
        # (As defined in previous turn)
        background = 1.0 - masks
        loss_mask = (heatmaps * background).sum(dim=(2, 3)).mean()

        # 2. Separation Loss (Force them apart)
        # Calculate pairwise distances between all keypoints
        # keypoints: (B, K, 2)
        B, K, _ = keypoints.shape
        
        # Expand to (B, K, K, 2)
        k1 = keypoints.unsqueeze(2) 
        k2 = keypoints.unsqueeze(1)
        
        # Squared Euclidean distance
        diff = k1 - k2
        dist_sq = (diff ** 2).sum(dim=-1) + 1e-6 # (B, K, K)
        dist = torch.sqrt(dist_sq)
        
        # We only penalize if distance is BELOW threshold
        # We ignore diagonal (dist to self is 0)
        mask_diag = torch.eye(K, device=dist.device).unsqueeze(0)
        dist_off_diag = dist + mask_diag * 1000.0 # Push diagonal out of range
        
        # Hinge Loss: max(0, threshold - dist)
        loss_separation = F.relu(self.sep_threshold - dist_off_diag).mean()
        
        return loss_mask, loss_separation
class IterationBasedBatchSampler(Sampler):
    """Wraps a BatchSampler.
    Resampling from it until a specified number of iterations have been sampled
    References:
        https://github.com/facebookresearch/maskrcnn-benchmark/blob/master/maskrcnn_benchmark/data/samplers/iteration_based_batch_sampler.py
    """

    def __init__(self, batch_sampler, num_iterations, start_iter=0):
        self.batch_sampler = batch_sampler
        self.num_iterations = num_iterations
        self.start_iter = start_iter

    def __iter__(self):
        iteration = self.start_iter
        while iteration < self.num_iterations:
            # if the underlying sampler has a set_epoch method, like
            # DistributedSampler, used for making each process see
            # a different split of the dataset, then set it
            if hasattr(self.batch_sampler.sampler, "set_epoch"):
                self.batch_sampler.sampler.set_epoch(iteration)
            for batch in self.batch_sampler:
                yield batch
                iteration += 1
                if iteration >= self.num_iterations:
                    break

    def __len__(self):
        return self.num_iterations - self.start_iter


def worker_init_fn(worker_id, base_seed=None):
    """The function is designed for pytorch multi-process dataloader.
    Note that we use the pytorch random generator to generate a base_seed.
    Please try to be consistent.
    References:
        https://pytorch.org/docs/stable/notes/faq.html#dataloader-workers-random-seed
    """
    if base_seed is None:
        base_seed = torch.IntTensor(1).random_().item()
    # print(worker_id, base_seed)
    np.random.seed(base_seed + worker_id)


TARGET_KEY_TO_SOURCE_KEY = {
    "states": "env_states",
    "observations": "obs",
    "success": "success",
    "next_observations": "obs",
    # 'dones': 'dones',
    # 'rewards': 'rewards',
    "actions": "actions",
}


def load_content_from_h5_file(file):
    if isinstance(file, (File, Group)):
        return {key: load_content_from_h5_file(file[key]) for key in list(file.keys())}
    elif isinstance(file, Dataset):
        return file[()]
    else:
        raise NotImplementedError(f"Unspported h5 file type: {type(file)}")


def load_hdf5(
    path,
):
    print("Loading HDF5 file", path)
    file = File(path, "r")
    ret = load_content_from_h5_file(file)
    file.close()
    print("Loaded")
    return ret


def load_traj_hdf5(path, num_traj=None, start_idx=0, random_sample=False, seed=None):
    print("Loading HDF5 file", path)
    file = File(path, "r")
    keys = list(file.keys())
    keys = sorted(keys, key=lambda x: int(x.split("_")[-1]))
    if random_sample:
        if seed is not None:
            np.random.seed(seed)
        np.random.shuffle(keys)
    
    if num_traj is not None:
        assert start_idx + num_traj <= len(keys), f"start_idx: {start_idx}, num_traj: {num_traj} > len(keys): {len(keys)}"
        keys = keys[start_idx : start_idx + num_traj]
    else:
        keys = keys[start_idx:]
    ret = {key: load_content_from_h5_file(file[key]) for key in keys}
    file.close()
    print("Loaded")
    return ret


def load_demo_dataset(
    path, keys=["observations", "actions"], num_traj=None, start_idx=0, concat=True, random_sample=False, seed=None
):
    # assert num_traj is None
    raw_data = load_traj_hdf5(path, num_traj, start_idx, random_sample, seed)
    # raw_data has keys like: ['traj_0', 'traj_1', ...]
    # raw_data['traj_0'] has keys like: ['actions', 'dones', 'env_states', 'infos', ...]
    print(raw_data.keys())
    # Get the first available trajectory key
    first_traj_key = next(iter(raw_data.keys()))
    _traj = raw_data[first_traj_key]
    for key in keys:
        source_key = TARGET_KEY_TO_SOURCE_KEY[key]
        assert source_key in _traj, f"key: {source_key} not in {first_traj_key}: {_traj.keys()}"
    dataset = {}
    for target_key in keys:
        # if 'next' in target_key:
        #     raise NotImplementedError('Please carefully deal with the length of trajectory')
        source_key = TARGET_KEY_TO_SOURCE_KEY[target_key]
        dataset[target_key] = [raw_data[idx][source_key] for idx in raw_data]
        if isinstance(dataset[target_key][0], np.ndarray) and concat:
            if target_key in ["observations", "states"] and len(
                dataset[target_key][0]
            ) > len(raw_data[first_traj_key]["actions"]):
                dataset[target_key] = np.concatenate(
                    [t[:-1] for t in dataset[target_key]], axis=0
                )
            elif target_key in ["next_observations", "next_states"] and len(
                dataset[target_key][0]
            ) > len(raw_data[first_traj_key]["actions"]):
                dataset[target_key] = np.concatenate(
                    [t[1:] for t in dataset[target_key]], axis=0
                )
            else:
                dataset[target_key] = np.concatenate(dataset[target_key], axis=0)

            print("Load", target_key, dataset[target_key].shape)
        else:
            print(
                "Load",
                target_key,
                len(dataset[target_key]),
                type(dataset[target_key][0]),
            )
    return dataset


def convert_obs(obs, concat_fn, transpose_fn, state_obs_extractor, depth=False, include_segmentation = False, distillation_seg=False):
    img_dict = obs["sensor_data"]
    # Determine available modalities from the first camera entry
    first_cam = next(iter(img_dict.values())) if len(img_dict) > 0 else {}
    available_modalities = set(first_cam.keys()) if isinstance(first_cam, dict) else set()
    #print(f"Available modalities: {available_modalities}", include_segmentation, distillation_seg)
    ls = []
    if "rgb" in available_modalities:
        ls.append("rgb")
    if depth and "depth" in available_modalities:
        ls.append("depth")
    if (include_segmentation and "segmentation" in available_modalities) or (distillation_seg and "segmentation" in available_modalities):
        ls.append("segmentation")

    new_img_dict = {
        key: transpose_fn(
            concat_fn([v[key] for v in img_dict.values()])
        )  # (C, H, W) or (B, C, H, W)
        for key in ls
    }
    if "depth" in new_img_dict and isinstance(new_img_dict['depth'], torch.Tensor):
        new_img_dict['depth'] = new_img_dict['depth'].to(torch.float16)
    if "segmentation" in new_img_dict and isinstance(new_img_dict['segmentation'], torch.Tensor):
        # Keep segmentation as uint8 for memory efficiency
        new_img_dict['segmentation'] = new_img_dict['segmentation'].to(torch.uint8)

    # Unified version
    states_to_stack = state_obs_extractor(obs)
    for j in range(len(states_to_stack)):
        if states_to_stack[j].dtype == np.float64:
            states_to_stack[j] = states_to_stack[j].astype(np.float32)
    try:
        state = np.hstack(states_to_stack)
    except:  # dirty fix for concat trajectory of states
        state = np.column_stack(states_to_stack)
    if state.dtype == np.float64:
        for x in states_to_stack:
            print(x.shape, x.dtype)

    out_dict = {
        "state": state,
    }
    if "rgb" in new_img_dict:
        out_dict["rgb"] = new_img_dict["rgb"]
    if "segmentation" in new_img_dict:
        out_dict["segmentation"] = new_img_dict["segmentation"]
    if "depth" in new_img_dict:
        out_dict["depth"] = new_img_dict["depth"]

    return out_dict


def build_obs_space(env, segmentation_dtype, state_obs_extractor):
    # NOTE: We have to use float32 for gym AsyncVecEnv since it does not support float16, but we can use float16 for MS2 vec env
    obs_space = env.observation_space

    # Unified version
    state_dim = sum([v.shape[0] for v in state_obs_extractor(obs_space)])

    single_img_space = next(iter(env.observation_space["image"].values()))
    h, w, _ = single_img_space["rgb"].shape
    n_images = len(env.observation_space["image"])

    return spaces.Dict(
        {
            "state": spaces.Box(
                -float("inf"), float("inf"), shape=(state_dim,), dtype=np.float32
            ),
            "rgb": spaces.Box(0, 255, shape=(n_images * 3, h, w), dtype=np.uint8),
            "segmentation": spaces.Box(
                0, 100, shape=(n_images, h, w), dtype=segmentation_dtype
            ),
        }
    )

class MultiViewWrapper(nn.Module):
    def __init__(self, backbone, fusion_mode="early", num_cameras=1):
        super().__init__()
        self.backbone = backbone
        self.fusion_mode = fusion_mode
        self.num_cameras = num_cameras
        
        # Helper to expose feature channels for Mask Decoder
        if hasattr(backbone, "feature_map_channels"):
            if fusion_mode == "late":
                self.feature_map_channels = backbone.feature_map_channels * num_cameras
            else:
                self.feature_map_channels = backbone.feature_map_channels

    def forward(self, x, eval_mode=False, return_features=False, return_heatmaps=False):
        # x shape: (B, Total_Channels, H, W)
        # Total_Channels is e.g. 8 (4 per cam * 2 cams)
        
        if self.fusion_mode == "early":
            return self.backbone(x, eval_mode=eval_mode, return_features=return_features, return_heatmaps=return_heatmaps)

        elif self.fusion_mode == "late":
            B, C_total, H, W = x.shape
            C_cam = C_total // self.num_cameras
            
            # 1. Split into cameras
            # Because we interleaved correctly in encode_obs, we can just view()
            # Shape: (B, Num_Cams, C_cam, H, W)
            x_cameras = x.view(B, self.num_cameras, C_cam, H, W)
            
            # 2. Stack cameras into batch dimension (Shared Weights Pass)
            # Shape: (B * Num_Cams, C_cam, H, W)
            x_batch = x_cameras.flatten(0, 1)
            
            # 3. Run Backbone
            if return_features:
                emb, fmap = self.backbone(x_batch, eval_mode=eval_mode, return_features=True, return_heatmaps=return_heatmaps)
            elif return_heatmaps:
                emb, keypoints, heatmaps = self.backbone(x_batch, eval_mode=eval_mode, return_heatmaps=True)
            else:
                emb = self.backbone(x_batch, eval_mode=eval_mode)
                
            # 4. Restore Batch
            # emb: (B * Num_Cams, D) -> (B, Num_Cams, D)
            emb = emb.view(B, self.num_cameras, -1)
            
            # 5. Concatenate Features (Late Fusion)
            # Result: (B, Num_Cams * D)
            merged_emb = emb.flatten(1)
            
            if return_features:
                # Reconstruct feature map for mask loss
                # fmap: (B*N, C, H', W') -> (B, N*C, H', W')
                _, C_f, H_f, W_f = fmap.shape
                merged_fmap = fmap.view(B, self.num_cameras, C_f, H_f, W_f).flatten(1, 2)
                return merged_emb, merged_fmap
            if return_heatmaps:
                # keypoints: (B*N, K, 2) -> (B, N*K, 2)
                _, K, _ = keypoints.shape
                merged_keypoints = keypoints.view(B, self.num_cameras, K, 2).flatten(1, 2)
                # heatmaps: (B*N, K, H, W) -> (B, N*K, H, W)
                _, _, H_hm, W_hm = heatmaps.shape
                merged_heatmaps = heatmaps.view(B, self.num_cameras, K, H_hm, W_hm).flatten(1, 2)
                return merged_emb, merged_keypoints, merged_heatmaps
            return merged_emb
        
class MultiViewWrapperAdv(nn.Module):
    def __init__(self, backbone, fusion_mode="early", num_cameras=1, separate_weights=False):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.num_cameras = num_cameras
        
        # --- 1. Unify Storage (Always use ModuleList) ---
        if fusion_mode == "late" and separate_weights:
            # Independent: N separate networks
            # Useful for Static + Wrist setups
            print(f"[MultiViewWrapper] Mode: Independent Weights ({num_cameras} nets)")
            self.backbones = nn.ModuleList([
                copy.deepcopy(backbone) for _ in range(num_cameras)
            ])
        else:
            # Shared: List with 1 network (used for all views)
            # Useful for Homogenous cameras or Early Fusion
            mode_label = "Shared Weights" if fusion_mode == "late" else "Early Fusion"
            print(f"[MultiViewWrapper] Mode: {mode_label} (1 net)")
            self.backbones = nn.ModuleList([backbone])

        # --- 2. Expose Feature Channels ---
        # We always check the first backbone in the list
        ref_backbone = self.backbones[0]
        if hasattr(ref_backbone, "feature_map_channels"):
            c = ref_backbone.feature_map_channels
            self.feature_map_channels = c * num_cameras if fusion_mode == "late" else c
        else:
            self.feature_map_channels = 512 * num_cameras if fusion_mode == "late" else 512

    def forward(self, x, eval_mode=False, return_features=False, return_heatmaps=False):
        # x: (B, Total_Channels, H, W)

        # --- EARLY FUSION ---
        if self.fusion_mode == "early":
            # Just use the single backbone at index 0
            return self.backbones[0](x, eval_mode=eval_mode, return_features=return_features, return_heatmaps=return_heatmaps)

        # --- LATE FUSION ---
        B, _, H, W = x.shape
        # Split into cameras (B, N, C_cam, H, W)
        x_cameras = x.view(B, self.num_cameras, -1, H, W)
        
        # Detect strategy by checking list length
        is_shared_weights = (len(self.backbones) == 1)

        if is_shared_weights:
            # === OPTIMIZATION: BATCH STACKING ===
            # Since weights are shared, we can stack all camera images 
            # into the batch dimension and run one forward pass.
            # (B, N, C, H, W) -> (B*N, C, H, W)
            x_batch = x_cameras.flatten(0, 1)
            
            if return_features:
                emb, fmap = self.backbones[0](x_batch, eval_mode=eval_mode, return_features=True, return_heatmaps=return_heatmaps)
                # Unstack feature maps: (B*N, ...) -> (B, N, ...)
                fmaps = fmap.view(B, self.num_cameras, *fmap.shape[1:])
            elif return_heatmaps:
                emb, keypoints, heatmaps = self.backbones[0](x_batch, eval_mode=eval_mode, return_heatmaps=True)
                # Unstack keypoints and heatmaps: (B*N, ...) -> (B, N, ...)
                keypoints = keypoints.view(B, self.num_cameras, *keypoints.shape[1:])
                heatmaps = heatmaps.view(B, self.num_cameras, *heatmaps.shape[1:])
            else:
                emb = self.backbones[0](x_batch, eval_mode=eval_mode)
            
            # Unstack embeddings: (B*N, D) -> (B, N*D)
            merged_emb = emb.view(B, self.num_cameras, -1).flatten(1)
            
            # Prepare fmaps for consistent return (B, N*C, ...)
            if return_features:
                merged_fmap = fmaps.flatten(1, 2)
            if return_heatmaps:
                merged_keypoints = keypoints.flatten(1, 2)
                merged_heatmaps = heatmaps.flatten(1, 2)

        else:
            # === INDEPENDENT PROCESSING (Loop) ===
            # Weights are different, so we must loop.
            embs = []
            fmaps_list = []
            all_keypoints = []
            all_heatmaps = []
            for i, backbone in enumerate(self.backbones):
                cam_input = x_cameras[:, i]
                if return_features:
                    e, f = backbone(cam_input, eval_mode=eval_mode, return_features=True)
                    fmaps_list.append(f)
                elif return_heatmaps:
                    e, keypoints, heatmaps = backbone(cam_input, eval_mode=eval_mode, return_heatmaps=True)
                    
                    all_keypoints.append(keypoints)
                    all_heatmaps.append(heatmaps)
                else:
                    e = backbone(cam_input, eval_mode=eval_mode)
                embs.append(e)

            # Concatenate results
            merged_emb = torch.cat(embs, dim=1)
            if return_features:
                merged_fmap = torch.cat(fmaps_list, dim=1)
            if return_heatmaps:
                merged_keypoints = torch.cat(all_keypoints, dim=1)
                merged_heatmaps = torch.cat(all_heatmaps, dim=1)
        if return_features:
            return merged_emb, merged_fmap
        if return_heatmaps:
            return merged_emb, merged_keypoints, merged_heatmaps
        return merged_emb
def build_state_obs_extractor(env_id, include_velocities=True):
    # NOTE: You can tune/modify state observations specific to each environment here as you wish. By default we include all data
    # but in some use cases you might want to exclude e.g. obs["agent"]["qvel"] as qvel is not always something you query in the real world.
    if include_velocities:
        return lambda obs: list(obs["agent"].values()) + list(obs["extra"].values())
    else:
        return lambda obs: [v for k, v in obs["agent"].items() if k != "qvel"] + list(obs["extra"].values())

def active_seg_object_ids(env_id):
    if env_id == "PickCube-v1":
        return {10, 11, 12, 13, 14, 15, 18, 19}
    elif env_id == "LiftPegUpright-v1":
        return {10, 11, 12, 13, 14, 15, 18}
    else:
        raise NotImplementedError(f"Active segmentation object IDs not implemented for environment: {env_id}")

def _get_trajectory_indices(num_traj, start_idx=None, end_idx=None, last_n=None):
    """
    Helper function to determine which trajectory indices to load based on parameters.
    
    Args:
        num_traj: Total number of trajectories available
        start_idx: Starting index (inclusive). If None, starts from 0
        end_idx: Ending index (exclusive). If None, goes to the end
        last_n: Number of trajectories to load from the end. If specified, 
                overrides start_idx and end_idx
    
    Returns:
        tuple: (start_idx, end_idx) to use for loading
    """
    if last_n is not None:
        # Load last N trajectories
        start_idx = max(0, num_traj - last_n)
        end_idx = num_traj
    else:
        # Use start_idx and end_idx
        if start_idx is None:
            start_idx = 0
        if end_idx is None:
            end_idx = num_traj
    
    # Validate indices
    start_idx = max(0, start_idx)
    end_idx = min(num_traj, end_idx)
    
    if start_idx >= end_idx:
        raise ValueError(f"Invalid indices: start_idx={start_idx} >= end_idx={end_idx}")
    
    return start_idx, end_idx


def load_demo_dataset_modified(
    path, 
    keys=["observations", "actions"], 
    num_traj=None, 
    start_idx=None, 
    end_idx=None, 
    last_n=None,
    concat=True
):
    """
    Modified version of load_demo_dataset with support for:
    - start_idx/end_idx: Load trajectories from start_idx to end_idx (exclusive)
    - last_n: Load the last N trajectories
    
    Args:
        path: Path to the HDF5 file
        keys: List of keys to load from each trajectory
        num_traj: Total number of trajectories to consider (for validation)
        start_idx: Starting trajectory index (inclusive)
        end_idx: Ending trajectory index (exclusive)
        last_n: Number of trajectories to load from the end
        concat: Whether to concatenate trajectories
    
    Returns:
        dict: Dataset with the specified keys
    """
    # First, load the file to get total number of trajectories
    print("Loading HDF5 file", path)
    file = File(path, "r")
    all_keys = list(file.keys())
    file.close()
    
    # Determine which trajectories to load
    total_traj = len(all_keys)
    if num_traj is not None:
        total_traj = min(total_traj, num_traj)
    
    start_idx, end_idx = _get_trajectory_indices(
        total_traj, start_idx, end_idx, last_n
    )
    
    print(f"Loading trajectories {start_idx} to {end_idx-1} (total: {end_idx - start_idx})")
    
    # Load the specified trajectories
    file = File(path, "r")
    sorted_keys = sorted(all_keys, key=lambda x: int(x.split("_")[-1]))
    selected_keys = sorted_keys[start_idx:end_idx]
    
    raw_data = {key: load_content_from_h5_file(file[key]) for key in selected_keys}
    file.close()
    
    # Validate that required keys exist
    if len(raw_data) == 0:
        raise ValueError("No trajectories found with the specified indices")
    
    _traj = next(iter(raw_data.values()))
    for key in keys:
        source_key = TARGET_KEY_TO_SOURCE_KEY[key]
        assert source_key in _traj, f"key: {source_key} not in trajectory: {_traj.keys()}"
    
    # Process the data same as original function
    dataset = {}
    for target_key in keys:
        source_key = TARGET_KEY_TO_SOURCE_KEY[target_key]
        dataset[target_key] = [raw_data[idx][source_key] for idx in raw_data]
        
        if isinstance(dataset[target_key][0], np.ndarray) and concat:
            if target_key in ["observations", "states"] and len(
                dataset[target_key][0]
            ) > len(next(iter(raw_data.values()))["actions"]):
                dataset[target_key] = np.concatenate(
                    [t[:-1] for t in dataset[target_key]], axis=0
                )
            elif target_key in ["next_observations", "next_states"] and len(
                dataset[target_key][0]
            ) > len(next(iter(raw_data.values()))["actions"]):
                dataset[target_key] = np.concatenate(
                    [t[1:] for t in dataset[target_key]], axis=0
                )
            else:
                dataset[target_key] = np.concatenate(dataset[target_key], axis=0)

            print("Load", target_key, dataset[target_key].shape)
        else:
            print(
                "Load",
                target_key,
                len(dataset[target_key]),
                type(dataset[target_key][0]),
            )
    
    print("Loaded")
    return dataset


def load_evaluation_data(demo_path, start_idx, end_idx):
    """Load evaluation episodes and goal images from dataset"""
    import json
    
    # Load episode metadata
    json_path = demo_path.replace(".h5", ".json")
    with open(json_path, "r") as f:
        json_data = json.load(f)
    
    eval_episodes = json_data["episodes"][start_idx:end_idx]
    
    return eval_episodes

def dict_to_device(data, device):
    """
    Recursively move a dictionary of tensors to the specified device.
    Handles nested dictionaries and other non-tensor types gracefully.
    """
    if isinstance(data, dict):
        return {k: dict_to_device(v, device) for k, v in data.items()}
    elif isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=True)
    elif isinstance(data, list):
        return [dict_to_device(i, device) for i in data]
    else:
        # Return other types (strings, ints) as is
        return data

class GroupedKeypointRegularizationLoss(nn.Module):
    def __init__(self, separation_threshold=0.1):
        super().__init__()
        self.sep_threshold = separation_threshold

    def forward(self, keypoints, heatmaps, segmentation_map, id_to_kp_group):
        """
        keypoints: (B, Total_K, 2)
        heatmaps: (B, Total_K, H, W)
        segmentation_map: (B, Num_Cams, H, W)
        """
        # 0. Resize Segmentation if needed
        if segmentation_map.shape[-1] != heatmaps.shape[-1]:
            segmentation_map = F.interpolate(
                segmentation_map.float(), 
                size=heatmaps.shape[-2:], 
                mode='nearest'
            ).long()
        # 1. Standardize Keypoint Shape
        if keypoints.dim() == 2:
            B, K_total = heatmaps.shape[0], heatmaps.shape[1]
            if keypoints.shape[1] == K_total * 2:
                keypoints = keypoints.view(B, K_total, 2)
            elif keypoints.shape[1] == K_total * 5:
                keypoints = keypoints.view(B, K_total, 5)

        # 2. Automatic Multi-View Handling (Flatten Strategy)
        # ---------------------------------------------------
        # Instead of repeating channels, we stack cameras into the batch dimension.
        # This allows indices [0-3] to apply to "Gripper" in ANY camera view.
        
        B, C_mask, H, W = segmentation_map.shape
        B, C_heat, H, W = heatmaps.shape

        if C_heat > C_mask:
            if C_heat % C_mask != 0:
                raise ValueError(f"Heatmap channels {C_heat} not divisible by Mask channels {C_mask}")
            
            K_per_cam = C_heat // C_mask
            
            # Reshape: (B, NumCam, K_sub, H, W) -> (B*NumCam, K_sub, H, W)
            heatmaps = heatmaps.view(B, C_mask, K_per_cam, H, W).flatten(0, 1)
            
            # Reshape: (B, NumCam, 2) -> (B*NumCam, K_sub, 2)
            # We assume keypoints are ordered [Cam0_Kps, Cam1_Kps]
            if keypoints.dim() == 3:
                keypoints = keypoints.view(B, C_mask, K_per_cam, -1).flatten(0, 1)
            
            # Reshape: (B, NumCam, H, W) -> (B*NumCam, 1, H, W)
            # We keep 1 channel for the mask so it broadcasts against the K heatmaps
            segmentation_map = segmentation_map.view(B * C_mask, 1, H, W)

        #

        total_mask_loss = torch.tensor(0.0, device=keypoints.device)
        total_sep_loss = torch.tensor(0.0, device=keypoints.device)

        # 4. Iterate Groups
        # -----------------
        for obj_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)
            
            # Select features (e.g., 4 keypoints for "Gripper")
            # heatmaps is now (B*N, 16, H, W), so indices 0-3 select Gripper in ALL cams
            group_heatmaps = heatmaps.index_select(1, kp_idx_tensor) # (B*N, 4, H, W)
            group_keypoints = keypoints.index_select(1, kp_idx_tensor)
            
            # Create Binary Mask for this Object ID
            # segmentation_map is (B*N, 1, H, W)
            target_mask = (segmentation_map == obj_id).float() # (B*N, 1, H, W)
            if target_mask.sum() < 1e-6:
                # No pixels for this object in ANY view, skip
                continue
            # --- MASK LOSS ---
            background = 1.0 - target_mask
            # Broadcasting works: (B*N, 4) * (B*N, 1)
            group_mask_loss = (group_heatmaps * background).sum(dim=(2, 3)).mean()
            total_mask_loss += group_mask_loss
    
            # --- SEPARATION LOSS ---
            coords = group_keypoints[..., :2]
            
            diff = coords.unsqueeze(2) - coords.unsqueeze(1)
            dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
            
            K_sub = len(kp_indices)
            eye = torch.eye(K_sub, device=dist.device).unsqueeze(0)
            dist_off_diag = dist + (eye * 1000.0)
            
            group_sep_loss = F.relu(self.sep_threshold - dist_off_diag).mean()
            total_sep_loss += group_sep_loss

        return total_mask_loss, total_sep_loss

class KeypointRegularizationLoss2(nn.Module):
    def __init__(self, separation_threshold=0.1): # Note: Adjust threshold if inputs are normalized
        super().__init__()
        self.sep_threshold = separation_threshold

    def forward(self, keypoints, heatmaps, masks):
        """
        keypoints: (B, K*2) or (B, K, 2) 
        heatmaps: (B, K, H, W)
        masks: (B, Num_Cams, H_orig, W_orig)
        """
        # 1. FIX KEYPOINT SHAPE
        # ---------------------
        # If flattened (B, 64), reshape to (B, 32, 2)
        if keypoints.dim() == 2:
            B, K_total = heatmaps.shape[0], heatmaps.shape[1]
            # Assuming 2 coords (x,y) per keypoint if shape matches
            if keypoints.shape[1] == K_total * 2:
                keypoints = keypoints.view(B, K_total, 2)
            elif keypoints.shape[1] == K_total * 5: # If using Gaussian (x,y,sx,sy,p)
                keypoints = keypoints.view(B, K_total, 5)
                
        # 2. FIX MASK RESOLUTION & CHANNELS
        # ---------------------------------
        # Interpolate masks to match heatmap resolution (128 -> 32)
        if masks.shape[-1] != heatmaps.shape[-1]:
            masks = F.interpolate(masks.float(), size=heatmaps.shape[-2:], mode='nearest')

        # Handle Broadcasting: (B, 2, H, W) -> (B, 32, H, W)
        # We assume keypoints are evenly distributed across cameras/masks
        B, C_mask, H, W = masks.shape
        B, C_heat, H, W = heatmaps.shape
        
        if C_mask != C_heat:
            if C_heat % C_mask == 0:
                k_per_cam = C_heat // C_mask
                # Expand: (B, 2, H, W) -> (B, 2, 1, H, W)
                masks = masks.unsqueeze(2)
                # Repeat: (B, 2, 16, H, W)
                masks = masks.repeat(1, 1, k_per_cam, 1, 1)
                # Flatten: (B, 32, H, W)
                masks = masks.flatten(1, 2)
            else:
                raise ValueError(f"Heatmap channels ({C_heat}) not divisible by Mask channels ({C_mask})")

        # 3. MASK LOSS
        # ------------
        background = 1.0 - masks
        loss_mask = (heatmaps * background).sum(dim=(2, 3)).mean()

        # 4. SEPARATION LOSS
        # ------------------
        # Ensure we only use (x,y) coordinates
        coords = keypoints[..., :2] 
        
        # Denormalize if necessary (Optional, depending on threshold)
        # If threshold is 10px but coords are [-1,1], we must scale coords up
        # coords_px = (coords + 1) / 2 * H 
        
        # Pairwise distance
        # (B, K, 1, 2) - (B, 1, K, 2)
        diff = coords.unsqueeze(2) - coords.unsqueeze(1)
        dist_sq = (diff ** 2).sum(dim=-1) + 1e-6
        dist = torch.sqrt(dist_sq)
        
        # Mask diagonal
        K = coords.shape[1]
        eye = torch.eye(K, device=dist.device).unsqueeze(0)
        dist_off_diag = dist + (eye * 1000.0)
        
        # Hinge Loss
        loss_separation = F.relu(self.sep_threshold - dist_off_diag).mean()
        
        return loss_mask, loss_separation
class SemanticRigidityLoss(nn.Module):
    def __init__(self, separation_threshold=0.1, rigidity_weight=1.0):
        super().__init__()
        self.sep_threshold = separation_threshold
        self.rigidity_weight = rigidity_weight

    def forward(self, keypoints, segmentation_map, id_to_kp_group):
        """
        keypoints: (B, Total_K, 5)  <- Assumes [x, y, sx, sy, p] format
        segmentation_map: (B, H, W) <- Integer class IDs
        id_to_kp_group: Dict {obj_id: [idx1, idx2...]}
        """
        if keypoints.dim() == 2:
            B, K_total = heatmaps.shape[0], heatmaps.shape[1]
            # Assuming 2 coords (x,y) per keypoint if shape matches
            if keypoints.shape[1] == K_total * 2:
                keypoints = keypoints.view(B, K_total, 2)
            elif keypoints.shape[1] == K_total * 5: # If using Gaussian (x,y,sx,sy,p)
                keypoints = keypoints.view(B, K_total, 5)
        # Unpack [x, y] coordinates (normalized -1 to 1)
        # We ignore sigma/presence for the geometry loss, but you could use 'p' to weight it.
        coords_norm = keypoints[..., :2] 
        
        B, K, _ = coords_norm.shape
        H, W = segmentation_map.shape[-2:]
        
        loss_mask = 0.0
        loss_sep = 0.0
        loss_rigid = 0.0
        
        # We need pixel coordinates to check the mask
        # map [-1, 1] to [0, W-1]
        coords_px_x = ((coords_norm[..., 0] + 1) / 2 * (W - 1)).long()
        coords_px_y = ((coords_norm[..., 1] + 1) / 2 * (H - 1)).long()
        
        # Clamp to avoid out-of-bounds crashing
        coords_px_x = coords_px_x.clamp(0, W - 1)
        coords_px_y = coords_px_y.clamp(0, H - 1)

        for obj_id, kp_indices in id_to_kp_group.items():
            kp_idx = torch.tensor(kp_indices, device=keypoints.device)
            
            # Select group
            group_coords = coords_norm.index_select(1, kp_idx)     # (B, N_sub, 2)
            group_px_x = coords_px_x.index_select(1, kp_idx)       # (B, N_sub)
            group_px_y = coords_px_y.index_select(1, kp_idx)       # (B, N_sub)
            
            # 1. Coordinate-Based Mask Loss (The "Hard" Constraint)
            # Sample the segmentation map at the predicted coordinates
            # We use 'gather' or basic indexing. 
            # Note: PyTorch indexing with tensors is tricky.
            # We want seg_map[b, y[b,k], x[b,k]]
            
            # Efficient sampling:
            sampled_ids = segmentation_map[
                torch.arange(B, device=keypoints.device).unsqueeze(1), 
                group_px_y, 
                group_px_x
            ] # (B, N_sub)
            
            # Penalty: 1.0 if sampled_id != obj_id, else 0.0
            # We treat this as a hinge loss or soft penalty
            # Since argmax is non-differentiable, this part is just a metric or 
            # we need Differentiable Sampling (Grid Sample).
            
            # --- THE FIX: Differentiable Mask Loss ---
            # Instead of looking up the integer ID, we assume segmentation_map is One-Hot 
            # OR we use grid_sample on the binary mask of this object.
            
            target_mask = (segmentation_map == obj_id).float().unsqueeze(1) # (B, 1, H, W)
            
            # Sample the mask value at the predicted (x,y)
            # Grid sample expects (B, H, W, 2) in [-1, 1]
            # grid input: (B, 1, 1, 2) -> we view group_coords as (B, N_sub, 1, 2)
            sample_grid = group_coords.unsqueeze(2) # (B, N, 1, 2)
            
            mask_value = F.grid_sample(target_mask, sample_grid, align_corners=True) # (B, 1, N, 1)
            mask_value = mask_value.squeeze() # (B, N)
            
            # We want mask_value to be 1.0. Minimize (1 - value).
            # This pushes the coordinate towards white pixels.
            loss_mask += (1.0 - mask_value).mean()

            # 2. Separation Loss (prevent collapse)
            diff = group_coords.unsqueeze(2) - group_coords.unsqueeze(1)
            dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
            mask_diag = torch.eye(len(kp_indices), device=keypoints.device).unsqueeze(0)
            dist = dist + mask_diag * 10.0 # Push diagonal away
            loss_sep += F.relu(self.sep_threshold - dist).mean()
            
            # 3. Rigidity Prior (The "Professor's Special")
            # The pairwise distance between keypoints of the SAME rigid object 
            # should have ZERO variance across the batch (assuming object doesn't deform).
            # dist shape: (B, N, N)
            # We calculate variance of dist across Batch dim
            
            dist_variance = torch.var(dist, dim=0) # (N, N)
            loss_rigid += dist_variance.mean()

        return loss_mask, loss_sep, loss_rigid, 0.0
class SpatioTemporalRigidityLoss(nn.Module):
    def __init__(self, num_cameras=2, horizon=2, sep_threshold=0.1):
        super().__init__()
        self.num_cams = num_cameras
        self.horizon = horizon
        self.sep_threshold = sep_threshold

    def forward(self, keypoints, masks, id_to_kp_group):
        """
        keypoints: (512, 64) -> Flattened (B*T, Flat_Kps)
        masks:     (512, 2, 128, 128) -> Flattened (B*T, Cams, H, W)
        """
        # 1. Recover the Dimensions
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon 
        num_kps_per_cam = keypoints.shape[1] // (self.num_cams * 2)

        # (B, Time, Cam, Kps, XY)
        kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        
        # (B, Time, Cam, H, W)
        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)

        total_mask_loss = torch.tensor(0.0, device=keypoints.device)
        total_sep_loss = torch.tensor(0.0, device=keypoints.device)
        total_dynamic_rigid_loss = torch.tensor(0.0, device=keypoints.device)

        # Keep track of valid counts for normalization
        # We accumulate the sum of losses, then divide by valid checks
        valid_items_rigidity = 0
        valid_items_mask = 0

        # 2. Iterate Semantic Groups
        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)
            # 3. Iterate Cameras
            for c in range(self.num_cams):
                cam_kps_5d = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor) # (B, T, N_sub, 2)
                cam_mask_5d = masks_5d[:, :, c, :, :] # (B, T, H, W)

                # --- VISIBILITY CHECK ---
                # Check for pixel count in each (Batch, Time)
                # (B, T) boolean
                binary_mask_5d = (torch.abs(cam_mask_5d - class_id) < 0.1).float()
                pixel_count = binary_mask_5d.sum(dim=(2, 3)) # (B, T)
                is_visible = pixel_count > 10 # (B, T)

                # --- A. Mask Constraint ---
                flat_kps = cam_kps_5d.view(-1, 1, len(kp_indices), 2) # (B*T, 1, N, 2)
                flat_mask_binary = binary_mask_5d.reshape(-1, H, W).unsqueeze(1) # (B*T, 1, H, W)
                
                # Sample
                sampled_val = F.grid_sample(flat_mask_binary, flat_kps, align_corners=False) # (B*T, 1, 1, N)
                
                # Mask Loss per item
                # sampled_val: [0, 1]. We want 1 (inside). loss = 1 - val.
                loss_per_item = (1.0 - sampled_val).squeeze() # (B*T, N)
                loss_per_item = loss_per_item.mean(dim=-1) # (B*T,) avg over N points
                
                # Apply Visibility
                visible_flat = is_visible.view(-1).float() # (B*T,)
                masked_loss = loss_per_item * visible_flat
                
                total_mask_loss += masked_loss.sum()
                valid_items_mask += visible_flat.sum()

                # --- B. Separation ---
                diff = cam_kps_5d.unsqueeze(3) - cam_kps_5d.unsqueeze(2) 
                dist_matrix = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6) # (B, T, N, N)
                
                eye = torch.eye(len(kp_indices), device=keypoints.device).view(1, 1, len(kp_indices), len(kp_indices))
                dist_masked = dist_matrix + (eye * 10.0)
                
                sep_loss_raw = F.relu(self.sep_threshold - dist_masked).mean(dim=(2,3)) # (B, T)
                
                # Apply Visibility
                sep_loss_masked = sep_loss_raw * is_visible.float()
                total_sep_loss += sep_loss_masked.sum()
                # valid_items_mask tracks valid (B,T) frames

                # --- C. DYNAMIC RIGIDITY ---
                # Compare T0 vs T1. Both must be visible.
                
                dist_t0 = dist_matrix[:, 0, :, :]
                dist_t1 = dist_matrix[:, 1, :, :]
                
                vis_t0 = is_visible[:, 0] # (B,)
                vis_t1 = is_visible[:, 1] # (B,)
                both_visible = (vis_t0 & vis_t1).float() # (B,)
                
                structural_delta = torch.abs(dist_t0 - dist_t1).mean(dim=(1,2)) # (B,)
                
                rigid_loss_masked = structural_delta * both_visible
                total_dynamic_rigid_loss += rigid_loss_masked.sum()
                valid_items_rigidity += both_visible.sum()

        # Normalize
        if valid_items_mask > 0:
            total_mask_loss /= valid_items_mask
            total_sep_loss /= valid_items_mask
        
        if valid_items_rigidity > 0:
            total_dynamic_rigid_loss /= valid_items_rigidity

        # Returns: mask_loss, sep_loss, unused, rigidity_loss
        return total_mask_loss, total_sep_loss, 0.0, (2.0*total_dynamic_rigid_loss)
class ActionAwareGhostLoss(nn.Module):
    def __init__(self, action_dim, ghost_kps_count=8, horizon=2):
        super().__init__()
        self.horizon = horizon
        
        # This small MLP tries to explain the visual change using the action
        # Input: (Ghost_Kps_t + Ghost_Kps_t1) -> 2 * K * 2(xy)
        input_dim = ghost_kps_count * 2 * 2 
        
        self.action_decoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim) 
        )
        
    def forward(self, all_keypoints, real_actions):
        """
        all_keypoints: (B, T, N_total, 2) 
                       ASSUMPTION: The LAST 8 keypoints are the ghosts!
        real_actions:  (B, Action_Dim) - Action taken between T0 and T1
        """
        # 1. Slice out the Ghosts (last 8 indices)
        # We assume independent encoding per camera, so we might concatenate 
        # ghosts from both cams or just use one. Let's assume aggregated ghosts.
        ghosts = all_keypoints[:, :, -8:, :] # (B, T, 8, 2)
        
        # 2. Get T0 and T1
        g_t0 = ghosts[:, 0, :, :] # (B, 8, 2)
        g_t1 = ghosts[:, 1, :, :] # (B, 8, 2)
        
        # 3. Flatten and Concat
        # We want the network to see the "Delta" implicitly
        features = torch.cat([
            g_t0.flatten(start_dim=1), 
            g_t1.flatten(start_dim=1)
        ], dim=1) # (B, 32)
        
        # 4. Predict Action
        pred_action = self.action_decoder(features)
        
        # 5. Inverse Dynamics Loss
        # "Can I guess the robot's move just by looking at how these points moved?"
        loss = F.mse_loss(pred_action, real_actions)
        
        return loss

class ActionAwareGhostLossv2(nn.Module):
    def __init__(self, action_dim=4, num_cameras=2, ghost_kps_count=8, horizon=2):
        super().__init__()
        self.horizon = horizon
        self.num_cams = num_cameras
        self.ghost_count = ghost_kps_count
        
        # Input Dimension Calculation:
        # We take Ghosts from ALL cameras at T and T+1
        # Dim = (Num_Cams * Ghost_Count * 2_xy) * 2_timesteps
        # For you: (2 * 8 * 2) * 2 = 64 inputs to the MLP
        input_dim = (self.num_cams * self.ghost_count * 2) * 2
        
        self.action_decoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim) 
        )
        
    def forward(self, keypoints, actions):
        """
        keypoints: (B*T, 64) -> Your flattened output
        actions:   (B*T, 4)  -> Your flattened actions
        """
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon
        
        # 1. Reshape to Standard 5D: (B, Time, Cam, Kps, XY)
        # 64 dims / (2 cams * 2 xy) = 16 keypoints total
        total_kps = keypoints.shape[1] // (self.num_cams * 2)
        
        kps_5d = keypoints.view(B, self.horizon, self.num_cams, total_kps, 2)
        
        # 2. Extract ONLY the Ghosts (Indices 8 to 15)
        # We assume the last 'ghost_count' keypoints are the free ones
        ghosts_5d = kps_5d[:, :, :, -self.ghost_count:, :] 
        # Shape: (B, 2, 2, 8, 2)
        
        # 3. Prepare Inputs for Inverse Dynamics
        # We need to pair S_t with S_{t+1} to predict a_t
        
        # Flatten cams, kps, xy into a single vector per timestep
        # Shape becomes: (B, T, 32) where 32 = 2_cams * 8_kps * 2_xy
        ghosts_flat_spatial = ghosts_5d.flatten(2, 4) 
        
        # Get t=0 and t=1
        ghosts_t0 = ghosts_flat_spatial[:, 0, :] # (B, 32)
        ghosts_t1 = ghosts_flat_spatial[:, 1, :] # (B, 32)
        
        # Concat to make the MLP input (state_t, state_t+1)
        mlp_input = torch.cat([ghosts_t0, ghosts_t1], dim=1) # (B, 64)
        
        # 4. Prepare Targets (Real Actions)
        # actions are (B*T, 4). Reshape to (B, T, 4).
        #actions_reshaped = actions.view(B, self.horizon, -1)
        
        # We strictly want action_t0 (the move that happened between t0 and t1)
        #real_action_t0 = actions_reshaped[:, 0, :] # (B, 4)
        
        # 5. Predict and Loss
        pred_action = self.action_decoder(mlp_input)
        
        loss = F.mse_loss(pred_action, actions)
        
        return loss

class ForwardGhostLoss(nn.Module):
    def __init__(self, action_dim=4, num_cameras=2, ghost_kps_count=8):
        super().__init__()
        self.num_cams = num_cameras
        self.ghost_count = ghost_kps_count

        # Input: 1 Keypoint (2 coords) + Action (4 coords) = 6 dims
        # We process each ghost INDEPENDENTLY (shared weights).
        # This prevents the "edge collapse" because each point must learn its own physics.
        self.dynamics_model = nn.Sequential(
            #nn.Linear(2 + action_dim, 32),
            nn.Linear(2 + action_dim, 16),
            nn.ReLU(),
            #nn.Linear(32, 16),
            #nn.ReLU(),
            nn.Linear(16, 2) # Outputs delta (dx, dy)
        )

        #self.dynamics_model = nn.Sequential(
        #    nn.Linear(2 + action_dim, 32),
    def forward(self, keypoints, actions):
        """
        keypoints: (B*T, 64) -> Flattened
        actions:   (B, 4)    -> Action taken between t=0 and t=1
        """
        B_flat = keypoints.shape[0]
        B = B_flat // 2 # Horizon is 2

        # 1. Reshape and Extract Ghosts
        total_kps = keypoints.shape[1] // (self.num_cams * 2)
        kps_5d = keypoints.view(B, 2, self.num_cams, total_kps, 2)

        # Extract Ghosts: (B, T, Cams, Ghosts, 2)
        ghosts = kps_5d[:, :, :, -self.ghost_count:, :]

        # 2. Prepare Data
        # k_t0: State at T=0
        # k_t1: State at T=1 (The Target)
        k_t0 = ghosts[:, 0] # (B, Cams, Ghosts, 2)
        k_t1 = ghosts[:, 1] # (B, Cams, Ghosts, 2)

        # 3. Expand Actions to match Ghosts
        # Action (B, 4) -> (B, Cams, Ghosts, 4)
        action_expanded = actions.view(B, 1, 1, -1).expand(-1, self.num_cams, self.ghost_count, -1)

        # 4. Predict Motion (Delta)
        # Input to MLP: (B, Cams, Ghosts, 6)
        mlp_input = torch.cat([k_t0, action_expanded], dim=-1)

        # Predict Delta: (B, Cams, Ghosts, 2)
        pred_delta = self.dynamics_model(mlp_input)

        # 5. Calculate Predicted Next State
        k_t1_pred = k_t0 + pred_delta

        # 6. Loss: "Did we land in the right spot?"
        # MSE between Predicted K_t1 and Actual K_t1
        loss = F.mse_loss(k_t1_pred, k_t1.detach())

        return loss

class SpatioTemporalRigidityLossPretrain(nn.Module):
    def __init__(self, num_cameras=2, horizon=2, sep_threshold=0.1):
        super().__init__()
        self.num_cams = num_cameras
        self.horizon = horizon
        self.sep_threshold = sep_threshold

    def forward(self, keypoints, masks, id_to_kp_group):
        # 1. Recover Dimensions
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon 
        num_kps_per_cam = keypoints.shape[1] // (self.num_cams * 2)
        kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        
        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)

        total_mask_loss = torch.tensor(0.0, device=keypoints.device)
        total_sep_loss = torch.tensor(0.0, device=keypoints.device)
        total_dynamic_rigid_loss = torch.tensor(0.0, device=keypoints.device)
        total_magnet_loss = torch.tensor(0.0, device=keypoints.device) # <--- NEW

        # Pre-compute Meshgrid for Centroids (do once)
        y_grid, x_grid = torch.meshgrid(torch.arange(H, device=keypoints.device), 
                                        torch.arange(W, device=keypoints.device), indexing='ij')

        valid_items_rigidity = 0
        valid_items_mask = 0
        
        # 2. Iterate Semantic Groups
        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)
            
            for c in range(self.num_cams):
                cam_kps_5d = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor)
                cam_mask_5d = masks_5d[:, :, c, :, :] 

                # --- VISIBILITY CHECK ---
                # Check for pixel count in each (Batch, Time)
                # (B, T) boolean
                binary_mask_5d = (torch.abs(cam_mask_5d - class_id) < 0.1).float()
                pixel_count = binary_mask_5d.sum(dim=(2, 3)) # (B, T)
                is_visible = (pixel_count > 10).float() # (B, T)

                # --- A. Magnet Loss (The Fix) ---
                # We calculate the Center of Mass for the mask
                
                # Sum of pixels (Mass)
                mass = pixel_count + 1e-6 # (B, T)
                
                # Weighted Sum of Coordinates
                centroid_y = (binary_mask_5d * y_grid).sum(dim=(2, 3)) / mass
                centroid_x = (binary_mask_5d * x_grid).sum(dim=(2, 3)) / mass
                
                # Normalize Centroid to [-1, 1] (Match Spatial Softmax!)
                # Note: grid_sample coords are (x, y)
                centroid_x_norm = (centroid_x / (W - 1)) * 2 - 1
                centroid_y_norm = (centroid_y / (H - 1)) * 2 - 1
                
                target_centroid = torch.stack([centroid_x_norm, centroid_y_norm], dim=-1) # (B, T, 2)
                
                # Pull the MEAN of all keypoints for this object to the centroid
                # We don't want to collapse them all to a point, just the group center.
                kps_mean = cam_kps_5d.mean(dim=2) # (B, T, 2)
                
                # This loss ALWAYS has a gradient, even if points are far away
                magnet_dist = F.mse_loss(kps_mean, target_centroid, reduction='none')
                magnet_loss_masked = magnet_dist.mean(dim=-1) * is_visible
                total_magnet_loss += magnet_loss_masked.sum()

                # --- B. Existing Mask Constraint ---
                flat_kps = cam_kps_5d.view(-1, 1, len(kp_indices), 2)
                flat_mask = cam_mask_5d.reshape(-1, H, W)
                binary_mask_flat = (torch.abs(flat_mask - class_id) < 0.1).float().unsqueeze(1)
                
                # Sample
                sampled_val = F.grid_sample(binary_mask_flat, flat_kps, align_corners=False)
                
                # Mask Loss per item
                # sampled_val: [0, 1]. We want 1 (inside). loss = 1 - val.
                loss_per_item = (1.0 - sampled_val).squeeze() # (B*T, N)
                loss_per_item = loss_per_item.mean(dim=-1) # (B*T,) avg over N points
                
                # Apply Visibility
                visible_flat = is_visible.view(-1) # (B*T,)
                masked_loss = loss_per_item * visible_flat
                
                total_mask_loss += masked_loss.sum()
                valid_items_mask += visible_flat.sum()
                
                # --- C. Separation ---
                diff = cam_kps_5d.unsqueeze(3) - cam_kps_5d.unsqueeze(2)
                dist_matrix = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
                eye = torch.eye(len(kp_indices), device=keypoints.device).view(1, 1, len(kp_indices), len(kp_indices))
                dist_masked = dist_matrix + (eye * 10.0)
                
                sep_loss_raw = F.relu(self.sep_threshold - dist_masked).mean(dim=(2,3)) # (B, T)
                sep_loss_masked = sep_loss_raw * is_visible
                total_sep_loss += sep_loss_masked.sum()

                # --- D. Dynamic Rigidity ---
                dist_t0 = dist_matrix[:, 0, :, :]
                dist_t1 = dist_matrix[:, 1, :, :]
                
                vis_t0 = is_visible[:, 0] # (B,)
                vis_t1 = is_visible[:, 1] # (B,)
                both_visible = (vis_t0 * vis_t1) # (B,)

                structural_delta = torch.abs(dist_t0 - dist_t1).mean(dim=(1,2))
                
                rigid_loss_masked = structural_delta * both_visible
                total_dynamic_rigid_loss += rigid_loss_masked.sum()
                valid_items_rigidity += both_visible.sum()

        if valid_items_mask > 0:
            total_mask_loss /= valid_items_mask
            total_sep_loss /= valid_items_mask
            total_magnet_loss /= valid_items_mask
        
        if valid_items_rigidity > 0:
            total_dynamic_rigid_loss /= valid_items_rigidity

        # Weighted Sum
        # Give Magnet Loss a high weight (e.g., 10.0) initially to snap points into place
        return total_mask_loss, total_sep_loss, total_magnet_loss, total_dynamic_rigid_loss
import torch
import torch.nn as nn
import torch.nn.functional as F

class TargetedRigidityLoss(nn.Module):
    def __init__(self, num_cameras=2, horizon=2, sep_threshold=0.02, magnet_weight=1.0):
        """
        sep_threshold: 0.02 (approx 1-2 pixels) prevents collapse but fits in small objects.
        magnet_weight: decay this over training (start high, end low).
        """
        super().__init__()
        self.num_cams = num_cameras
        self.horizon = horizon
        self.sep_threshold = sep_threshold
        self.magnet_weight = magnet_weight
        self.compact_return = True

    def forward(self, keypoints, masks, id_to_kp_group):
        """
        keypoints: (B*T, 64) -> All keypoints (supervised + unsupervised)
        masks:     (B*T, Cams, H, W)
        id_to_kp_group: {class_id: [kp_idx_1, kp_idx_2]} 
                        Only these indices will be supervised.
        """
        # 1. Reshape to (B, T, Cam, Kps, 2)
        # Note: We assume keypoints are [-1, 1] from SpatialSoftmax
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon
        num_kps_total = keypoints.shape[1] // 2 
        kps_per_cam = num_kps_total // self.num_cams
        
        # (B, T, Cam, Total_KPs, 2)
        kps_5d = keypoints.view(B, self.horizon, self.num_cams, kps_per_cam, 2)
        
        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)

        # Initialize Losses
        loss_dict = {
            "mask": torch.tensor(0.0, device=keypoints.device),
            "sep": torch.tensor(0.0, device=keypoints.device),
            "magnet": torch.tensor(0.0, device=keypoints.device),
            "rigid": torch.tensor(0.0, device=keypoints.device),
            "stationarity": torch.tensor(0.0, device=keypoints.device), # For occlusions
        }
        
        counts = {k: torch.tensor(0.0, device=keypoints.device) for k in loss_dict.keys()}

        # Grid for Centroids (normalized -1 to 1)
        y_grid, x_grid = torch.meshgrid(torch.arange(H, device=keypoints.device), 
                                        torch.arange(W, device=keypoints.device), indexing='ij')
        x_grid = (x_grid / (W - 1)) * 2 - 1
        y_grid = (y_grid / (H - 1)) * 2 - 1

        # 2. Iterate ONLY over the groups we want to supervise
        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)
            
            for c in range(self.num_cams):
                # --- A. Data Extraction ---
                # Get the N keypoints assigned to this object
                # Shape: (B, T, N_subset, 2)
                obj_kps = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor)
                
                # Get Mask: (B, T, H, W)
                obj_mask_raw = masks_5d[:, :, c, :, :]
                # Binary Mask (Nearest Neighbor safe)
                obj_mask_binary = (torch.abs(obj_mask_raw - class_id) < 0.4).float()
                
                # --- B. Visibility Check ---
                # Count pixels to see if object is there
                pixel_count = obj_mask_binary.sum(dim=(-1, -2)) # (B, T)
                is_visible = (pixel_count > 10.0).float() # (B, T)
                
                # --- C. Visible Branch (Constraint Enforcement) ---
                if is_visible.sum() > 0:
                    # 1. Magnet Loss (Individual Pull)
                    # Compute Centroid
                    mass = pixel_count + 1e-6
                    c_x = (obj_mask_binary * x_grid).sum(dim=(-1, -2)) / mass
                    c_y = (obj_mask_binary * y_grid).sum(dim=(-1, -2)) / mass
                    centroid = torch.stack([c_x, c_y], dim=-1).unsqueeze(2) # (B, T, 1, 2)
                    
                    # Expand centroid to N keypoints so each is pulled individually
                    target = centroid.expand_as(obj_kps)
                    
                    # MSE
                    mag_loss = F.mse_loss(obj_kps, target, reduction='none').mean(dim=-1) # (B, T, N)
                    # Mask and Sum
                    loss_dict["magnet"] += (mag_loss.mean(dim=-1) * is_visible).sum()
                    counts["magnet"] += is_visible.sum()

                    # 2. Mask Loss (Grid Sample)
                    # Flatten B,T for grid_sample
                    flat_kps = obj_kps.view(-1, 1, len(kp_indices), 2)
                    flat_mask = obj_mask_binary.view(-1, 1, H, W)
                    
                    # Sample (1=Inside, 0=Outside)
                    sampled = F.grid_sample(flat_mask, flat_kps, align_corners=False) # (B*T, 1, 1, N)
                    sampled = sampled.view(B, self.horizon, -1) # (B, T, N)
                    
                    # Loss = 1 - Value
                    m_loss = (1.0 - sampled).mean(dim=-1) * is_visible
                    loss_dict["mask"] += m_loss.sum()
                    counts["mask"] += is_visible.sum()

                    # 3. Separation Loss (Anti-Collapse)
                    # Pairwise distances
                    diff = obj_kps.unsqueeze(3) - obj_kps.unsqueeze(2) # (B, T, N, N, 2)
                    dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
                    
                    # Diagonal Mask (don't push point away from itself)
                    eye = torch.eye(len(kp_indices), device=keypoints.device).view(1, 1, len(kp_indices), len(kp_indices))
                    dist = dist + (eye * 10.0)
                    
                    # Threshold check
                    sep = F.relu(self.sep_threshold - dist).mean(dim=(2, 3)) # (B, T)
                    loss_dict["sep"] += (sep * is_visible).sum()
                    counts["sep"] += is_visible.sum()

                    # 4. Rigidity Loss (Temporal)
                    # Requires Visibility at T AND T+1
                    if self.horizon >= 2:
                        # Compare structure at T0 and T1
                        # dist shape: (B, T, N, N)
                        d_t0 = dist[:, 0]
                        d_t1 = dist[:, 1]
                        
                        # Delta
                        delta = torch.abs(d_t0 - d_t1).mean(dim=(1, 2)) # (B,)
                        
                        # Pair Visibility
                        pair_vis = is_visible[:, 0] * is_visible[:, 1]
                        
                        loss_dict["rigid"] += (delta * pair_vis).sum()
                        counts["rigid"] += pair_vis.sum()

                # --- D. Occluded Branch (Stationarity) ---
                # If object is NOT visible, minimize movement from previous frame
                # "Stay where you were"
                is_occluded = 1.0 - is_visible
                if is_occluded.sum() > 0 and self.horizon >= 2:
                    # If T1 is occluded, try to match T0 (if T0 was visible)
                    # Or just minimize velocity regardless (Stationarity)
                    
                    vel = torch.abs(obj_kps[:, 1] - obj_kps[:, 0]).mean(dim=(1, 2)) # (B,)
                    
                    # Apply only if T1 is occluded (we don't want it flying away)
                    # We penalize movement during occlusion
                    occ_mask = is_occluded[:, 1] # Only care if current frame is bad
                    
                    loss_dict["stationarity"] += (vel * occ_mask).sum()
                    counts["stationarity"] += occ_mask.sum()

        # 3. Normalize & Aggregate
        final_loss = 0.0
        
        if counts["mask"] > 0:
            final_loss += loss_dict["mask"] / counts["mask"]
        
        if counts["sep"] > 0:
            final_loss += loss_dict["sep"] / counts["sep"]
            
        if counts["magnet"] > 0:
            # Scale magnet by weight (decay this during training!)
            final_loss += (loss_dict["magnet"] / counts["magnet"]) * self.magnet_weight
            
        if counts["rigid"] > 0:
            final_loss += (loss_dict["rigid"] / counts["rigid"]) * 2.0 # Weight rigidity higher
            
        if counts["stationarity"] > 0:
            final_loss += (loss_dict["stationarity"] / counts["stationarity"]) * 1.0

        return final_loss, loss_dict
if __name__ == "__main__":
    keypoints = torch.randn(512, 64)
    heatmaps = torch.randn(512, 32, 32, 32)
    masks = torch.ones(512, 2, 128, 128)*10.0
    actions = torch.randn(512, 4)
    kp_id_mapping = {
        10: [0, 1],   # panda_hand (Wrist)
        12: [2,3],      # panda_leftfinger
        13: [4,5],      # panda_rightfinger
        18: [6, 7],   # cubeA
        19: [8]    # cubeB
    }
    loss = KeypointRegularizationLoss2(separation_threshold=0.3)
    lm, ls = loss(keypoints, heatmaps, masks)
    print("Mask Loss:", lm.item())  
    print("Separation Loss:", ls.item())

    # Grouped Loss Test
    loss2 = GroupedKeypointRegularizationLoss(separation_threshold=10.0)
    lm2, ls2 = loss2(keypoints, heatmaps, masks, kp_id_mapping)
    print("Grouped Mask Loss:", lm2.item())
    print("Grouped Separation Loss:", ls2.item())

    

    loss4 = SpatioTemporalRigidityLoss(num_cameras=2, horizon=2, sep_threshold=0.1)
    lstr_mask, lstr_rigid, _,_ = loss4(keypoints, masks, kp_id_mapping)
    print("Spatio-Temporal Rigidity Mask Loss:", lstr_mask.item())
    print("Spatio-Temporal Rigidity Rigidity Loss:", lstr_rigid.item())
    
    loss5 = TargetedRigidityLoss(num_cameras=2, horizon=2, sep_threshold=0.02, magnet_weight=1.0)
    ltr_final, ltr_dict = loss5(keypoints, masks, kp_id_mapping)
    print("Targeted Rigidity Final Loss:", ltr_final.item())

    loss6 = ActionAwareGhostLossv2(action_dim=4, num_cameras=2, ghost_kps_count=8, horizon=2)
    lagl_loss = loss6(keypoints, actions)
    print("Action-Aware Ghost Loss v2:", lagl_loss.item())
