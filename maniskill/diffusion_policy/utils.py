import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from h5py import Dataset, File, Group
from torch.utils.data.sampler import Sampler
import copy
class SpatioTemporalRigidityLossv3(nn.Module):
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
        # We know input is 512, so Batch must be 256 if Horizon is 2
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon 
        
        # 64 floats / 2 cams / 2 coords = 16 keypoints per object per view
        num_kps_per_cam = keypoints.shape[1] // (self.num_cams * 2)

        # Reshape to Holy 5D Tensor: (B, Time, Cam, Kps, XY)
        # We assume the dataloader stacks time: [Batch1_T0, Batch1_T1, Batch2_T0...]
        # Check your dataloader! If it shuffles T0 and T1, this breaks.
        kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        
        # Reshape masks similarly for sampling: (B, Time, Cam, H, W)
        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)

        total_mask_loss = torch.tensor(0.0, device=keypoints.device)
        total_sep_loss = torch.tensor(0.0, device=keypoints.device)
        total_dynamic_rigid_loss = torch.tensor(0.0, device=keypoints.device)

        # 2. Iterate Semantic Groups
        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)
            # 3. Iterate Cameras (Stereo Independence)
            for c in range(self.num_cams):
                # Extract (B, T, N_sub, 2)
                cam_kps = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor)
                cam_mask = masks_5d[:, :, c, :, :] # (B, T, H, W)

                # --- A. Mask Constraint (Same as before, but over B*T) ---
                # Flatten B and T for grid sampling efficiently
                flat_kps = cam_kps.view(-1, 1, len(kp_indices), 2) # (B*T, 1, N, 2)
                flat_mask = cam_mask.reshape(-1, H, W) # (B*T, H, W)
                
                # Binary mask creation
                binary_mask = (torch.abs(flat_mask - class_id) < 0.1).float().unsqueeze(1)

                # --- SOFT MASK FOR GRADIENTS ---
                # Binary mask has 0 gradients. We blur it to create an attraction field.
                # Kernel size controls attraction radius. 
                # Max(binary, soft) ensures we target 1.0 inside the object.
                k_size = 31
                soft_mask = F.avg_pool2d(binary_mask, kernel_size=k_size, stride=1, padding=k_size//2)
                # Normalize soft mask to be stronger if object is small (optional, but helps)
                # soft_mask = soft_mask / (soft_mask.amax(dim=(2,3), keepdim=True) + 1e-6) 
                
                # Combine: 1.0 inside, decaying gradient outside
                attraction_mask = torch.max(binary_mask, soft_mask)
                
                # Sample
                sampled_val = F.grid_sample(attraction_mask, flat_kps, align_corners=False)
                total_mask_loss += (1.0 - sampled_val).mean()
                
                # --- B. Separation (Prevent Collapse) ---
                # Calculate pairwise dists for every frame
                diff = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2) # (B, T, N, 1, 2) - (B, T, 1, N, 2)
                dist_matrix = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6) # (B, T, N, N)
                
                # Penalty (averaged over B and T)
                # Diagonal masking
                eye = torch.eye(len(kp_indices), device=keypoints.device).view(1, 1, len(kp_indices), len(kp_indices))
                dist_masked = dist_matrix + (eye * 10.0)
                total_sep_loss += F.relu(self.sep_threshold - dist_masked).mean()

                # --- C. DYNAMIC RIGIDITY (The Temporal Hack) ---
                # We want the distance matrix structure at T=0 to match T=1
                # dist_matrix shape: (B, T, N, N)
                
                dist_t0 = dist_matrix[:, 0, :, :] # (B, N, N)
                dist_t1 = dist_matrix[:, 1, :, :] # (B, N, N)
                
                # The change in structural distance should be ZERO
                # "The bottle didn't stretch between frame 0 and 1"
                structural_delta = torch.abs(dist_t0 - dist_t1)
                
                total_dynamic_rigid_loss += structural_delta.mean()

        # Weighted Sum
        # Dynamic rigidity is extremely clean (noise-free), so weight it high.
        return total_mask_loss, total_sep_loss, 0.0, (total_dynamic_rigid_loss * 2.0)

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

        return total_mask_loss, total_sep_loss, 0.0, 0.0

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

        return loss_mask + loss_sep + (loss_rigid * self.rigidity_weight)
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
        # We know input is 512, so Batch must be 256 if Horizon is 2
        B_flat = keypoints.shape[0]
        B = B_flat // self.horizon 
        
        # 64 floats / 2 cams / 2 coords = 16 keypoints per object per view
        num_kps_per_cam = keypoints.shape[1] // (self.num_cams * 2)

        # Reshape to Holy 5D Tensor: (B, Time, Cam, Kps, XY)
        # We assume the dataloader stacks time: [Batch1_T0, Batch1_T1, Batch2_T0...]
        # Check your dataloader! If it shuffles T0 and T1, this breaks.
        kps_5d = keypoints.view(B, self.horizon, self.num_cams, num_kps_per_cam, 2)
        
        # Reshape masks similarly for sampling: (B, Time, Cam, H, W)
        H, W = masks.shape[-2:]
        masks_5d = masks.view(B, self.horizon, self.num_cams, H, W)

        total_mask_loss = torch.tensor(0.0, device=keypoints.device)
        total_sep_loss = torch.tensor(0.0, device=keypoints.device)
        total_dynamic_rigid_loss = torch.tensor(0.0, device=keypoints.device)

        # 2. Iterate Semantic Groups
        for class_id, kp_indices in id_to_kp_group.items():
            kp_idx_tensor = torch.tensor(kp_indices, device=keypoints.device)
            # 3. Iterate Cameras (Stereo Independence)
            for c in range(self.num_cams):
                # Extract (B, T, N_sub, 2)
                cam_kps = kps_5d[:, :, c, :, :].index_select(2, kp_idx_tensor)
                cam_mask = masks_5d[:, :, c, :, :] # (B, T, H, W)

                # --- A. Mask Constraint (Same as before, but over B*T) ---
                # Flatten B and T for grid sampling efficiently
                flat_kps = cam_kps.view(-1, 1, len(kp_indices), 2) # (B*T, 1, N, 2)
                flat_mask = cam_mask.reshape(-1, H, W) # (B*T, H, W)
                
                # Binary mask creation
                binary_mask = (torch.abs(flat_mask - class_id) < 0.1).float().unsqueeze(1)
                
                # Sample
                sampled_val = F.grid_sample(binary_mask, flat_kps, align_corners=False)
                total_mask_loss += (1.0 - sampled_val).mean()
                
                # --- B. Separation (Prevent Collapse) ---
                # Calculate pairwise dists for every frame
                diff = cam_kps.unsqueeze(3) - cam_kps.unsqueeze(2) # (B, T, N, 1, 2) - (B, T, 1, N, 2)
                dist_matrix = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6) # (B, T, N, N)
                
                # Penalty (averaged over B and T)
                # Diagonal masking
                eye = torch.eye(len(kp_indices), device=keypoints.device).view(1, 1, len(kp_indices), len(kp_indices))
                dist_masked = dist_matrix + (eye * 10.0)
                total_sep_loss += F.relu(self.sep_threshold - dist_masked).mean()

                # --- C. DYNAMIC RIGIDITY (The Temporal Hack) ---
                # We want the distance matrix structure at T=0 to match T=1
                # dist_matrix shape: (B, T, N, N)
                
                dist_t0 = dist_matrix[:, 0, :, :] # (B, N, N)
                dist_t1 = dist_matrix[:, 1, :, :] # (B, N, N)
                
                # The change in structural distance should be ZERO
                # "The bottle didn't stretch between frame 0 and 1"
                structural_delta = torch.abs(dist_t0 - dist_t1)
                
                total_dynamic_rigid_loss += structural_delta.mean()

        # Weighted Sum
        # Dynamic rigidity is extremely clean (noise-free), so weight it high.
        return total_mask_loss, total_sep_loss, 0.0, (total_dynamic_rigid_loss * 2.0)
if __name__ == "__main__":
    keypoints = torch.randn(512, 64)
    heatmaps = torch.randn(512, 32, 32, 32)
    masks = torch.ones(512, 2, 128, 128)*10.0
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

    loss3 = SemanticRigidityLoss(separation_threshold=0.1, rigidity_weight=0.5)
    ltotal = loss3(keypoints, masks[:,0], kp_id_mapping)
    print("Semantic Rigidity Loss:", ltotal.item())

    loss4 = SpatioTemporalRigidityLoss(num_cameras=2, horizon=2, sep_threshold=0.1)
    lstr_mask, lstr_rigid = loss4(keypoints, masks, kp_id_mapping)
    print("Spatio-Temporal Rigidity Mask Loss:", lstr_mask.item())
    print("Spatio-Temporal Rigidity Rigidity Loss:", lstr_rigid.item())
    
