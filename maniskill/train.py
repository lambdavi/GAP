
# MAIN FILE FOR UNIFIED RGB+DEPTH+SEGMENTATION DIFFUSION POLICY TRAINING
# new encoder with separate weights for each camera view
import os
import random
import time
import sys
import yaml
from collections import defaultdict
from dataclasses import dataclass, field, fields
from functools import partial
from typing import List, Optional
import matplotlib.cm as cm
import gymnasium as gym
from gymnasium.vector.vector_env import VectorEnv
import numpy as np
import h5py
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import matplotlib.pyplot as plt
import cv2
from tqdm import tqdm
import tyro
from diffusers.optimization import get_scheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.training_utils import EMAModel
from gymnasium import spaces
from diffusion_policy.flatten_unified import FlattenUnifiedObservationWrapper
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.dataset import Dataset
from torch.utils.data.sampler import BatchSampler, RandomSampler
from torch.utils.tensorboard import SummaryWriter

from diffusion_policy.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.simple_unet import SimpleUNet
from diffusion_policy.evaluate import evaluate
from diffusion_policy.make_env import make_eval_envs

from diffusion_policy.conv_dec import MaskDecoder

from diffusion_policy.cnn import LeRobotResNetBackbone
from diffusion_policy.dino import DinoBackbone
from diffusion_policy.vc1 import VC1Backbone
from diffusion_policy.perfect_keypoint import PerfectKeypointBackbone as StandalonePerfectKeypointBackbone
from diffusion_policy.adapter import CameraPostAdapter, should_freeze_adapter_param
from diffusion_policy.multiview_adapter import MultiViewWrapperAdvSplit
import torch.nn as nn
from diffusion_policy.gap_loss import GAPLoss 
from diffusion_policy.utils import (
    MultiViewWrapperAdv,
    SoftDiceLoss,
    KeypointRegularizationLoss2 as KeypointRegularizationLoss,
    GroupedKeypointRegularizationLoss,
    SpatioTemporalRigidityLoss,
    SpatioTemporalRigidityLoss as STRL,
    IterationBasedBatchSampler,
    build_state_obs_extractor,
    convert_obs,
    worker_init_fn,
    load_evaluation_data,
)

from diffusion_policy.utils_new import (
    SpatioTemporalRigidityLoss as STRL2,
    ActionAwareGhostLossv2 as AAGL)
import warnings



class DummyWriter:
    def add_text(self, *args, **kwargs): pass
    def add_scalar(self, *args, **kwargs): pass
    def close(self): pass

warnings.filterwarnings("ignore")


@dataclass
class Args:
    exp_name: Optional[str] = None
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "ManiSkill"
    """the wandb's project name"""
    wandb_entity: Optional[str] = None
    """the entity (team) of wandb's project"""
    wandb_tags: List[str] = field(default_factory=list)
    """extra tags for wandb"""
    wandb_group: Optional[str] = None
    capture_video: bool = True
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    env_id: str = "PegInsertionSide-v1"
    """the id of the environment"""
    demo_path: str = (
        "demos/PegInsertionSide-v1/trajectory.state.pd_ee_delta_pose.physx_cpu.h5"
    )
    """the path of demo dataset, it is expected to be a ManiSkill dataset h5py format file"""
    num_demos: Optional[int] = None
    """number of trajectories to load from the demo dataset"""
    total_iters: int = 1_000_000
    """total timesteps of the experiment"""
    batch_size: int = 256
    """the batch size of sample from the replay memory"""
    include_velocity: bool = True
    """if toggled, include velocity observations"""
    # Diffusion Policy specific arguments
    lr: float = 1e-4
    """the learning rate of the diffusion policy"""
    obs_horizon: int = 2  # Seems not very important in ManiSkill, 1, 2, 4 work well
    act_horizon: int = 8  # Seems not very important in ManiSkill, 4, 8, 15 work well
    pred_horizon: int = 16  # 16->8 leads to worse performance, maybe it is like generate a half image; 16->32, improvement is very marginal
    diffusion_step_embed_dim: int = 64  # not very important
    """dimension of the diffusion step embedding"""
    unet_dims: List[int] = field(
        default_factory=lambda: [64, 128, 256]
    )  # default setting is about ~4.5M params
    n_groups: int = 8  # jigu says it is better to let each group have at least 8 channels; it seems 4 and 8 are simila
    diffusion_scheduler: str = "DDPM"
    """the diffusion scheduler to use for the training. Can be "DDPM" or "DDIM"."""
    fusion_mode: str = "early" 
    """The fusion strategy for multiple cameras. 'early' (channel concat) or 'late' (separate encoders)."""
    # Environment/experiment specific arguments
    obs_mode: str = "rgb+segmentation"
    """The observation mode to use for the environment, which dictates what visual inputs to pass to the model. Can be "rgb", "depth", "segmentation", "rgb+depth", "rgb+segmentation", "depth+segmentation", or "rgb+depth+segmentation"."""
    binary_segmentation: bool = True
    """If toggled, treat segmentation masks as binary masks (foreground vs background) rather than multi-class segmentation."""
    max_episode_steps: Optional[int] = None
    """Change the environments' max_episode_steps to this value. Sometimes necessary if the demonstrations being imitated are too short. Typically the default
    max episode steps of environments in ManiSkill are tuned lower so reinforcement learning agents can learn faster."""
    log_freq: int = 1000
    """the frequency of logging the training metrics"""
    eval_freq: int = 5000
    """the frequency of evaluating the agent on the evaluation environments"""
    additional_viz_freq: int = 20000
    """the frequency of generating additional visualizations for the training process."""
    save_freq: Optional[int] = None
    """the frequency of saving the model checkpoints. By default this is None and will only save checkpoints based on the best evaluation metrics."""
    num_eval_episodes: int = 100
    """the number of episodes to evaluate the agent on"""
    num_eval_envs: int = 10
    """the number of parallel environments to evaluate the agent on"""
    sim_backend: str = "physx_cpu"
    """the simulation backend to use for evaluation environments. can be "cpu" or "gpu"""
    num_dataload_workers: int = 0
    """the number of workers to use for loading the training data in the torch dataloader"""
    control_mode: str = "pd_joint_delta_pos"
    """the control mode to use for the evaluation environments. Must match the control mode of the demonstration dataset."""
    num_cameras: int = 2
    # additional tags/configs for logging purposes to wandb and shared comparisons with other algorithms
    demo_type: Optional[str] = None
    goal_conditioning: bool = False
    """if toggled, use goal conditioning"""
    random_crop: bool = False
    """if toggled, use random crop augmentation during training"""
    active_seg: bool = False
    """if toggled, only use the active segmentation mask (IDs 10-18)"""
    soft_segmentation: bool = False
    """if toggled, use soft segmentation masks (gaussian blobs) instead of binary masks"""
    vision_model: str = "plain_conv"
    """the convolutional backbone to use for the model. Can be "plain_conv" or "resnet18" or "better_conv."""
    use_mask_loss: bool = False
    """activates reconstruction loss. only usable with better_conv for now"""
    mask_loss: str = "bce"
    """the type of mask loss to use. Can be "dice" or other supported loss functions."""
    loss_func: str = "mse"
    """the loss function to use for training. Can be "mse", "l1", or other supported loss functions."""
    decay_mask_loss: bool = False
    """if toggled, the mask loss weight will decay linearly to 0 over the course of training"""
    decay_end_iter: int = 40000
    """the iteration at which the mask loss weight will reach 0 if decay_mask_loss is true"""
    val_ratio: float = 0.00
    """the ratio of demonstrations to use for validation"""
    sampling_strategy: str = "first"
    """strategy to sample demonstrations: 'first', 'random', 'uniform', 'fps'"""
    num_diffusion_steps: int = 100
    """the number of diffusion steps to use in the diffusion process"""
    use_spatial_softmax: bool = True
    """if toggled, use spatial softmax in the model"""
    temperature: float = 1.0
    """the temperature parameter for spatial softmax"""
    spatial_softmax_strategy: str = "vanilla"
    """the spatial softmax strategy to use. Can be "vanilla" or "gaussian"."""
    num_keypoints: int = 32
    """number of keypoints for spatial softmax"""
    mask_loss_weight: float = 1.0
    """the weight of the mask reconstruction loss"""
    positive_weight: float = 1.0
    """the positive class weight for weighted BCE loss"""
    fusion_mode: str = "early"
    """the fusion strategy for multiple cameras. 'early' (channel concat) or 'late' (separate encoders)."""
    separate_camera_weights: bool = False
    """if toggled, use separate weights for each camera in late fusion mode."""
    mask_rgb: bool = False
    """if toggled, use the segmentation mask to filter out the rgb image"""
    pretrained_encoder: bool = False
    """if toggled, use a pretrained encoder for visual feature extraction"""
    pretrained_vision_encoder_path: Optional[str] = None
    """Path to a pretrained vision encoder checkpoint"""
    load_policy: bool = False
    """if toggled, load the entire policy (agent) from the checkpoint instead of just the visual encoder"""
    freeze_backbone: bool = False
    """if toggled, freeze the backbone of the visual encoder during training"""
    freeze_adapters: bool = False
    """if toggled, freeze all layers except the final FC layer in adapters when using a pretrained encoder"""
    use_predicted_seg_dataset: bool = False
    """if toggled, use the predicted segmentation from the dataset instead of ground truth"""
    seg_model_path: Optional[str] = None
    """path to the pretrained segmentation model for inference"""
    seg_num_classes: int = 4
    """number of classes for the segmentation model"""
    pretrain_model: Optional[str] = None
    kp_per_object: List[int] = field(default_factory=lambda: [2, 1, 1, 2, 2])
    """number of keypoints per object"""
    kp_object_ids: List[int] = field(default_factory=lambda: [10, 12, 13, 18, 19])
    """the object IDs to extract keypoints from"""
    
    # Perfect Keypoint specific arguments
    pk_type: str = "per_id"
    """Type of perfect keypoint extraction: 'per_id' (one keypoint per semantic ID) or 'grouped_gripper' (gripper parts merged into one object)"""
    pk_use_pca: bool = True
    """If toggled, include PCA orientation in keypoint features. If False, only use centroids."""
    pk_noise_std: float = 0.0
    """Standard deviation of Gaussian noise to add to keypoints during training (not eval)."""
    pk_virtual_anchor: bool = False
    """If toggled, remove absolute coordinates (centroids, midpoints) and only use relative ones (distances, orientations)."""

    warmup_iters: int = 0
    """Number of iterations for visual encoder warmup training (supervising keypoints with centroids)."""
    
    # LoRA specific arguments
    use_lora: bool = False
    """if toggled, use LoRA (Low-Rank Adaptation) for fine-tuning the vision backbone"""
    lora_r: int = 8
    """LoRA rank parameter - controls the rank of the low-rank matrices"""
    lora_alpha: int = 16
    """LoRA alpha parameter - scaling factor for LoRA weights"""
    lora_dropout: float = 0.1
    """Dropout probability for LoRA layers"""
    lora_target_modules: Optional[List[str]] = None
    """Target modules to apply LoRA to. If None, uses default modules for the model type"""
    
    # Memory & Training Optimization arguments
    gradient_accumulation_steps: int = 1
    """Number of gradient accumulation steps (effective batch size = batch_size * gradient_accumulation_steps)"""
    use_amp: bool = True
    """if toggled, use Automatic Mixed Precision (AMP) training with bfloat16"""
    gradient_checkpointing: bool = False
    """if toggled, enable gradient checkpointing for vision transformers to save memory"""
    num_dataload_workers: int = 0
    """number of workers for DataLoader (set to 0 to avoid memory leaks with .to(device) in Dataset)"""
    spatial_softmax_version: str = "v1"
    vc1_interpolation: bool = False
    pretrain_loss: str = "gap_loss"
    vit_normalization: str = "imagenet"
    """ imagenet or avg"""
    vit_upsample_first: bool = True
    """if toggled, upsample the feature map before applying spatial softmax. This is important for ViT backbones where the feature map is very small (e.g., 8x8) and we want more keypoints."""
    use_post_adapter: bool = False
    """if toggled, use a post-adapter before the spatial softmax to transform the feature map."""
    use_transformer: bool = False
    """if toggled, use a transformer in the post-adapter."""
    post_adapter_last_act: bool = False
    """If toggled, apply an activation function to the output of the post-adapter MLP."""
    post_adapter_layer_norm: bool = False
    """if toggled, use layer normalization in the post-adapter MLP."""
    fuse_cameras_strategy: str = "cat"
    """Strategy for fusing cameras: 'concat' or 'mlp' or 'transformer'"""


def extract_all_positions(keys, h5_file):
    positions = []
    valid_indices = []
    for i, key in enumerate(keys):
        traj = h5_file[key]
        pos = []
        if 'env_states' in traj:
            env_states = traj['env_states']
            if 'actors' in env_states:
                actors = env_states['actors']
                if 'cubeA' in actors:
                    pos.extend(actors['cubeA'][0, :3])
                if 'cubeB' in actors:
                    pos.extend(actors['cubeB'][0, :3])
        
        if len(pos) == 6: # Ensure we have both cubes
            positions.append(pos)
            valid_indices.append(i)
            
    return np.array(positions), valid_indices

def farthest_point_sampling(positions, n_samples, seed=42):
    np.random.seed(seed)
    n_total = positions.shape[0]
    if n_total < n_samples:
        return np.arange(n_total)
        
    indices = [np.random.randint(n_total)]
    distances = np.full(n_total, np.inf)
    
    for _ in range(n_samples - 1):
        last_center = positions[indices[-1]]
        # Euclidean distance
        dist = np.linalg.norm(positions - last_center, axis=1)
        distances = np.minimum(distances, dist)
        # Pick the point with the largest minimum distance
        next_idx = np.argmax(distances)
        indices.append(next_idx)
        
    return indices

def load_content_from_h5_file(file):
    if isinstance(file, (h5py.File, h5py.Group)):
        return {key: load_content_from_h5_file(file[key]) for key in list(file.keys())}
    elif isinstance(file, h5py.Dataset):
        return file[()]
    else:
        raise NotImplementedError(f"Unsupported h5 file type: {type(file)}")


def normalize_demo_obs_camera_keys(obs: dict) -> dict:
    """Some HDF5 demos store the fixed third-person stream as render_camera; env uses base_camera."""
    for branch_key in ("sensor_data", "sensor_param"):
        if branch_key not in obs or not isinstance(obs[branch_key], dict):
            continue
        b = obs[branch_key]
        if "render_camera" in b and "base_camera" not in b:
            b["base_camera"] = b.pop("render_camera")
    return obs


def reorder_keys(d, ref_dict):
    out = dict()
    for k, v in ref_dict.items():
        if isinstance(v, dict) or isinstance(v, spaces.Dict):
            out[k] = reorder_keys(d[k], ref_dict[k])
        else:
            out[k] = d[k]
    return out


class SmallDemoDataset_DiffusionPolicy(Dataset):  # Load everything into memory
    def __init__(
        self,
        data_path,
        obs_process_fn,
        obs_space,
        include_rgb,
        include_depth,
        include_segmentation,
        include_goal,
        device,
        num_traj,
        start_idx=0,
        num_eval_episodes=0,
        sampling_strategy="first",
        seed=None,
    ):
        self.include_rgb = include_rgb
        self.include_depth = include_depth
        self.include_segmentation = include_segmentation
        self.include_goal = include_goal
        from diffusion_policy.utils import load_demo_dataset, TARGET_KEY_TO_SOURCE_KEY

        print(
            "Initializing dataset with parameters:",
            include_rgb,
            include_depth,
            include_segmentation,
            include_goal,
            "Sampling Strategy:", sampling_strategy
        )
        
        # Determine which trajectories to load
        with h5py.File(data_path, "r") as f:
            # Try to sort numerically
            try:
                all_keys = sorted(list(f.keys()), key=lambda x: int(x.split('_')[-1]))
            except:
                all_keys = sorted(list(f.keys()))
                
            total_available = len(all_keys)
            target_count = num_traj + num_eval_episodes
            
            if target_count > total_available:
                print(f"Warning: Requested {target_count} trajectories but only {total_available} available.")
                target_count = total_available
                
            selected_keys = []
            
            if sampling_strategy == "first":
                selected_keys = all_keys[start_idx : start_idx + target_count]
            elif sampling_strategy == "random":
                if seed is not None:
                    np.random.seed(seed)
                shuffled_keys = list(all_keys)
                np.random.shuffle(shuffled_keys)
                selected_keys = shuffled_keys[start_idx : start_idx + target_count]
                try:
                    selected_keys = sorted(selected_keys, key=lambda x: int(x.split('_')[-1]))
                except:
                    selected_keys = sorted(selected_keys)
            elif sampling_strategy == "uniform":
                # Uniform sampling doesn't support start_idx/splitting well, assumes taking from whole dataset
                indices = np.linspace(0, total_available-1, target_count, dtype=int)
                selected_keys = [all_keys[i] for i in indices]
            elif sampling_strategy == "fps":
                print("Running Farthest Point Sampling...")
                all_positions, valid_indices = extract_all_positions(all_keys, f)
                
                if len(valid_indices) == 0:
                    print("Warning: FPS could not extract positions (maybe not StackCube task?). Falling back to 'first' strategy.")
                    selected_keys = all_keys[start_idx : start_idx + target_count]
                else:
                    # We need to select enough points to cover start_idx + target_count
                    needed = start_idx + target_count
                    if len(all_positions) < needed:
                        print(f"Warning: Only {len(all_positions)} valid trajectories for FPS. Using all.")
                        fps_indices_local = np.arange(len(all_positions))
                    else:
                        fps_indices_local = farthest_point_sampling(all_positions, needed, seed=seed)
                    
                    fps_indices_global = [valid_indices[i] for i in fps_indices_local]
                    # Take the slice corresponding to this split
                    sliced_indices = fps_indices_global[start_idx : start_idx + target_count]
                    selected_keys = [all_keys[i] for i in sliced_indices]
                    try:
                        selected_keys = sorted(selected_keys, key=lambda x: int(x.split('_')[-1]))
                    except:
                        selected_keys = sorted(selected_keys)
            else:
                raise ValueError(f"Unknown sampling strategy: {sampling_strategy}")
                
        print(f"Selected {len(selected_keys)} trajectories using {sampling_strategy} strategy.")
        
        print(f"Loading content for {len(selected_keys)} trajectories...")
        with h5py.File(data_path, "r") as f:
             raw_data = {key: load_content_from_h5_file(f[key]) for key in selected_keys}
             
        trajectories = {}
        for target_key in ["observations", "actions"]:
            source_key = TARGET_KEY_TO_SOURCE_KEY[target_key]
            trajectories[target_key] = [raw_data[key][source_key] for key in selected_keys]
        
        if args.use_predicted_seg_dataset:
            print("Using predicted segmentation from dataset...")
            count = 0
            for traj in trajectories["observations"]:
                if "sensor_data" in traj:
                    for cam_name, cam_data in traj["sensor_data"].items():
                        if "predicted_seg" in cam_data:
                            cam_data["segmentation"] = cam_data["predicted_seg"]
                            count += 1
            print(f"Swapped segmentation for {count} camera streams across trajectories.")

        # trajectories['observations'] is a list of dict, each dict is a traj, with keys in obs_space, values with length L+1
        # trajectories['actions'] is a list of np.ndarray (L, act_dim)
        print("Raw trajectory loaded, beginning observation pre-processing...")
        # Pre-process the observations, make them align with the obs returned by the obs_wrapper
        obs_traj_dict_list = []
        eval_observations = trajectories["observations"][num_traj:]
        trajectories["actions"] = trajectories["actions"][:num_traj]
        trajectories["observations"] = trajectories["observations"][:num_traj]
        for obs_traj_dict in trajectories["observations"]:
            normalize_demo_obs_camera_keys(obs_traj_dict)
            # --- Warmup Centroids: Extract Segmentation From Raw Dict ---
            # Even if obs_mode="rgb", we want segmentation for warmup ground truth.
            warmup_segmentation = None
            if args.warmup_iters > 0 and "sensor_data" in obs_traj_dict:
                 try:
                     segs = []
                     # Iterate over sorted cameras to maintain consistency
                     # ManiSkill structure: sensor_data -> cam_name -> segmentation
                     cam_names = sorted(obs_traj_dict["sensor_data"].keys())
                     
                     for cam in cam_names:
                         cam_data = obs_traj_dict["sensor_data"][cam]
                         if "segmentation" in cam_data:
                             segs.append(cam_data["segmentation"])
                             
                     if len(segs) > 0:
                         # Each seg is (T, H, W, 1) usually
                         # Transpose to (T, 1, H, W)
                         segs_t = [np.transpose(s, (0, 3, 1, 2)) for s in segs]
                         # Stack along camera dimension: (T, N_Cams, 1, H, W) -> squeeze -> (T, N_Cams, H, W)
                         warmup_segmentation = np.concatenate(segs_t, axis=1)
                         if warmup_segmentation.shape[2] == 1 and warmup_segmentation.ndim == 5:
                              warmup_segmentation = warmup_segmentation.squeeze(2)
                 except Exception as e:
                     print(f"Failed to extract raw segmentation for warmup: {e}")

            _obs_traj_dict = reorder_keys(
                obs_traj_dict, obs_space
            )  # key order in demo is different from key order in env obs
            _obs_traj_dict = obs_process_fn(_obs_traj_dict)

            # --- Warmup Centroids ---
            if args.warmup_iters > 0:
                 try:
                     # Prioritize the manually extracted segmentation (works for obs_mode="rgb")
                     if warmup_segmentation is not None:
                          _obs_traj_dict["warmup_segmentation"] = torch.from_numpy(warmup_segmentation.copy()).to(device=device, dtype=torch.float32)
                     # Fallback to processed observation if available (obs_mode="segmentation")
                     elif "segmentation" in _obs_traj_dict:
                         # Assuming processed seg is (T, K, H, W)
                         _obs_traj_dict["warmup_segmentation"] = _obs_traj_dict["segmentation"].clone().float()
                 except Exception as e:
                     print(f"Warmup centroid computation failed: {e}")
            # ------------------------

            if self.include_depth:
                _obs_traj_dict["depth"] = torch.Tensor(
                    _obs_traj_dict["depth"].astype(np.float32)
                ).to(device=device, dtype=torch.float16)
            if self.include_segmentation:
                if args.active_seg:
                    # Filter segmentation masks to only keep IDs 10-18 (excluding goal_region)
                    seg_mask = _obs_traj_dict["segmentation"].copy()
                    # Create a mask for valid segmentation IDs (10-18)
                    valid_mask = ((seg_mask >= 10) & (seg_mask <= 15)) | (
                        seg_mask >= 18
                    )
                    # Set invalid pixels to 0 (background)
                    seg_mask[~valid_mask] = 0
                    
                    
                    if args.binary_segmentation:
                        seg_mask[seg_mask > 0] = 1  # Convert to binary mask
                        _obs_traj_dict["segmentation"] = torch.Tensor(
                            seg_mask.astype(np.uint8)
                        ).to(device=device, dtype=torch.uint8)
                    else:
                        _obs_traj_dict["segmentation"] = torch.Tensor(
                            seg_mask.astype(np.uint8)
                        ).to(device=device, dtype=torch.uint8)
                else:
                    _obs_traj_dict["segmentation"] = torch.Tensor(
                        _obs_traj_dict["segmentation"].astype(np.uint8)
                    ).to(device=device, dtype=torch.uint8)
            if self.include_rgb:
                _obs_traj_dict["rgb"] = torch.from_numpy(_obs_traj_dict["rgb"]).to(
                    device
                )  # still uint8
                if args.mask_rgb and self.include_segmentation:
                    # Apply mask to RGB
                    rgb = _obs_traj_dict["rgb"]
                    seg = _obs_traj_dict["segmentation"]

                    T, C_rgb, H, W = rgb.shape
                    K = C_rgb // 3
                    
                    rgb = rgb.view(T, K, 3, H, W)
                    seg = seg.view(T, K, 1, H, W)
                    
                    mask = (seg > 0) # Boolean mask
                    
                    rgb = rgb * mask # Broadcasts over the 3 channels
                    
                    _obs_traj_dict["rgb"] = rgb.view(T, C_rgb, H, W)
            
            # State layout comes only from robust_state_obs_extractor (qpos [+ qvel] + extra).
            # Never slice state_dim // 2 — composite vectors are not [qpos|qvel] with equal halves.
            _obs_traj_dict["state"] = torch.from_numpy(
                np.asarray(_obs_traj_dict["state"], dtype=np.float32)
            ).to(device)
            if self.include_goal:
                if self.include_segmentation:
                    _obs_traj_dict["goal"] = (
                        _obs_traj_dict["segmentation"][-1]
                        .repeat(len(_obs_traj_dict["segmentation"]), 1, 1, 1)
                        .to(device)
                    )
                else:
                    _obs_traj_dict["goal"] = (
                        _obs_traj_dict["rgb"][-1]
                        .repeat(len(_obs_traj_dict["rgb"]), 1, 1, 1)
                        .to(device)
                    )
            obs_traj_dict_list.append(_obs_traj_dict)

        trajectories["observations"] = obs_traj_dict_list
        self.obs_keys = list(_obs_traj_dict.keys())
        # Pre-process the evaluation observations
        self.eval_goal_images = []
        for eval_obs_traj_dict in eval_observations:
            normalize_demo_obs_camera_keys(eval_obs_traj_dict)
            _eval_obs_traj_dict = reorder_keys(eval_obs_traj_dict, obs_space)
            _eval_obs_traj_dict = obs_process_fn(_eval_obs_traj_dict)
            if not include_segmentation:
                self.eval_goal_images.append(
                    torch.from_numpy(_eval_obs_traj_dict["rgb"][-1]).to(device=device)
                )
            else:
                if args.active_seg:
                    # Filter segmentation masks to only keep IDs 10-18 (excluding goal_region)
                    seg_mask = _eval_obs_traj_dict["segmentation"][-1]
                    # Create a mask for valid segmentation IDs (10-18)
                    valid_mask = ((seg_mask >= 10) & (seg_mask <= 15)) | (
                        seg_mask >= 18
                    )
                    # Set invalid pixels to 0 (background)
                    seg_mask[~valid_mask] = 0
                
                    self.eval_goal_images.append(
                        torch.from_numpy(seg_mask.astype(np.uint8)).to(
                            device=device, dtype=torch.uint8
                        )
                    )
                else:
                    self.eval_goal_images.append(
                        torch.from_numpy(
                            _eval_obs_traj_dict["segmentation"][-1].astype(np.uint8)
                        ).to(device=device, dtype=torch.uint8)
                    )

        # Pre-process the actions
        for i in range(len(trajectories["actions"])):
            trajectories["actions"][i] = torch.Tensor(trajectories["actions"][i]).to(
                device=device
            )
        print(
            "Obs/action pre-processing is done, start to pre-compute the slice indices..."
        )

        # Pre-compute all possible (traj_idx, start, end) tuples, this is very specific to Diffusion Policy
        if (
            "delta_pos" in args.control_mode
            or args.control_mode == "base_pd_joint_vel_arm_pd_joint_vel"
        ):
            print(
                "Detected a delta controller type, padding with a zero action to ensure the arm stays still after solving tasks."
            )
            self.pad_action_arm = torch.zeros(
                (trajectories["actions"][0].shape[1] - 1,), device=device
            )
            # to make the arm stay still, we pad the action with 0 in 'delta_pos' control mode
            # gripper action needs to be copied from the last action
        else:
            # NOTE for absolute joint pos control probably should pad with the final joint position action.
            raise NotImplementedError(f"Control Mode {args.control_mode} not supported")
        self.obs_horizon, self.pred_horizon = obs_horizon, pred_horizon = (
            args.obs_horizon,
            args.pred_horizon,
        )
        self.slices = []
        num_traj = len(trajectories["actions"])
        total_transitions = 0
        for traj_idx in range(num_traj):
            L = trajectories["actions"][traj_idx].shape[0]
            assert trajectories["observations"][traj_idx]["state"].shape[0] == L + 1
            total_transitions += L

            # |o|o|                             observations: 2
            # | |a|a|a|a|a|a|a|a|               actions executed: 8
            # |p|p|p|p|p|p|p|p|p|p|p|p|p|p|p|p| actions predicted: 16
            pad_before = obs_horizon - 1
            # Pad before the trajectory, so the first action of an episode is in "actions executed"
            # obs_horizon - 1 is the number of "not used actions"
            pad_after = pred_horizon - obs_horizon
            # Pad after the trajectory, so all the observations are utilized in training
            # Note that in the original code, pad_after = act_horizon - 1, but I think this is not the best choice
            self.slices += [
                (traj_idx, start, start + pred_horizon)
                for start in range(-pad_before, L - pred_horizon + pad_after)
            ]  # slice indices follow convention [start, end)

        print(
            f"Total transitions: {total_transitions}, Total obs sequences: {len(self.slices)}"
        )
        print("=========================================")
        print("Trajectories keys:", trajectories.keys())
        print("Trajectories observations keys:", trajectories["observations"][0].keys())
        self.trajectories = trajectories

    def __getitem__(self, index):
        traj_idx, start, end = self.slices[index]
        L, act_dim = self.trajectories["actions"][traj_idx].shape

        obs_traj = self.trajectories["observations"][traj_idx]
        obs_seq = {}
        for k, v in obs_traj.items():
            obs_seq[k] = v[
                max(0, start) : start + self.obs_horizon
            ]  # start+self.obs_horizon is at least 1
            if start < 0:  # pad before the trajectory
                pad_obs_seq = torch.stack([obs_seq[k][0]] * abs(start), dim=0)
                obs_seq[k] = torch.cat((pad_obs_seq, obs_seq[k]), dim=0)
            # don't need to pad obs after the trajectory, see the above char drawing

        act_seq = self.trajectories["actions"][traj_idx][max(0, start) : end]
        if start < 0:  # pad before the trajectory
            act_seq = torch.cat([act_seq[0].repeat(-start, 1), act_seq], dim=0)
        if end > L:  # pad after the trajectory
            gripper_action = act_seq[-1, -1]  # assume gripper is with pos controller
            pad_action = torch.cat((self.pad_action_arm, gripper_action[None]), dim=0)
            act_seq = torch.cat([act_seq, pad_action.repeat(end - L, 1)], dim=0)
            # making the robot (arm and gripper) stay still
        assert (
            obs_seq["state"].shape[0] == self.obs_horizon
            and act_seq.shape[0] == self.pred_horizon
        )
        # Note: Keep data on CPU, will be moved to device in training loop to avoid memory leaks
        return {
            "observations": obs_seq,
            "actions": act_seq,
        }

    def __len__(self):
        return len(self.slices)


class PerfectKeypointEncoder(nn.Module):
    def __init__(self, num_objects=3, use_pca=True, noise_std=0.0, virtual_anchor=False, max_pixels=128*128):
        super().__init__()
        self.num_objects = num_objects
        # Kept for backward compatibility with configs, but PCA is intentionally disabled.
        self.use_pca = False
        self.noise_std = noise_std
        self.virtual_anchor = virtual_anchor
        
        # Node-only representation (no relational edges, no PCA orientation).
        # Standard node: [cx, cy, vis]
        # Virtual anchor node: [vis]
        raw_node_dim = 1
        
        if self.virtual_anchor:
            self.node_feat_dim = raw_node_dim
        else:
            self.node_feat_dim = 2 + raw_node_dim

        node_dim = num_objects * self.node_feat_dim
        self.output_dim = node_dim
        
        # Coordinate grids for PCA calculation (built once to save speed)
        # Assuming 128x128 images. Adjust if needed.
        y_grid, x_grid = torch.meshgrid(
            torch.arange(128), torch.arange(128), indexing='ij'
        )
        # Normalize to [-1, 1] range immediately
        self.register_buffer('pos_x', (x_grid.float() / 64.0) - 1.0)
        self.register_buffer('pos_y', (y_grid.float() / 64.0) - 1.0)

    def forward(self, masks, eval_mode=False):
        """
        masks: (B, Num_Objects, H, W)
        Returns: (B, Output_Dim)
        """
        B, N, H, W = masks.shape
        
        # --- 1. Extract Nodes (Vectorized) ---
        
        # 1. Visibility Check
        mask_sum = masks.sum(dim=(-1, -2)) # (B, N)
        vis_mask = mask_sum >= 5 # (B, N)
        
        # Avoid division by zero
        mask_sum_safe = mask_sum + 1e-6
        weights = masks / mask_sum_safe.unsqueeze(-1).unsqueeze(-1) # (B, N, H, W)
        
        # 2. Centroid (Mean)
        # pos_x, pos_y: (H, W) -> (1, 1, H, W)
        pos_x_expanded = self.pos_x.unsqueeze(0).unsqueeze(0)
        pos_y_expanded = self.pos_y.unsqueeze(0).unsqueeze(0)
        
        c_x = (pos_x_expanded * weights).sum(dim=(-1, -2)) # (B, N)
        c_y = (pos_y_expanded * weights).sum(dim=(-1, -2)) # (B, N)
        
        # Apply visibility mask
        vis_float = vis_mask.float()
        c_x = c_x * vis_float
        c_y = c_y * vis_float

        # Stack nodes: (B, N, 3) -> [c_x, c_y, vis]
        nodes = torch.stack([c_x, c_y, vis_float], dim=-1)

        if self.training and self.noise_std > 0.0 and not eval_mode:
            # Add noise only to coordinates (not visibility).
            noise = torch.randn_like(nodes[:, :, :2]) * self.noise_std
            nodes[:, :, :2] = nodes[:, :, :2] + noise

        if self.virtual_anchor:
            # Keep only [vis]
            nodes_out = nodes[:, :, 2:]
        else:
            nodes_out = nodes

        # Node-only output: no relational features.
        return nodes_out.reshape(B, -1)

class PerfectKeypointBackbone(nn.Module):
    def __init__(self, pk_type="per_id", use_pca=True, noise_std=0.0, virtual_anchor=False):
        super().__init__()
        self.pk_type = pk_type
        
        if pk_type == "per_id":
            # Target IDs: 10-13 (Gripper parts), 18 (CubeA), 19 (CubeB)
            self.target_ids = [10, 11, 12, 13, 18, 19, 20]
            num_objects = 7
        elif pk_type == "grouped_gripper":
            # Target IDs: [10,11,12,13] (Gripper), 18 (CubeA), 19 (CubeB)
            # We will handle the grouping in forward
            self.target_ids = ["gripper", 18, 19, 20]
            num_objects = 4
        else:
            raise ValueError(f"Unknown pk_type: {pk_type}")
            
        self.encoder = PerfectKeypointEncoder(num_objects=num_objects, use_pca=use_pca, noise_std=noise_std, virtual_anchor=virtual_anchor)
        self.out_dim = self.encoder.output_dim

    def forward(self, x, eval_mode=False, return_features=False, return_heatmaps=False):
        # x: (B, C, H, W)
        # Assume segmentation is the last channel
        seg = x[:, -1, :, :] # (B, H, W)
        
        masks = []
        if self.pk_type == "per_id":
            for tid in self.target_ids:
                masks.append((seg == tid).float())
        elif self.pk_type == "grouped_gripper":
            # Gripper (IDs 10-13)
            gripper_mask = ((seg >= 10) & (seg <= 13)).float()
            masks.append(gripper_mask)
            # Cube A
            masks.append((seg == 18).float())
            # Cube B
            masks.append((seg == 19).float())
            # Additional tracked object
            masks.append((seg == 20).float())

        masks = torch.stack(masks, dim=1) # (B, N, H, W)
        return self.encoder(masks, eval_mode=eval_mode)


class Agent(nn.Module):
    def __init__(self, env: VectorEnv, args: Args):
        super().__init__()
        self.obs_horizon = args.obs_horizon
        self.act_horizon = args.act_horizon
        self.pred_horizon = args.pred_horizon
        assert (
            len(env.single_observation_space["state"].shape) == 2
        )  # (obs_horizon, obs_dim)
        assert len(env.single_action_space.shape) == 1  # (act_dim, )
        # Note: Action space bounds depend on control mode:
        # - Joint control (pd_joint_delta_pos): typically [-1, 1] (normalized joint positions)
        # - End-effector control (pd_ee_delta_pos): typically [-0.1, 0.1] (meters for position deltas)
        # The diffusion model clips outputs to [-1,1], so actions should be normalized accordingly
        # For end-effector control, the environment should handle the scaling from [-1,1] to actual deltas
        self.act_dim = env.single_action_space.shape[0]
        # FlattenUnifiedObservationWrapper drops qvel by key when include_velocity is False; state dim matches the dataset.
        obs_state_dim = env.single_observation_space["state"].shape[1]

        total_visual_channels = 0
        self.include_rgb = "rgb" in env.single_observation_space.keys()
        self.include_depth = "depth" in env.single_observation_space.keys()
        self.include_segmentation = (
            "segmentation" in env.single_observation_space.keys()
        )
        self.include_goal = args.goal_conditioning
        self.num_cameras = args.num_cameras
        self.binary_segmentation = args.binary_segmentation
        self.mask_rgb = args.mask_rgb
        
        if args.seg_model_path is not None:
            print(f"Loading segmentation model from {args.seg_model_path}")
            n_classes = 1 if args.binary_segmentation else args.seg_num_classes
            self.seg_model = SimpleUNet(n_channels=3, n_classes=n_classes)
            # Load to CPU first, will be moved to device with the agent
            self.seg_model.load_state_dict(torch.load(args.seg_model_path, map_location="cpu"))
            self.seg_model.eval()

        print(
            f"Include RGB: {self.include_rgb}, Include Depth: {self.include_depth}, Include Segmentation: {self.include_segmentation}, Include Goal: {self.include_goal}"
        )
        if self.include_rgb:
            total_visual_channels += env.single_observation_space["rgb"].shape[-1]
        if self.include_depth:
            total_visual_channels += env.single_observation_space["depth"].shape[-1]
        if self.include_segmentation:
            if not args.use_mask_loss and args.warmup_iters == 0:
                total_visual_channels += env.single_observation_space["segmentation"].shape[
                    -1
                ]
            else:
                pass # ! We don't need it because we are using it for the loss
        if self.include_goal:
            total_visual_channels += env.single_observation_space[
                "rgb" if not self.include_segmentation else "segmentation"
            ].shape[-1]
        if args.vision_model == "perfect_keypoint":
            if args.pk_type == "per_id":
                num_objects = 7 # 10, 11, 12, 13, 18, 19, 20
            elif args.pk_type == "grouped_gripper":
                num_objects = 4 # Gripper, CubeA, CubeB, ID20
            else:
                raise ValueError(f"Unknown pk_type: {args.pk_type}")
            
            # Node-only perfect keypoints: no PCA and no edge terms.
            raw_node_dim = 1
            if args.pk_virtual_anchor:
                node_feat_dim = raw_node_dim
            else:
                node_feat_dim = 2 + raw_node_dim
                
            node_dim = num_objects * node_feat_dim
            visual_feature_dim = node_dim
            print(f"DEBUG: PerfectKeypoint (node-only) - num_objects={num_objects}, virtual_anchor={args.pk_virtual_anchor}, visual_feature_dim={visual_feature_dim}")
        elif args.fusion_mode == "late":
            visual_feature_dim = 256 // args.num_cameras
        else:
            visual_feature_dim = 256
        # Calculate how many cameras based on RGB channels (ManiSkill standard)
        # If no RGB, check other modalities
        channels_per_cam = 0
        if self.include_rgb:
            channels_per_cam += 3
        if self.include_depth:
            channels_per_cam += 1
        if self.include_segmentation:
            if not args.use_mask_loss and args.warmup_iters == 0:
                channels_per_cam += 1 # Assuming binary/single-channel mask
        # 2. CALCULATE BACKBONE INPUT
        if args.fusion_mode == "late":
            # Shared backbone sees ONE camera at a time
            backbone_in = channels_per_cam 
        else:
            # Backbone sees ALL cameras at once
            backbone_in = channels_per_cam * args.num_cameras
        if args.use_mask_loss:
            self.use_mask_loss_weight = args.mask_loss_weight if hasattr(args, "mask_loss_weight") else 1.0
            print("Mask loss weight:", self.use_mask_loss_weight)
            if "dice" in args.mask_loss:
                self.mask_loss_fn = SoftDiceLoss()
            elif "kp" in args.mask_loss and not "group" in args.mask_loss:
                self.mask_loss_fn = KeypointRegularizationLoss()
            elif "group" in args.mask_loss:
                self.mask_loss_fn = GroupedKeypointRegularizationLoss()
                self.kp_id_mapping = {}
                current_kp_idx = 0
                for obj_id, num_kps in zip(args.kp_object_ids, args.kp_per_object):
                    self.kp_id_mapping[obj_id] = list(range(current_kp_idx, current_kp_idx + num_kps))
                    current_kp_idx += num_kps
                print("Keypoint ID Mapping:", self.kp_id_mapping)
            elif "temp" in args.mask_loss:
                self.mask_loss_fn = SpatioTemporalRigidityLoss(num_cameras=args.num_cameras, horizon=args.obs_horizon)
                self.kp_id_mapping = {}
                current_kp_idx = 0
                for obj_id, num_kps in zip(args.kp_object_ids, args.kp_per_object):
                    self.kp_id_mapping[obj_id] = list(range(current_kp_idx, current_kp_idx + num_kps))
                    current_kp_idx += num_kps
                print("Keypoint ID Mapping:", self.kp_id_mapping) 
            
        # --- New Modular Split Backbone Architecture ---
        feature_dim = 512 # Fallback
        use_split_wrapper = True

        if args.vision_model == "perfect_keypoint":
            # Perfect keypoints are already compact features and do not produce CNN feature maps
            # for CameraPostAdapter, so we use the vector-backbone path in the split wrapper.
            self.backbone = StandalonePerfectKeypointBackbone(
                pk_type=args.pk_type,
                use_pca=args.pk_use_pca,
                noise_std=args.pk_noise_std,
                virtual_anchor=args.pk_virtual_anchor,
            )
            self.visual_encoder = MultiViewWrapperAdvSplit(
                backbone=self.backbone,
                post_adapter=None,
                fusion_mode="late",
                num_cameras=args.num_cameras,
                separate_weights=args.separate_camera_weights,
                fuse_cameras_strategy=args.fuse_cameras_strategy,
            )
            use_split_wrapper = False
        
        elif "lerobot" in args.vision_model:
            self.backbone = LeRobotResNetBackbone(
                in_channels=backbone_in,
                backbone=args.vision_model.split("_")[-1],
                pretrained=args.pretrained_encoder,
                crop_shape=(96, 96) if args.random_crop else None,
                pretrain_model=args.pretrain_model,
                freeze_backbone=args.freeze_backbone,
                use_group_norm=(args.pretrain_model != "r3m" and args.pretrained_vision_encoder_path)
            )
            feature_dim = self.backbone.feature_map_channels
            
        elif "dino" in args.vision_model:
            self.backbone = DinoBackbone(
                in_channels=backbone_in,
                model_version="v2" if "v2" in args.vision_model else "v3",
                size="small" if "s" in args.vision_model else "base",
                patch_size=14,
                normalize_input=False,
                upsample_first=args.vit_upsample_first,
            )
            feature_dim = self.backbone.dino_dim
            if args.gradient_checkpointing and hasattr(self.backbone.backbone, 'gradient_checkpointing_enable'):
                print("Enabling gradient checkpointing for DINO backbone")
                self.backbone.backbone.gradient_checkpointing_enable()
            if not args.use_lora:
                for param in self.backbone.parameters():
                    param.requires_grad = False
                self.backbone.eval()
            args.pretrained_encoder = True
            
        elif "vc1" in args.vision_model:
            self.backbone = VC1Backbone(
                in_channels=backbone_in,
                model_version="vc1_vitl" if "large" in args.vision_model else "vc1_vitb",
                patch_size=16,
                normalize_input=False,
                upsample_first=args.vit_upsample_first,
            )
            feature_dim = self.backbone.vc1_dim
            if args.gradient_checkpointing and hasattr(self.backbone.backbone, 'set_grad_checkpointing'):
                print("Enabling gradient checkpointing for VC-1 backbone")
                self.backbone.backbone.set_grad_checkpointing(True)
            if not args.use_lora:
                for param in self.backbone.parameters():
                    param.requires_grad = False
                self.backbone.eval()
            args.pretrained_encoder = True
        
        else:
            raise NotImplementedError(f"Vision model {args.vision_model} not supported in the new split architecture")

        if use_split_wrapper:
            # Create one Post Adapter to be used by the multiview wrapper
            post_adapter = CameraPostAdapter(
                feature_dim=feature_dim,
                out_dim=visual_feature_dim,  # e.g., 128 per camera
                use_spatial_softmax=args.use_spatial_softmax,
                spatial_softmax_strategy=args.spatial_softmax_strategy,
                spatial_softmax_num_keypoints=(visual_feature_dim // 2) if not args.num_keypoints else args.num_keypoints,
                temperature=args.temperature,
                target_map_size=(32, 32),
                use_post_adapter=args.use_post_adapter,
                use_transformer=args.use_transformer,
                last_act=args.post_adapter_last_act,
                use_layer_norm=args.post_adapter_layer_norm,
            )

            # The new combined wrapper
            self.visual_encoder = MultiViewWrapperAdvSplit(
                backbone=self.backbone,
                post_adapter=post_adapter,
                fusion_mode=args.fusion_mode,
                num_cameras=args.num_cameras,
                separate_weights=args.separate_camera_weights,
                fuse_cameras_strategy=args.fuse_cameras_strategy,
            )
        elif args.vision_model == "perfect_keypoint":
            feature_dim = self.backbone.out_dim

        if args.pretrained_vision_encoder_path is not None and not args.load_policy:
             if args.vision_model == "perfect_keypoint":
                 print("Skipping pretrained vision encoder loading for perfect_keypoint backbone (no compatible state dict path expected).")
             else:
                 print(f"Loading vision encoder weights from {args.pretrained_vision_encoder_path}")
             state_dict = torch.load(args.pretrained_vision_encoder_path, map_location="cpu", weights_only=False)
             
             # Handle if the checkpoint is the whole agent or just the encoder
             loaded_sd = state_dict
             state_dict = None
             
             if "visual_encoder" in loaded_sd:
                 state_dict = loaded_sd["visual_encoder"]
             elif "ema_agent" in loaded_sd:
                 print("Found 'ema_agent' in checkpoint, extracting visual encoder from it.")
                 full_agent_sd = loaded_sd["ema_agent"]
                 state_dict = {}
                 prefix = "visual_encoder."
                 for k, v in full_agent_sd.items():
                     if k.startswith(prefix):
                         state_dict[k[len(prefix):]] = v
             elif "agent" in loaded_sd:
                 print("Found 'agent' in checkpoint, extracting visual encoder from it.")
                 full_agent_sd = loaded_sd["agent"]
                 state_dict = {}
                 prefix = "visual_encoder."
                 for k, v in full_agent_sd.items():
                     if k.startswith(prefix):
                         state_dict[k[len(prefix):]] = v
             elif "state_dict" in loaded_sd or "state_dicts" in loaded_sd:
                 # Handle MaskImagePretrainingPolicy or other LightningModules or Robomimic ckpts
                 print("Found 'state_dict' or 'state_dicts' in checkpoint. Checking for 'obs_encoder' keys.")
                 
                 full_sd = None
                 if "state_dict" in loaded_sd:
                     full_sd = loaded_sd["state_dict"]
                 elif "state_dicts" in loaded_sd:
                     sd = loaded_sd["state_dicts"]
                     if "model" in sd:
                         full_sd = sd["model"]
                     elif "agent" in sd:
                         full_sd = sd["agent"]

                 if full_sd is not None:
                    obs_encoder_keys = [k for k in full_sd.keys() if k.startswith("obs_encoder.")]
                 else:
                    obs_encoder_keys = []
                 
                 if len(obs_encoder_keys) > 0:
                     print(f"Found {len(obs_encoder_keys)} keys for obs_encoder. Attempting to adapt to MultiViewWrapper.")
                     print(f"DEBUG: First 5 obs_encoder_keys: {obs_encoder_keys[:5]}")
                     state_dict = {}
                     
                     # Check target structure (CNN vs Backbone, Named vs Sequential)
                     if hasattr(self.visual_encoder, "backbone"):
                         ref_backbone = self.visual_encoder.backbone
                         num_target_backbones = 1
                     else:
                         ref_backbone = self.visual_encoder.backbones[0]  # legacy fallback
                         num_target_backbones = len(self.visual_encoder.backbones)
                     target_attr = "cnn" if hasattr(ref_backbone, "cnn") else "backbone"
                     target_module = getattr(ref_backbone, target_attr)
                     is_sequential = isinstance(target_module, torch.nn.Sequential)
                     print(f"Target Module: {target_attr}, Is Sequential: {is_sequential}")
                     
                     # Mapping for Sequential (ResNet18 standard structure)
                     # 0: conv1, 1: bn1, 2: relu, 3: maxpool, 4: layer1, 5: layer2, 6: layer3, 7: layer4
                    

                     has_shared = any("share_rgb_model" in k for k in obs_encoder_keys)
                     
                     if has_shared:
                         print("Detected shared RGB model.")
                         
                         for k in obs_encoder_keys:
                             if "share_rgb_model.model" in k:
                                 # suffix: .conv1.weight or .layer1.0.conv1.weight
                                 suffix = k.split("share_rgb_model.model.")[1]
                                 
                                 # Rename if sequential and simple structure mismatch (basic adaptation)
                                 # (This part was mostly relevant when we assumed a specific prefix)
                                 
                                 # Fix for target_attr being used in prefix_dst previously:
                                 # validation: if target uses 'cnn' and source keys don't have it, we might need to prepend or replace
                                 
                                 # For shared model, it usually wraps the model directly or via .model
                                 # We apply appropriately based on backbone structure
                                 if hasattr(self.visual_encoder, "backbone"):
                                     state_dict[f"backbone.{target_attr}.{suffix}"] = full_sd[k]
                                 else:
                                     for i in range(num_target_backbones):
                                         state_dict[f"backbones.{i}.{target_attr}.{suffix}"] = full_sd[k]
                     else:
                         import re
                         cam_names = set()
                         for k in obs_encoder_keys:
                             if "key_model_map" in k:
                                 # Regex to capture the camera name between key_model_map and the next dot
                                 # k is like: obs_encoder.key_model_map.agentview_image.backbone.0.weight
                                 match = re.search(r"key_model_map\.([^\.]+)\.", k)
                                 if match:
                                     cam_names.add(match.group(1))
                         
                         sorted_cams = sorted(list(cam_names))
                         print(f"Detected separate models for cameras: {sorted_cams}")
                         
                         for i, cam_name in enumerate(sorted_cams):
                            if not hasattr(self.visual_encoder, "backbones") and hasattr(self.visual_encoder, "backbone"):
                                prefix_dst_root = f"backbone."
                            else:
                                if i >= len(self.visual_encoder.backbones):
                                    break
                                prefix_dst_root = f"backbones.{i}."
                            
                            prefix_src = f"obs_encoder.key_model_map.{cam_name}."
                            
                            for k in obs_encoder_keys:
                                if k.startswith(prefix_src):
                                    suffix = k[len(prefix_src):] # e.g. "backbone.0.weight"
                                    
                                    # Adapt 'backbone' vs 'cnn' container names
                                    # Checkpoint might use 'backbone', 'cnn', 'model', or nothing (direct keys)
                                    
                                    # Identify source container if present
                                    src_container = None
                                    rest_of_suffix = suffix
                                    if "." in suffix:
                                        parts = suffix.split(".")
                                        possible_container = parts[0]
                                        if possible_container in ["backbone", "cnn", "model"]:
                                            src_container = possible_container
                                            rest_of_suffix = ".".join(parts[1:])
                                    
                                    # Construct new key
                                    if src_container:
                                        # If source has a container, we map it to target_attr
                                        # e.g. backbone.0.weight -> cnn.0.weight (if target is cnn)
                                        # e.g. backbone.0.weight -> backbone.0.weight (if target is backbone)
                                        new_key = f"{prefix_dst_root}{target_attr}.{rest_of_suffix}"
                                    else:
                                        # If source has no container (direct keys), OR it's a non-backbone key like 'pool' or 'out'
                                        # We need to distinguish between keys that go into the backbone (cnn) and keys that go into the top-level module (pool, out)
                                        
                                        # Heuristic: if suffix starts with 'pool' or 'out' or 'fc', it's top-level
                                        if suffix.startswith("pool.") or suffix.startswith("out.") or suffix.startswith("fc.") or suffix.startswith("nets."):
                                             new_key = f"{prefix_dst_root}{suffix}"
                                        else:
                                             # It probably belongs to the backbone/cnn structure
                                             new_key = f"{prefix_dst_root}{target_attr}.{suffix}"
                                    
                                    # Special handling for Sequential renaming if needed
                                    # (e.g. named layers to indices)
                                    # But first, let's verify if we need to rename numeric indices.
                                    # Typically LeRobot vs MediumResNet share layer names (layer1, layer2)
                                    # or indices (0, 4, 5).
                                     
                                    state_dict[new_key] = full_sd[k]
                 else:
                     # No adaptation
                     print("No obs_encoder keys found.")
                     state_dict = full_sd if full_sd is not None else loaded_sd
             else:
                 # Assume it's a raw dict of the encoder or backbone
                 state_dict = loaded_sd

             # --- SAFETY CHECK: Filter out shape mismatches ---
             # This handles cases where:
             # 1. Pretraining crop size (e.g. 96->3x3 grid) != Current input size (e.g. 128->4x4 grid) -> pos_grid mismatch
             # 2. Pretraining output dim (e.g. 256) != Current output dim (e.g. 128 for late fusion) -> out.weight/bias mismatch
             model_sd = self.visual_encoder.state_dict()
             keys_to_remove = []
             for k, v in state_dict.items():
                 if k in model_sd:
                     if v.shape != model_sd[k].shape:
                         print(f"Shape mismatch for {k}: Checkpoint {v.shape} != Model {model_sd[k].shape}. Skipping.")
                         keys_to_remove.append(k)
             
             for k in keys_to_remove:
                 del state_dict[k]
             # -------------------------------------------------
             
             # Attempt to load
             missing, unexpected = self.visual_encoder.load_state_dict(state_dict, strict=False)
             print(f"Direct load: Missing: {len(missing)}, Unexpected: {len(unexpected)}")
             
             if len(missing) > 0:
                 print(f"Missing keys sample: {missing[:5]}")
                 print(f"Unexpected keys sample: {unexpected[:5]}")
                 
                 # Heuristic: Check if we are loading a raw backbone (e.g. ResNet) into the MultiViewWrapper
                 # MultiViewWrapper typically has 'backbones.0.', 'backbones.1.' etc.
                 # Raw backbone has 'conv1', 'layer1', etc.
                 
                 is_raw_backbone = any(k.startswith("conv1") or k.startswith("layer1") for k in state_dict.keys())
                 if is_raw_backbone:
                     print("Detected raw backbone weights. Attempting to adapt to MultiViewWrapper...")
                     new_state_dict = {}
                     
                     if hasattr(self.visual_encoder, "backbone"):
                         for k, v in state_dict.items():
                             if "fc." in k: 
                                 continue
                             new_state_dict["backbone." + k] = v
                     elif hasattr(self.visual_encoder, "backbones"):
                         # If separate weights, we duplicate the weights for each camera backbone
                         # If shared weights, there is typically only backbones[0] or similar
                         num_backbones = len(self.visual_encoder.backbones)
                         print(f"Adapting weights for {num_backbones} backbones.")
                         
                         for i in range(num_backbones):
                             prefix = f"backbones.{i}."
                             for k, v in state_dict.items():
                                 # Skip fc layer if it exists in raw backbone but not in our encoder (e.g. removed for spatial softmax)
                                 if "fc." in k: 
                                     continue
                                 new_state_dict[prefix + k] = v
                             
                     missing_new, unexpected_new = self.visual_encoder.load_state_dict(new_state_dict, strict=False)
                     print(f"Adapted load: Missing: {len(missing_new)}, Unexpected: {len(unexpected_new)}")
                
                 else:
                     print("Could not adapt keys automatically.")
             elif len(unexpected) > 0:
                print("Unexpected keys found. This may indicate a mismatch in architecture or that the checkpoint contains extra keys.")
                print(f"Unexpected keys sample: {unexpected[:5]}")
        
        # Freeze adapters if requested
        if args.pretrained_vision_encoder_path is not None and args.freeze_adapters:
            print(
                f"Freezing adapter parameters per should_freeze_adapter_param "
                f"(spatial_softmax_strategy={args.spatial_softmax_strategy!r})..."
            )
            if hasattr(self.visual_encoder, "post_adapters"):
                total_frozen = 0
                frozen_layers_sample = []
                for adapter_idx, adapter in enumerate(self.visual_encoder.post_adapters):
                    for name, param in adapter.named_parameters():
                        if should_freeze_adapter_param(name, args.spatial_softmax_strategy):
                            param.requires_grad = False
                            total_frozen += param.numel()
                            if len(frozen_layers_sample) < 5:
                                frozen_layers_sample.append(f"{name} {param.shape}")
                    print(f"Adapter {adapter_idx}: freeze policy applied")
                
                print(f"\nTotal frozen parameters: {total_frozen:,}")
                print(f"Sample of frozen layers:")
                for layer in frozen_layers_sample:
                    print(f"  - {layer}")
        
        """if args.freeze_backbone:
            def freeze(bb):
                if hasattr(bb, "cnn"):
                    for i in [0, 1, 4]:
                        for param in bb.cnn[i].parameters():
                            param.requires_grad = False
            if hasattr(self.visual_encoder, "backbone"):
                freeze(self.visual_encoder.backbone)
            elif hasattr(self.visual_encoder, "backbones"):
                for backbone in self.visual_encoder.backbones:
                    freeze(backbone)
        """
        if args.use_mask_loss:
            decoder_in_channels = self.visual_encoder.feature_map_channels
            if "resnet18" in args.vision_model:
                if "fast_accurate" not in args.vision_model:
                    self.mask_decoder = MaskDecoder(in_channels=decoder_in_channels, out_channels=2)
                else:
                    self.mask_decoder = MaskDecoder(in_channels=64, out_channels=2)
            else:
                self.mask_decoder = MaskDecoder(in_channels=128, out_channels=2)
            assert "segmentation" in args.obs_mode
        
        cond_visual_dim = visual_feature_dim if args.fusion_mode == "early" else visual_feature_dim * args.num_cameras
        
        # DEBUG
        print("Velocity included in state:", args.include_velocity)
        print(f"DEBUG Agent.__init__: obs_state_dim={obs_state_dim}")
        print(f"DEBUG Agent.__init__: visual_feature_dim={visual_feature_dim}")
        print(f"DEBUG Agent.__init__: cond_visual_dim={cond_visual_dim}")
        
        global_cond_dim_calc = self.obs_horizon * (cond_visual_dim + obs_state_dim)
        print(f"DEBUG Agent.__init__: global_cond_dim={global_cond_dim_calc}")

        # Setup SpatioTemporalRigidityLoss (for warmup/auxiliary)
        self.id_to_kp_group = {}
        current_idx = 0
        for i, count in enumerate(args.kp_per_object):
             oid = args.kp_object_ids[i]
             indices = list(range(current_idx, current_idx + count))
             self.id_to_kp_group[oid] = indices
             current_idx += count

        self.rigidity_loss_fn = GAPLoss(
            num_cameras=args.num_cameras,
            horizon=args.obs_horizon,
            use_rigid_loss=False
            #sep_threshold=0.1
        )
        

        if args.num_keypoints < sum(args.kp_per_object):
            print("Warning, ghost loss is buggy")

        self.noise_pred_net = ConditionalUnet1D(
            input_dim=self.act_dim,  # act_horizon is not used (U-Net doesn't care)
            global_cond_dim=global_cond_dim_calc,
            diffusion_step_embed_dim=args.diffusion_step_embed_dim,
            down_dims=args.unet_dims,
            n_groups=args.n_groups,
        )
        self.num_diffusion_iters = args.num_diffusion_steps
        if args.diffusion_scheduler == "DDPM":
            self.noise_scheduler = DDPMScheduler(
                num_train_timesteps=self.num_diffusion_iters,
                beta_schedule="squaredcos_cap_v2",  # has big impact on performance, try not to change
                clip_sample=True,  # clip output to [-1,1] to improve stability
                prediction_type="epsilon",  # predict noise (instead of denoised action)
            )
        elif args.diffusion_scheduler == "DDIM":
            self.noise_scheduler = DDIMScheduler(
                num_train_timesteps=100,
                beta_schedule="squaredcos_cap_v2",  # has big impact on performance, try not to change
                clip_sample=True,  # clip output to [-1,1] to improve stability
                prediction_type="epsilon",  # predict noise (instead of denoised action)
            )
            self.noise_scheduler.set_timesteps(self.num_diffusion_iters)
        else:
            raise ValueError(f"Invalid diffusion scheduler: {args.diffusion_scheduler}")

        if args.load_policy and args.pretrained_vision_encoder_path is not None:
             print(f"Loading FULL POLICY weights from {args.pretrained_vision_encoder_path}")
             state_dict = torch.load(args.pretrained_vision_encoder_path, map_location="cpu")
             
             if "ema_agent" in state_dict:
                 print("Loading from 'ema_agent' key.")
                 state_dict = state_dict["ema_agent"]
             elif "agent" in state_dict:
                 print("Loading from 'agent' key.")
                 state_dict = state_dict["agent"]
             else:
                 print("Warning: Assuming file contains raw state dict of the agent.")
                 
             missing, unexpected = self.load_state_dict(state_dict, strict=False)
             print(f"Policy Load Results - Missing: {len(missing)}, Unexpected: {len(unexpected)}")
             if len(missing) > 0:
                 print(f"Missing keys: {missing[:5]}")
             if len(unexpected) > 0:
                 print(f"Unexpected keys: {unexpected[:5]}")
    def train(self, mode=True):
        """Override train to ensure frozen backbones and adapters stay frozen."""
        super().train(mode)
        if hasattr(self, "visual_encoder") and args.freeze_backbone and (args.vision_model not in ["perfect_keypoint"]):
            print("Setting backbones to eval mode due to freeze_backbone=True")
            if hasattr(self.visual_encoder, "backbone"):
                self.visual_encoder.backbone.freeze_backbone_func()
            elif hasattr(self.visual_encoder, "backbones"):
                for backbone in self.visual_encoder.backbones:
                    backbone.freeze_backbone_func()
        
        # Ensure frozen adapter layers stay frozen
        if hasattr(self, "visual_encoder") and args.pretrained_vision_encoder_path is not None and args.freeze_adapters:
            if hasattr(self.visual_encoder, "post_adapters"):
                print("Ensuring adapter layers remain frozen...")
                for adapter in self.visual_encoder.post_adapters:
                    for name, param in adapter.named_parameters():
                        if should_freeze_adapter_param(name, args.spatial_softmax_strategy):
                            param.requires_grad = False
        
        return self
    def encode_obs(self, obs_seq, eval_mode):
        img_seq = []
        modalities = []
        B = obs_seq["state"].shape[0]
        num_cams = args.num_cameras
        if self.include_rgb:
            rgb = obs_seq["rgb"].float() # (B, T*C*3, H, W)
    
            rgb = rgb.reshape(B, args.obs_horizon, num_cams, 3, 128, 128)
            
            # 2. Resolution Processing for Foundation Models
            # CRITICAL: DINO uses 126x126, VC1 uses 128x128 - NO upscaling to 224x224!
            if "dino" in args.vision_model:
                # DINO ViT Resolution Fix: 126x126 (divisible by patch_size=14)
                # Prevents 10x memory inflation from upscaling to 224x224
                
                if "v2" in args.vision_model:
                    rgb_flat = rgb.reshape(-1, 3, 128, 128)
                    rgb_resized = F.interpolate(
                        rgb_flat, 
                        size=(126, 126), 
                        mode='bicubic', 
                        align_corners=False
                    )
                else:
                    rgb_resized = rgb
                
                # DINOv2 expects ImageNet normalization
                rgb_01 = rgb_resized / 255.0
                if args.vit_normalization == "imagenet":
                    mean = torch.tensor([0.485, 0.456, 0.406], device=rgb.device).view(1, 3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225], device=rgb.device).view(1, 3, 1, 1)
                else:
                    mean = torch.tensor([0.5, 0.5, 0.5], device=rgb.device).view(1, 3, 1, 1)
                    std = torch.tensor([0.5, 0.5, 0.5], device=rgb.device).view(1, 3, 1, 1)
                rgb_final = (rgb_01 - mean) / std
                # Restore original sequence dimensions
                if "v2" in args.vision_model:
                    rgb_final = rgb_final.view(B, args.obs_horizon, num_cams, 3, 126, 126)
            elif "vc1" in args.vision_model:
                # VC1: Keep native 128x128 (128/16 = 8x8 patch grid) - NO RESIZING
                rgb_01 = rgb / 255.0
                if args.vit_normalization == "imagenet":
                    mean = torch.tensor([0.485, 0.456, 0.406], device=rgb.device).view(1, 3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225], device=rgb.device).view(1, 3, 1, 1)
                else:
                    mean = torch.tensor([0.5, 0.5, 0.5], device=rgb.device).view(1, 3, 1, 1)
                    std = torch.tensor([0.5, 0.5, 0.5], device=rgb.device).view(1, 3, 1, 1)
                rgb_final = (rgb_01 - mean) / std
                
            elif args.pretrain_model == "r3m":
                # R3M: Keep native 128x128 with no normalization
                rgb_final = rgb / 255.0
                mean = torch.tensor([0.485, 0.456, 0.406], device=rgb.device).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=rgb.device).view(1, 3, 1, 1)
                rgb_final = (rgb_final - mean) / std
            else:
                # No pretrained model: just normalize
                rgb_final = rgb / 255.0
            modalities.append(rgb_final)        
        if self.include_depth:
            depth = obs_seq["depth"].float() / 1024.0  # (B, obs_horizon, 1*k, H, W)
            depth = depth.view(B, self.obs_horizon, args.num_cameras, 1, 128, 128)
            modalities.append(depth)
        if self.include_segmentation:
            # Segmentation as extra visual channels: optional normalize to [0, 1].
            # For spatial_softmax_strategy="segmentation", keep integer class ids for the adapter path.
            seg = obs_seq["segmentation"].float()  # (B, obs_horizon, 1*k, H, W)
            if (
                args.vision_model != "perfect_keypoint"
                and args.spatial_softmax_strategy != "segmentation"
            ):
                seg = seg / obs_seq["segmentation"][0].max()
            if not args.use_mask_loss and args.warmup_iters == 0:
                seg = seg.view(B, self.obs_horizon, args.num_cameras, 1, 128, 128)
                modalities.append(seg)
        if self.include_goal:
            if self.include_segmentation:
                goal_img = (
                    obs_seq["goal"].float() / obs_seq["goal"][0].max()
                )  # (B, 1, H, W)
            else:
                goal_img = obs_seq["goal"].float() / 255.0  # (B, 3, H, W)

            img_seq.append(goal_img)
        grouped_imgs = torch.cat(modalities, dim=3)  # (B, obs_horizon, k, C, H, W)
        H_img, W_img = grouped_imgs.shape[-2], grouped_imgs.shape[-1]

        seg_seq = None
        if args.spatial_softmax_strategy == "segmentation":
            if "segmentation" not in obs_seq:
                raise RuntimeError(
                    "spatial_softmax_strategy='segmentation' requires 'segmentation' in obs_seq."
                )
            seg_ad = obs_seq["segmentation"].float()
            if seg_ad.dim() != 5:
                raise ValueError(
                    f"Expected segmentation (B, T, C, H, W); got {tuple(seg_ad.shape)}"
                )
            _, _, c_flat, hs, ws = seg_ad.shape
            if c_flat % num_cams != 0:
                raise ValueError(
                    f"segmentation channels {c_flat} not divisible by num_cameras={num_cams}"
                )
            n_ch = c_flat // num_cams
            seg_bt = seg_ad.view(B, args.obs_horizon, num_cams, n_ch, hs, ws)
            if n_ch > 1:
                seg_maps = torch.argmax(seg_bt, dim=3, keepdim=True).float()
            else:
                seg_maps = seg_bt
            flat = seg_maps.reshape(B * args.obs_horizon * num_cams, 1, hs, ws)
            if (hs, ws) != (H_img, W_img):
                flat = F.interpolate(flat, size=(H_img, W_img), mode="nearest")
            seg_maps = flat.view(
                B, args.obs_horizon, num_cams, 1, H_img, W_img
            )
            seg_seq = seg_maps.flatten(2, 3).flatten(0, 1)

        img_seq = grouped_imgs.flatten(2, 3)
        #img_seq = torch.cat(img_seq, dim=2)  # (B, obs_horizon, C, H, W), C=4*k
        batch_size = img_seq.shape[0]
        img_seq = img_seq.flatten(end_dim=1)  # (B*obs_horizon, C, H, W)
        feature_map = None
        heatmaps = None
        keypoints = None
        if hasattr(self, "aug") and not eval_mode:
            img_seq = self.aug(img_seq)  # (B*obs_horizon, C, H, W)
        #print("Encoding images with shape:", img_seq.shape)
        if args.use_mask_loss or args.warmup_iters > 0:
            if "kp" in args.mask_loss or "group" in args.mask_loss or "temp" in args.mask_loss or args.warmup_iters > 0:
                visual_feature, keypoints, heatmaps = self.visual_encoder(
                    img_seq,
                    segmentation=seg_seq,
                    eval_mode=eval_mode,
                    return_features=False,
                    return_heatmaps=True,
                )
            else:
                visual_feature, feature_map = self.visual_encoder(
                    img_seq,
                    segmentation=seg_seq,
                    eval_mode=eval_mode,
                    return_features=True,
                )
        else:
            visual_feature = self.visual_encoder(
                img_seq, segmentation=seg_seq, eval_mode=eval_mode
            )
        visual_feature = visual_feature.reshape(
            batch_size, self.obs_horizon, visual_feature.shape[1]
        )  # (B, obs_horizon, D)


        feature = torch.cat(
            (visual_feature, obs_seq["state"]), dim=-1
        )  # (B, obs_horizon, D+obs_state_dim)

        return feature.flatten(start_dim=1), feature_map, keypoints,  heatmaps  # (B, obs_horizon * (D+obs_state_dim))

    def compute_loss(self, obs_seq, action_seq):
        B = obs_seq["state"].shape[0]

        # observation as FiLM conditioning
        obs_cond, feature_map, keypoints, heatmaps = self.encode_obs(
            obs_seq, eval_mode=False
        )  # (B, obs_horizon * obs_dim)
        # sample noise to add to actions
        noise = torch.randn((B, self.pred_horizon, self.act_dim), device=device)

        # sample a diffusion iteration for each data point
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (B,), device=device
        ).long()

        # add noise to the clean images(actions) according to the noise magnitude at each diffusion iteration
        # (this is the forward diffusion process)
        noisy_action_seq = self.noise_scheduler.add_noise(action_seq, noise, timesteps)

             
        noise_pred = self.noise_pred_net(
            noisy_action_seq, timesteps, global_cond=obs_cond
        )
        loss_recon = 0.0
        if feature_map is not None and args.use_mask_loss:
            #print("Using mask reconstruction loss")
            #print("Feature map:", feature_map.shape) # (B*obs_horizon, 128, 32, 32)
            mask_logits = self.mask_decoder(feature_map)
            #print("Mask_logits", mask_logits.shape) # (B*obs_horizon, 1, 128, 128)
            #print("obs_seq.shape", obs_seq["segmentation"].shape)
            gt_mask = obs_seq["segmentation"].float()
            gt_mask = (gt_mask.flatten(0,1) > 0).float()  # (B*obs_horizon, k, H, W) -> Binary mask
            #print("Gt_mask", gt_mask.shape)
            loss_components = args.mask_loss.split("+")
            for loss_name in loss_components:
                if loss_name == "bce":
                    loss_recon += F.binary_cross_entropy_with_logits(mask_logits, gt_mask)
                elif loss_name == "mse":
                    loss_recon += F.mse_loss(torch.sigmoid(mask_logits), gt_mask)
                elif loss_name == "dice":
                    loss_recon += self.mask_loss_fn(torch.sigmoid(mask_logits), gt_mask)
                elif loss_name == "wbce":
                    pos_weight = torch.tensor([args.positive_weight], device=mask_logits.device)
                    loss_recon += F.binary_cross_entropy_with_logits(
                        mask_logits, 
                        gt_mask, 
                        pos_weight=pos_weight
                    )
                else:
                    raise ValueError(f"Invalid mask loss type: {loss_name} in {args.mask_loss}")
        elif keypoints is not None and heatmaps is not None and args.use_mask_loss:
            # Keypoint regularization loss
            gt_mask = obs_seq["segmentation"].float()
            if args.mask_loss == "kp":
                gt_mask = (gt_mask.flatten(0,1) > 0).float()  # (B*obs_horizon, k, H, W) -> Binary mask
                loss_mask, loss_sep = self.mask_loss_fn(keypoints, heatmaps, gt_mask)
            elif "group" in args.mask_loss:
                gt_mask = gt_mask.flatten(0,1)  # (B*obs_horizon, k, H, W)
                loss_mask, loss_sep = self.mask_loss_fn(keypoints, heatmaps, gt_mask, self.kp_id_mapping)
            elif "temp" in args.mask_loss:
                gt_mask = gt_mask.flatten(0,1)  # (B*obs_horizon, k, H, W)
                loss_mask, loss_sep,loss_magnet, loss_rigidity = self.mask_loss_fn(keypoints, gt_mask, self.kp_id_mapping)

            loss_recon += loss_mask + loss_sep + loss_rigidity
        
        if args.loss_func == "mse":
            return F.mse_loss(noise_pred, noise), loss_recon
        return F.l1_loss(noise_pred, noise), loss_recon
    
    def get_action(self, obs_seq):
        # init scheduler
        # self.noise_scheduler.set_timesteps(self.num_diffusion_iters)
        # set_timesteps will change noise_scheduler.timesteps is only used in noise_scheduler.step()
        # noise_scheduler.step() is only called during inference
        # if we use DDPM, and inference_diffusion_steps == train_diffusion_steps, then we can skip this

        # obs_seq['state']: (B, obs_horizon, obs_state_dim) — layout matches training (no ad-hoc halving).
        B = obs_seq["state"].shape[0]

        with torch.no_grad():
            if self.include_rgb:
                obs_seq["rgb"] = obs_seq["rgb"].permute(0, 1, 4, 2, 3)
            if self.include_depth:
                obs_seq["depth"] = obs_seq["depth"].permute(0, 1, 4, 2, 3)
            if self.include_segmentation:
                obs_seq["segmentation"] = obs_seq["segmentation"].permute(0, 1, 4, 2, 3)
            if self.include_goal:
                obs_seq["goal"] = obs_seq["goal"].permute(0, 1, 4, 2, 3)
            
            # INFERENCE SEGMENTATION
            if hasattr(self, 'seg_model') and self.seg_model is not None and self.include_rgb:
                # obs_seq["rgb"] is (B, T, C_total, H, W) where C_total = 3 * num_cameras
                B, T, C_total, H, W = obs_seq["rgb"].shape
                
                # Flatten B and T
                rgb_flat = obs_seq["rgb"].reshape(B * T, C_total, H, W)
                
                # Reshape to separate cameras: (B*T, num_cameras, 3, H, W)
                rgb_cams = rgb_flat.reshape(B * T, self.num_cameras, 3, H, W)
                
                # Flatten cameras into batch: (B*T*num_cameras, 3, H, W)
                rgb_in = rgb_cams.reshape(B * T * self.num_cameras, 3, H, W)
                
                # Normalize to [0, 1]
                rgb_in = rgb_in.float() / 255.0
                
                # Run model
                seg_out = self.seg_model(rgb_in)
                
                if self.binary_segmentation:
                    seg_pred = (torch.sigmoid(seg_out) > 0.5).float() # (B*T*K, 1, H, W)
                else:
                    seg_pred = torch.argmax(seg_out, dim=1, keepdim=True).float() # (B*T*K, 1, H, W)
                
                # Reshape back
                # seg_pred: (B*T*K, 1, H, W) -> (B*T, K, 1, H, W)
                seg_pred = seg_pred.view(B * T, self.num_cameras, 1, H, W)
                
                # Concatenate cameras in channel dim: (B*T, K*1, H, W)
                seg_pred = seg_pred.view(B * T, self.num_cameras * 1, H, W)
                
                # Reshape to (B, T, C_seg, H, W)
                seg_pred = seg_pred.view(B, T, -1, H, W)
                
                # Update obs_seq
                obs_seq["segmentation"] = seg_pred

            # Apply mask to RGB if enabled
            if self.mask_rgb and self.include_rgb and self.include_segmentation:
                rgb = obs_seq["rgb"] # (B, T, 3*K, H, W)
                seg = obs_seq["segmentation"] # (B, T, 1*K, H, W)
                
                B, T, C_rgb, H, W = rgb.shape
                K = C_rgb // 3
                
                rgb = rgb.view(B, T, K, 3, H, W)
                seg = seg.view(B, T, K, 1, H, W)
                
                mask = (seg > 0)
                
                rgb = rgb * mask
                
                obs_seq["rgb"] = rgb.view(B, T, C_rgb, H, W)

            obs_cond, _, _, _ = self.encode_obs(
                obs_seq, eval_mode=True
            )  # (B, obs_horizon * obs_dim)

            # initialize action from Guassian noise
            noisy_action_seq = torch.randn(
                (B, self.pred_horizon, self.act_dim), device=obs_seq["state"].device
            )

            for k in self.noise_scheduler.timesteps:
                # predict noise
                noise_pred = self.noise_pred_net(
                    sample=noisy_action_seq,
                    timestep=k,
                    global_cond=obs_cond,
                )

                # inverse diffusion step (remove noise)
                noisy_action_seq = self.noise_scheduler.step(
                    model_output=noise_pred,
                    timestep=k,
                    sample=noisy_action_seq,
                ).prev_sample

        # only take act_horizon number of actions
        start = self.obs_horizon - 1
        end = start + self.act_horizon
        return noisy_action_seq[:, start:end]  # (B, act_horizon, act_dim)


def save_ckpt(log_dir, tag):
    ckpt_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ema.copy_to(ema_agent.parameters())
    torch.save(
        {
            "agent": agent.state_dict(),
            "ema_agent": ema_agent.state_dict(),
        },
        os.path.join(ckpt_dir, f"{tag}.pt"),
    )


if __name__ == "__main__":
    
    # Load config if provided
    config_defaults = {}
    if "--config" in sys.argv:
        idx = sys.argv.index("--config")
        if idx + 1 < len(sys.argv):
            config_path = sys.argv[idx + 1]
            print(f"Loading configuration from {config_path}")
            with open(config_path, "r") as f:
                config_defaults = yaml.safe_load(f)
            
            # Remove --config and its argument from sys.argv so tyro doesn't complain
            sys.argv.pop(idx)
            sys.argv.pop(idx)
    elif os.path.exists("diffusion_policy/config.yaml"):
         print(f"Loading configuration from default diffusion_policy/config.yaml")
         with open("diffusion_policy/config.yaml", "r") as f:
            config_defaults = yaml.safe_load(f)
    elif os.path.exists("config.yaml"):
         print(f"Loading configuration from default config.yaml")
         with open("config.yaml", "r") as f:
            config_defaults = yaml.safe_load(f)

    if config_defaults:
        valid_keys = {f.name for f in fields(Args)}
        # Filter out keys that are not in Args
        filtered_config = {k: v for k, v in config_defaults.items() if k in valid_keys}
        # Warn about ignored keys
        ignored_keys = set(config_defaults.keys()) - valid_keys
        if ignored_keys:
            print(f"Warning: The following keys in config were ignored as they are not in Args: {ignored_keys}")
        default_args = Args(**filtered_config)
    else:
        default_args = None
        
    args = tyro.cli(Args, default=default_args)

    # --- FIX 1: Detect Rank (Distributed Training) ---
    # This ensures only one process tries to write files
    global_rank = int(os.environ.get("RANK", 0))
    is_main_process = (global_rank == 0)

    timestamp = int(time.time())

    if args.exp_name is None:
        # Create a meaningful experiment name similar to the bash script
        # Format: {env_id}-{obs_mode}-{num_demos}
        safe_obs_mode = args.obs_mode.replace("+", "_") + ("_bin" if args.binary_segmentation else "")
        if args.mask_rgb and "segmentation" in args.obs_mode:
            safe_obs_mode = safe_obs_mode.replace("rgb_segmentation", "rgb_masked")
        if args.num_demos is not None:
            demo_suffix = f"{args.num_demos}"
        else:
            demo_suffix = "all_demos"

        exp_name_parts = [
            args.env_id,
            args.fusion_mode,
            safe_obs_mode,
            f"rec-{args.mask_loss}" if args.use_mask_loss else "",
            demo_suffix,
            "pr" if args.pretrained_encoder else "" + "fz" if args.freeze_backbone else "" + args.vision_model,
            f"ss-{args.spatial_softmax_strategy[:3]}{args.temperature}" if args.use_spatial_softmax else "",
            f"mask_rgb" if args.mask_rgb else "",
            args.diffusion_scheduler
        ]

        args.exp_name = "-".join(exp_name_parts)

    run_name = f"{args.exp_name}__{timestamp}__{args.seed}"

    # --- FIX 2: Use SCRATCH instead of HOME ---
    # Leonardo/Slurm usually defines CINECA_SCRATCH. 
    # If not found, it falls back to current directory (but prints a warning).
    scratch_dir = os.environ.get("CINECA_SCRATCH")
    if scratch_dir:
        # Save to: /leonardo_scratch/large/user/.../runs/run_name
        base_log_path = os.path.join(scratch_dir, "runs", run_name)
    else:
        print("WARNING: $CINECA_SCRATCH not found. Writing to local ./runs directory (Risk of Quota error).")
        base_log_path = f"runs/{run_name}"

    if args.demo_path.endswith(".h5"):
        import json

        json_file = args.demo_path[:-2] + "json"
        # 1. Use repr() to reveal hidden characters like \n or spaces
        print(f"DEBUG PATH: {repr(json_file)}")

        # 2. check absolute path
        print(f"DEBUG ABS:  {os.path.abspath(json_file)}")

        # 3. Check if the user running the script can actually see it
        print(f"DEBUG EXISTS: {os.path.exists(json_file)}")
        if not os.path.exists(json_file):
            json_file = json_file.replace("/beegfs-scratch/", "/mnt/beegfs-compat/")
            args.demo_path = args.demo_path.replace("/beegfs-scratch/", "/mnt/beegfs-compat/")
        # 4. Check CWD just in case
        print(f"DEBUG CWD: {os.getcwd()}")
        with open(json_file, "r") as f:
            demo_info = json.load(f)
            if "control_mode" in demo_info["env_info"]["env_kwargs"]:
                control_mode = demo_info["env_info"]["env_kwargs"]["control_mode"]
            elif "control_mode" in demo_info["episodes"][0]:
                control_mode = demo_info["episodes"][0]["control_mode"]
            else:
                raise Exception("Control mode not found in json")
            assert control_mode == args.control_mode, (
                f"Control mode mismatched. Dataset has control mode {control_mode}, but args has control mode {args.control_mode}"
            )
    assert args.obs_horizon + args.act_horizon - 1 <= args.pred_horizon
    assert args.obs_horizon >= 1 and args.act_horizon >= 1 and args.pred_horizon >= 1

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    if args.track:
        import wandb
    # create evaluation environment
    # Set render_mode based on obs_mode for proper video recording
    # ManiSkill render_mode options: "rgb_array", "sensors", or "all"

    render_mode = "rgb_array"  # Default fallback
    env_kwargs = dict(
        control_mode=args.control_mode,
        reward_mode="sparse",
        obs_mode=args.obs_mode,
        render_mode=render_mode,
        human_render_camera_configs=dict(shader_pack="default"),
        robot_uids="panda_wristcam",
        
    )
    if args.env_id == "StackCube-v1":
        env_kwargs["light_randomization"] = True,  # Disable light randomization

    assert args.max_episode_steps != None, (
        "max_episode_steps must be specified as imitation learning algorithms task solve speed is dependent on the data you train on"
    )
    env_kwargs["max_episode_steps"] = args.max_episode_steps
    other_kwargs = dict(obs_horizon=args.obs_horizon)

    # create temporary env to get original observation space as AsyncVectorEnv (CPU parallelization) doesn't permit that
    tmp_env = gym.make(args.env_id, **env_kwargs)
    original_obs_space = tmp_env.observation_space
    print("Original observation space:", original_obs_space)
    
    # Define robust state extractor that respects the environment's actual observation space
    extra_keys_env = list(original_obs_space["extra"].keys())
    print(f"Extra keys in environment: {extra_keys_env}")
    def robust_state_obs_extractor(obs, include_vel, extra_keys):
        if "agent" not in obs:
            raise ValueError(
                "Demo observation has no nested 'agent' group (expected at least agent/qpos). "
                "This loader does not support flat-only obs/state HDF5. Re-record or re-export demos with structured agent/extra, "
                "or change the dataset path."
            )
        if "qpos" not in obs["agent"]:
            raise ValueError(
                "Demo observation['agent'] must contain 'qpos'. "
                "Check that demos match the ManiSkill layout under obs/agent/."
            )
        if include_vel and "qvel" not in obs["agent"]:
            raise ValueError(
                "include_velocity=True but demo observation['agent'] has no 'qvel'."
            )
        res = [obs["agent"]["qpos"]]
        if include_vel:
            res.append(obs["agent"]["qvel"])

        if "extra" not in obs:
            raise ValueError(
                "Demo observation has no 'extra' group; cannot stack task state to match the environment."
            )
        if "tcp_pose" not in obs["extra"]:
            raise ValueError(
                "Demo observation has no 'tcp_pose' in 'extra' group; cannot stack task state to match the environment."
            )
        res.append(obs["extra"]["tcp_pose"])
        for k in extra_keys:
            if k in obs["extra"] and k != "tcp_pose":
                res.append(obs["extra"][k]) 
        return res

    obs_process_fn = partial(
        convert_obs,
        concat_fn=partial(np.concatenate, axis=-1),
        transpose_fn=partial(
            np.transpose, axes=(0, 3, 1, 2)
        ),  # (B, H, W, C) -> (B, C, H, W)
        state_obs_extractor=lambda obs: robust_state_obs_extractor(obs, args.include_velocity, extra_keys_env),
        depth="depth" in args.obs_mode,
        include_segmentation="segmentation" in args.obs_mode,
    )

    # determine whether the env will return rgb, depth, and/or segmentation data based on obs_mode
    include_rgb = "rgb" in args.obs_mode
    include_depth = "depth" in args.obs_mode
    include_segmentation = "segmentation" in args.obs_mode
    include_goal = args.goal_conditioning
    obs,_=tmp_env.reset()
    print(obs)
    tmp_env.close()

    # Determine number of demos
    if args.num_demos is None:
        import h5py
        with h5py.File(args.demo_path, "r") as f:
            keys = list(f.keys())
            traj_keys = []
            for k in keys:
                try:
                    int(k.split("_")[-1])
                    traj_keys.append(k)
                except ValueError:
                    pass
            total_demos = len(traj_keys)
            args.num_demos = total_demos
            print(f"Detected {total_demos} demos in {args.demo_path}")

    num_val = int(args.num_demos * args.val_ratio)
    if args.warmup_iters > 0 and num_val == 0:
        print("Warmup requested but val_ratio is 0. Allocating 10% (or at least 1) trajectories for separate warmup data.")
        num_val = 10

    num_train = args.num_demos - num_val
    print(f"Splitting dataset: {num_train} training, {num_val} validation")

    dataset = SmallDemoDataset_DiffusionPolicy(
        data_path=args.demo_path,
        obs_process_fn=obs_process_fn,
        obs_space=original_obs_space,
        include_rgb=include_rgb,
        include_depth=include_depth,
        include_segmentation=include_segmentation,
        include_goal=include_goal,
        device=device,
        num_traj=num_train,
        start_idx=0,
        num_eval_episodes=0, # User requested to remove extra trajectories loading
        sampling_strategy=args.sampling_strategy,
        seed=args.seed,
    )

    if num_val > 0:
        val_dataset = SmallDemoDataset_DiffusionPolicy(
            data_path=args.demo_path,
            obs_process_fn=obs_process_fn,
            obs_space=original_obs_space,
            include_rgb=include_rgb,
            include_depth=include_depth,
            include_segmentation=include_segmentation,
            include_goal=include_goal,
            device=device,
            num_traj=num_val,
            start_idx=num_train,
            num_eval_episodes=0,
            sampling_strategy=args.sampling_strategy,
            seed=args.seed,
        )
        val_sampler = RandomSampler(val_dataset, replacement=False)
        val_batch_sampler = BatchSampler(val_sampler, batch_size=args.batch_size, drop_last=False)
        val_dataloader = DataLoader(
            val_dataset,
            batch_sampler=val_batch_sampler,
            num_workers=args.num_dataload_workers,
            worker_init_fn=lambda worker_id: worker_init_fn(worker_id, base_seed=args.seed),
            persistent_workers=(args.num_dataload_workers > 0),
        )
    else:
        val_dataloader = None

    sampler = RandomSampler(dataset, replacement=False)
    batch_sampler = BatchSampler(sampler, batch_size=args.batch_size, drop_last=True)
    batch_sampler = IterationBasedBatchSampler(batch_sampler, args.total_iters)
    train_dataloader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=args.num_dataload_workers,
        worker_init_fn=lambda worker_id: worker_init_fn(worker_id, base_seed=args.seed),
        persistent_workers=(args.num_dataload_workers > 0),
    )
    # Load evaluation data ONCE, outside the wrapper function
    if args.goal_conditioning:
        print("Loading evaluation episodes and goal images")
        eval_episodes = load_evaluation_data(
            args.demo_path, args.num_demos, args.num_demos + args.num_eval_episodes
        )
        print(f"Loaded {len(dataset.eval_goal_images)} evaluation goal images")
        goal_images = dataset.eval_goal_images
        print(f"Loaded {len(goal_images)} evaluation goal images")
    else:
        eval_episodes = None
        goal_images = None

    # Create a wrapper function that respects obs_mode and passes the active_seg parameter
    def create_wrapper(env):
        include_rgb = "rgb" in args.obs_mode
        include_depth = "depth" in args.obs_mode
        include_segmentation = "segmentation" in args.obs_mode
        flattened_env = FlattenUnifiedObservationWrapper(
            env,
            rgb=include_rgb,
            depth=include_depth,
            segmentation=include_segmentation,
            binary_segmentation=args.binary_segmentation,
            mask_loss=args.use_mask_loss,
            include_velocity=args.include_velocity,
            active_seg=args.active_seg,
            soft_segmentation=args.soft_segmentation,
            goal_conditioning=args.goal_conditioning,
            eval_episodes=eval_episodes,
            goal_images=goal_images,
        )
        return flattened_env

    envs = make_eval_envs(
        args.env_id,
        args.num_eval_envs,
        args.sim_backend,
        env_kwargs,
        other_kwargs,
        video_dir=os.path.join(base_log_path, "videos") if args.capture_video else None,
        wrappers=[create_wrapper],
    )

    # --- FIX 3: Initialize WandB only on Rank 0 ---
    if args.track and is_main_process:
        import wandb

        config = vars(args)
        config["eval_env_cfg"] = dict(
            **env_kwargs,
            num_envs=args.num_eval_envs,
            env_id=args.env_id,
            env_horizon=args.max_episode_steps,
        )
        tags = ["diffusion_policy", args.obs_mode]
        if args.goal_conditioning:
            tags.append("goal_conditioning")
        if args.active_seg:
            tags.append("active_seg")
        tags += args.wandb_tags
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=config,
            name=run_name,
            save_code=True,
            group=args.wandb_group,
            tags=tags,
            dir=scratch_dir if scratch_dir else None, # Helper to keep wandb metadata off Home
        )
        # Save config file
        wandb.save(config_path)

    # --- FIX 4: Initialize SummaryWriter safely ---
    if is_main_process:
        print(f"Logging to: {base_log_path}")
        writer = SummaryWriter(base_log_path)
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n%s"
            % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
        )
    else:
        # Non-main processes get the dummy writer so they don't crash
        writer = DummyWriter()

    agent = Agent(envs, args).to(device)
    
    # Calculate backbone parameters
    backbone_params = sum(p.numel() for p in agent.visual_encoder.parameters())
    backbone_trainable_params = sum(p.numel() for p in agent.visual_encoder.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in agent.parameters())
    total_trainable_params = sum(p.numel() for p in agent.parameters() if p.requires_grad)
    
    print(f"Visual Encoder Parameters: {backbone_params:,} (Trainable: {backbone_trainable_params:,})")
    print(f"Total Parameters: {total_params:,} (Trainable: {total_trainable_params:,})")
    
    if args.track:
         wandb.log({
             "model/visual_encoder_params": backbone_params,
             "model/visual_encoder_trainable_params": backbone_trainable_params,
             "model/total_params": total_params,
             "model/total_trainable_params": total_trainable_params
         })
    

    trainable_params = filter(lambda p: p.requires_grad, agent.parameters())
    optimizer = optim.AdamW(
        params=trainable_params, lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-6
    )
    #optimizer = optim.AdamW(
    #    params=agent.parameters(), lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-6
    #)

    # Cosine LR schedule with linear warmup
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=args.total_iters,
    )

    # Initialize GradScaler for Automatic Mixed Precision (AMP)
    scaler = torch.amp.GradScaler('cuda', enabled=args.use_amp)
    if args.use_amp:
        print("Using Automatic Mixed Precision (AMP) with bfloat16")
    if args.gradient_accumulation_steps > 1:
        print(f"Using gradient accumulation with {args.gradient_accumulation_steps} steps")
        print(f"Effective batch size: {args.batch_size * args.gradient_accumulation_steps}")

    # Exponential Moving Average
    # accelerates training and improves stability
    # holds a copy of the model weights
    ema = EMAModel(parameters=agent.parameters(), power=0.75)
    ema_agent = Agent(envs, args).to(device)

    best_eval_metrics = defaultdict(float)
    timings = defaultdict(float)

    def log_best_video_to_wandb(iteration, eval_metrics):
        """Log the best performing video from this evaluation to wandb"""
        if not (args.track and args.capture_video):
            return

        import wandb

        # FIX: use base_log_path
        video_dir = os.path.join(base_log_path, "videos")
        if not os.path.exists(video_dir):
            return

        video_files = [f for f in os.listdir(video_dir) if f.endswith(".mp4")]
        if not video_files:
            return

        # Sort video files numerically
        video_files.sort(key=lambda x: int(x.split(".")[0]))

        # Get the last video (most recent from this evaluation)
        latest_video = video_files[-1]
        video_path = os.path.join(video_dir, latest_video)

        if not os.path.exists(video_path):
            return

        try:
            # Calculate average success rate for caption
            success_rate = eval_metrics.get("success_at_end", 0.0)
            if hasattr(success_rate, "mean"):
                success_rate = success_rate.mean()

            # Create descriptive caption based on observation mode
            caption = f"Step {iteration}, Success Rate: {success_rate:.3f}"
            if args.obs_mode == "rgb":
                caption += " (RGB Only)"
            elif args.obs_mode == "depth":
                caption += " (Depth Only)"
            elif args.obs_mode == "segmentation":
                if args.active_seg:
                    caption += " (Segmentation Only - Filtered IDs 10-18)"
                else:
                    caption += " (Segmentation Only - All IDs)"
            elif args.obs_mode == "rgb+depth":
                caption += " (RGB + Depth)"
            elif args.obs_mode == "rgb+segmentation":
                if args.active_seg:
                    caption += " (RGB + Segmentation - Filtered IDs 10-18)"
                else:
                    caption += " (RGB + Segmentation - All IDs)"
            elif args.obs_mode == "depth+segmentation":
                if args.active_seg:
                    caption += " (Depth + Segmentation - Filtered IDs 10-18)"
                else:
                    caption += " (Depth + Segmentation - All IDs)"
            elif args.obs_mode == "rgb+depth+segmentation":
                if args.active_seg:
                    caption += " (RGB + Depth + Segmentation - Filtered IDs 10-18)"
                else:
                    caption += " (RGB + Depth + Segmentation - All IDs)"

            wandb.log(
                {
                    "eval_videos": wandb.Video(
                        video_path, fps=4, format="gif", caption=caption
                    )
                },
                step=iteration,
            )
            print(
                f"Logged video {latest_video} to wandb at step {iteration} (Success: {success_rate:.3f})"
            )

        except Exception as e:
            print(f"Warning: Failed to log video {latest_video} to wandb: {e}")

    def visualize_attention(iteration):
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        import matplotlib.cm as cm  # <--- Ensured import
        import numpy as np
        
        # SKIP if using virtual anchor (No absolute coords to draw)
        if args.vision_model == "perfect_keypoint" and args.pk_virtual_anchor:
            return 
        
        # Only run if it's time to evaluate
        agent.eval()
        
        # Get a batch from validation or training
        dataloader = val_dataloader if val_dataloader is not None else train_dataloader
        try:
            batch = next(iter(dataloader))
        except StopIteration:
            return

        obs_seq = batch['observations']
        # Move to device
        for k, v in obs_seq.items():
            obs_seq[k] = v.to(device)

        # Execute forward pass strictly in eval mode to populate 'latest_attention'
        with torch.no_grad():
            _ = agent.encode_obs(obs_seq, eval_mode=True)
            
        if not hasattr(agent.visual_encoder, 'backbone') and not hasattr(agent.visual_encoder, 'backbones'):
            return
            
        backbones = []
        if hasattr(agent.visual_encoder, 'backbone'):
            backbones = [agent.visual_encoder.backbone]
        elif hasattr(agent.visual_encoder, 'backbones'):
            backbones = agent.visual_encoder.backbones
            
        if len(backbones) == 0:
            return

        post_adapters = getattr(agent.visual_encoder, 'post_adapters', None)
        has_post_adapters = post_adapters is not None and len(post_adapters) > 0

        output_dir = os.path.join(base_log_path, "visualizations", f"step_{iteration}")
        os.makedirs(output_dir, exist_ok=True)
        
        if "rgb" not in obs_seq:
            return
            
        # obs_seq["rgb"] is (B, T, C_total, H, W)
        rgb_sample = obs_seq["rgb"][0, -1].float() / 255.0 # (C_total, H, W)
        C_total, H, W = rgb_sample.shape
        num_cameras = agent.num_cameras
        
        fig, axes = plt.subplots(1, num_cameras, figsize=(4 * num_cameras, 4), squeeze=False)
        
        for cam_idx in range(num_cameras):
            ax = axes[0, cam_idx]
            
            # 1. Background: Raw RGB (dimmed)
            channels_per_cam = C_total // num_cameras
            start_c = cam_idx * channels_per_cam
            img_tensor = rgb_sample[start_c:start_c+3].cpu().permute(1, 2, 0).numpy() # (H, W, 3)
            img_tensor = np.clip(img_tensor, 0, 1)
            
            ax.imshow(img_tensor, alpha=0.5)
            ax.set_title(f"Cam {cam_idx}")
            ax.axis('off')
            
            # 2. Get Expected XY Coordinates Safely
            expected_xy = None
            
            # Figure out the correct batch index based on fusion mode
            if len(backbones) == 1:
                backbone = backbones[0]
                if agent.visual_encoder.fusion_mode == "early":
                    idx = agent.obs_horizon - 1
                else:
                    idx = (agent.obs_horizon - 1) * num_cameras + cam_idx
            else:
                backbone = backbones[cam_idx]
                idx = agent.obs_horizon - 1

            # --- ROBUST EXTRACTION ---
            if args.vision_model == "perfect_keypoint":
                if "segmentation" not in obs_seq:
                    print(f"DEBUG: missing segmentation for perfect keypoint, cam {cam_idx}")
                    continue

                rgb_full = obs_seq["rgb"][0, -1].float()
                seg_full = obs_seq["segmentation"][0, -1].float()
                seg_channels_per_cam = max(1, seg_full.shape[0] // num_cameras)
                seg_start_c = cam_idx * seg_channels_per_cam
                seg_slice = seg_full[seg_start_c:seg_start_c+seg_channels_per_cam]

                rgb_cam = rgb_full[start_c:start_c+3].unsqueeze(0)
                if seg_channels_per_cam == 1:
                    seg_cam = seg_slice[:1].unsqueeze(0)
                else:
                    # Decode per-camera one-hot segmentation to a single semantic-ID map.
                    seg_cam = torch.argmax(seg_slice, dim=0, keepdim=True).float().unsqueeze(0)
                inp = torch.cat([rgb_cam, seg_cam], dim=1)

                kp_vec = backbone(inp, eval_mode=True)[0]
                # Decode according to the actual encoder layout (node-only, no PCA).
                node_feat_dim = getattr(backbone.encoder, "node_feat_dim", 3)
                num_objects = getattr(backbone.encoder, "num_objects", 0)

                visible_xy = []
                for i in range(num_objects):
                    base = i * node_feat_dim
                    if base + node_feat_dim > kp_vec.shape[0]:
                        break
                    if node_feat_dim < 3:
                        # Virtual-anchor style vectors do not include absolute (cx, cy).
                        continue
                    cx, cy, vis = kp_vec[base:base+3]
                    if vis.item() > 0.5:
                        visible_xy.append([cx.item(), cy.item()])

                if len(visible_xy) > 0:
                    expected_xy = torch.tensor(visible_xy, dtype=torch.float32)
                else:
                    # Fallback: derive centroids directly from segmentation so viz still works
                    # even when semantic IDs are remapped/binary and backbone visibility is zero.
                    fallback_xy = []

                    if seg_channels_per_cam > 1:
                        # One-hot/class-channel format: compute centroid per non-background class.
                        class_map = torch.argmax(seg_slice, dim=0)
                        for sid in torch.unique(class_map):
                            sid_val = int(sid.item())
                            if sid_val == 0:
                                continue
                            mask = class_map == sid
                            if mask.sum().item() < 5:
                                continue
                            ys, xs = torch.where(mask)
                            cx_pix = xs.float().mean().item()
                            cy_pix = ys.float().mean().item()
                            cx = (cx_pix / (W / 2.0)) - 1.0
                            cy = (cy_pix / (H / 2.0)) - 1.0
                            fallback_xy.append([cx, cy])
                    else:
                        seg_single = seg_slice[0]
                        seg_max = float(seg_single.max().item())
                        if seg_max > 1.5:
                            # Semantic-ID map: centroid per visible ID.
                            for sid in torch.unique(seg_single):
                                sid_val = int(sid.item())
                                if sid_val <= 0:
                                    continue
                                mask = seg_single == sid
                                if mask.sum().item() < 5:
                                    continue
                                ys, xs = torch.where(mask)
                                cx_pix = xs.float().mean().item()
                                cy_pix = ys.float().mean().item()
                                cx = (cx_pix / (W / 2.0)) - 1.0
                                cy = (cy_pix / (H / 2.0)) - 1.0
                                fallback_xy.append([cx, cy])
                        else:
                            # Binary mask: centroid per connected component.
                            bin_mask = (seg_single.detach().cpu().numpy() > 0.5).astype(np.uint8)
                            n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
                            for label_idx in range(1, n_labels):
                                area = int(stats[label_idx, cv2.CC_STAT_AREA])
                                if area < 5:
                                    continue
                                cx_pix, cy_pix = centroids[label_idx]
                                cx = (float(cx_pix) / (W / 2.0)) - 1.0
                                cy = (float(cy_pix) / (H / 2.0)) - 1.0
                                fallback_xy.append([cx, cy])

                    if len(fallback_xy) > 0:
                        expected_xy = torch.tensor(fallback_xy, dtype=torch.float32)
                        print(f"DEBUG: using fallback centroids ({len(fallback_xy)}) for cam {cam_idx}")
                    else:
                        print(f"DEBUG: no visible perfect keypoints for cam {cam_idx}")

            elif has_post_adapters:
                if len(post_adapters) == 1:
                    adapter = post_adapters[0]
                    if agent.visual_encoder.fusion_mode == "late":
                        adapter_idx = (agent.obs_horizon - 1) * num_cameras + cam_idx
                    else:
                        adapter_idx = agent.obs_horizon - 1
                else:
                    adapter = post_adapters[cam_idx]
                    adapter_idx = agent.obs_horizon - 1

                pool = getattr(adapter, 'pool', None)
                latest_stats = getattr(pool, 'latest_stats', None) if pool is not None else None
                latest_attention = getattr(pool, 'latest_attention', None) if pool is not None else None

                if latest_stats is not None and 'expected_xy' in latest_stats:
                    if adapter_idx < latest_stats['expected_xy'].shape[0]:
                        expected_xy = latest_stats['expected_xy'][adapter_idx]
                        print(f"DEBUG: Found adapter latest_stats for cam {cam_idx}")
                elif latest_attention is not None:
                    if adapter_idx < latest_attention.shape[0]:
                        print(f"DEBUG: Computing keypoints from adapter latest_attention for cam {cam_idx}")
                        attn = latest_attention[adapter_idx].detach().cpu()
                        K_pts, H_map, W_map = attn.shape

                        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, W_map), np.linspace(-1.0, 1.0, H_map))
                        pos_grid = torch.cat([
                            torch.from_numpy(pos_x.reshape(-1, 1)).float(),
                            torch.from_numpy(pos_y.reshape(-1, 1)).float()
                        ], dim=1)

                        attn_flat = attn.reshape(K_pts, -1)
                        expected_xy = attn_flat @ pos_grid

                # Mean heatmap overlay: must run even when expected_xy came from latest_stats.
                # afa_spatial (and vanilla SpatialSoftmax) set latest_stats first in eval_mode, so the
                # old code never entered the branch that called ax.imshow — heatmaps were missing.
                if (
                    latest_attention is not None
                    and adapter_idx < latest_attention.shape[0]
                ):
                    attn_hm = latest_attention[adapter_idx].detach().cpu()
                    if attn_hm.dim() == 3 and attn_hm.shape[0] > 0:
                        hm = attn_hm.float().mean(dim=0).numpy()
                        hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
                        hm = cv2.resize(hm, (W, H))
                        ax.imshow(hm, cmap="magma", alpha=0.42)

            elif hasattr(backbone, 'pool') and hasattr(backbone.pool, 'latest_stats') and backbone.pool.latest_stats is not None:
                if idx < backbone.pool.latest_stats['expected_xy'].shape[0]:
                    expected_xy = backbone.pool.latest_stats['expected_xy'][idx]
                    print(f"DEBUG: Found latest_stats for cam {cam_idx}")

            elif hasattr(backbone, 'pool') and hasattr(backbone.pool, 'latest_attention') and backbone.pool.latest_attention is not None:
                if idx < backbone.pool.latest_attention.shape[0]:
                    print(f"DEBUG: Computing keypoints from latest_attention for cam {cam_idx}")
                    attn = backbone.pool.latest_attention[idx]  # Shape: (K, H_map, W_map)

                    # Ensure it's on CPU for numpy math
                    attn = attn.detach().cpu()
                    if args.spatial_softmax_strategy in (
                        "afa",
                        "afa_object",
                        "afa_db_object",
                        "afa_topological",
                        "afa_spatial",
                        "afa_db_spatial",
                    ):
                        hm = attn.float().mean(dim=0).numpy()
                        hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
                        hm = cv2.resize(hm, (W, H))
                        ax.imshow(hm, cmap="magma", alpha=0.42)
                    K_pts, H_map, W_map = attn.shape

                    pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, W_map), np.linspace(-1.0, 1.0, H_map))
                    pos_grid = torch.cat([
                        torch.from_numpy(pos_x.reshape(-1, 1)).float(),
                        torch.from_numpy(pos_y.reshape(-1, 1)).float()
                    ], dim=1)

                    attn_flat = attn.reshape(K_pts, -1)
                    expected_xy = attn_flat @ pos_grid
            else:
                print(f"DEBUG: no keypoint source found for cam {cam_idx}")
            
            # 3. Skip if nothing was found
            if expected_xy is None:
                print(f"DEBUG: expected_xy evaluates to None for cam {cam_idx}. Skipping plotting.")
                continue
                
            K = expected_xy.shape[0]
            print(f"DEBUG: Successfully extracted {K} keypoints for cam {cam_idx}. Plotting...")
            
            # 4. Keypoint markers on top of RGB (and optional AFA-family heatmap overlay above)
            cmap = plt.get_cmap('gist_ncar') # Safer matplotlib call
            for k in range(K):
                ex_norm = expected_xy[k, 0].item()
                ey_norm = expected_xy[k, 1].item()
                
                ex = (ex_norm + 1) / 2 * W
                ey = (ey_norm + 1) / 2 * H
                
                color = cmap(k / max(K, 1))
                ax.plot(ex, ey, marker='+', color=color, markersize=10, markeredgewidth=2)
                ax.text(ex+2, ey+2, str(k), color=color, fontsize=8, fontweight='bold')
                
        plt.tight_layout()
        save_path = os.path.join(output_dir, "spatial_softmax.png")
        plt.savefig(save_path)
        plt.close()
        
        if args.track:
            import wandb 
            wandb.log({"spatial_softmax_viz": wandb.Image(save_path)}, step=iteration)
            
        print(f"Saved spatial softmax visualization to {output_dir}")
        agent.train()
    
    def visualize_reconstruction(iteration):
        if not args.use_mask_loss or agent.mask_decoder is None:
            return
            
        agent.eval()
        dataloader = val_dataloader if val_dataloader is not None else train_dataloader
        try:
            batch = next(iter(dataloader))
        except StopIteration:
            return

        obs_seq = batch['observations']
        for k, v in obs_seq.items():
            obs_seq[k] = v.to(device)
            
        with torch.no_grad():
            # Get feature map
            _, feature_map, _, _ = agent.encode_obs(obs_seq, eval_mode=True)
            
            if feature_map is None:
                return
                
            # Get mask logits
            mask_logits = agent.mask_decoder(feature_map)
            mask_pred = torch.sigmoid(mask_logits)
            
            # Get GT mask
            gt_mask = obs_seq["segmentation"].float()
            gt_mask = (gt_mask.flatten(0,1) > 0).float()
            
        # Visualize the first sample in the batch
        # mask_pred: (B*T, K, H, W)
        # gt_mask: (B*T, K, H, W)
        
        K = mask_pred.shape[1]
        
        wandb_images = []
        
        # Visualize for the first sample
        idx = 0
        
        for k in range(K):
            pred_img = mask_pred[idx, k].cpu().numpy() # (H, W)
            gt_img = gt_mask[idx, k].cpu().numpy()     # (H, W)
            
            # Create a combined image
            # GT | Pred
            
            fig, ax = plt.subplots(1, 2, figsize=(6, 3))
            ax[0].imshow(gt_img, cmap='gray', vmin=0, vmax=1)
            ax[0].set_title(f"GT Mask Cam {k}")
            ax[0].axis('off')
            
            ax[1].imshow(pred_img, cmap='gray', vmin=0, vmax=1)
            ax[1].set_title(f"Pred Mask Cam {k}")
            ax[1].axis('off')
            
            plt.tight_layout()
            
            # Convert to numpy image
            fig.canvas.draw()
            data = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            data = data.reshape(fig.canvas.get_width_height()[::-1] + (4,))
            data = data[..., :3]
            plt.close(fig)
            
            if args.track:
                wandb_images.append(wandb.Image(data, caption=f"Reconstruction Cam {k}"))
                
        if args.track and len(wandb_images) > 0:
            wandb.log({"mask_reconstruction": wandb_images}, step=iteration)
            print(f"Logged mask reconstruction to wandb at step {iteration}")
            
        agent.train()

    # define evaluation and logging functions
    def evaluate_and_save_best(iteration):
        if iteration % args.eval_freq == 0:
            last_tick = time.time()
            if iteration % args.additional_viz_freq == 0:
                if (args.use_spatial_softmax or args.vision_model == "perfect_keypoint") and args.spatial_softmax_strategy != "no":
                    visualize_attention(iteration)
                if args.use_mask_loss:
                    visualize_reconstruction(iteration)
            timings["additional_viz"] += time.time() - last_tick
            last_tick = time.time()
            ema.copy_to(ema_agent.parameters())
            eval_metrics = evaluate(
                args.num_eval_episodes, ema_agent, envs, device, args.sim_backend
            )
            timings["eval"] += time.time() - last_tick

            print(f"Evaluated {len(eval_metrics['success_at_end'])} episodes")
            for k in eval_metrics.keys():
                eval_metrics[k] = np.mean(eval_metrics[k])
                writer.add_scalar(f"eval/{k}", eval_metrics[k], iteration)
                print(f"{k}: {eval_metrics[k]:.4f}")

            # Log one video from this evaluation (the latest/best one)
            log_best_video_to_wandb(iteration, eval_metrics)

            save_on_best_metrics = ["success_once", "success_at_end"]
            for k in save_on_best_metrics:
                if k in eval_metrics and eval_metrics[k] > best_eval_metrics[k]:
                    best_eval_metrics[k] = eval_metrics[k]
                    save_ckpt(base_log_path, f"best_eval_{k}")
                    print(
                        f"New best {k}_rate: {eval_metrics[k]:.4f}. Saving checkpoint."
                    )
                writer.add_scalar(f"eval/best_{k}", best_eval_metrics[k], iteration)
            
            """if args.track:
                import wandb
                data = [[k, best_eval_metrics[k]] for k in save_on_best_metrics]
                table = wandb.Table(data=data, columns=["Metric", "Best Value"])
                wandb.log({"best_metrics_chart": wandb.plot.bar(table, "Metric", "Best Value", title="Best Metrics")}, step=iteration)"""

    def validate_offline(iteration):
        """Compute diffusion loss on validation dataset (offline evaluation)."""
        if val_dataloader is None or iteration % args.eval_freq != 0:
            return  # Skip if no validation data or not at eval frequency
        
        last_tick = time.time()
        ema.copy_to(ema_agent.parameters())
        ema_agent.eval()
        
        total_val_diff_loss = 0.0
        total_val_rec_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for val_batch in val_dataloader:
                # Move data to device
                for key in val_batch:
                    if isinstance(val_batch[key], dict):
                        for subkey in val_batch[key]:
                            val_batch[key][subkey] = val_batch[key][subkey].to(device, non_blocking=True)
                    else:
                        val_batch[key] = val_batch[key].to(device, non_blocking=True)
                
                obs_seq = val_batch["observations"]
                action_seq = val_batch["actions"]  # Shape: (B, T, Action_Dim)
                
                # Encode observations
                obs_emb, feature_map, keypoints, heatmaps = ema_agent.encode_obs(obs_seq, eval_mode=True)
                
                # Sample random timesteps
                timesteps = torch.randint(
                    0, ema_agent.noise_scheduler.config.num_train_timesteps,
                    (obs_emb.shape[0],), device=device
                ).long()
                
                # Sample noise
                noise = torch.randn(action_seq.shape, device=device)
                
                # Add noise to actions
                noisy_actions = ema_agent.noise_scheduler.add_noise(action_seq, noise, timesteps)
                
                # Predict noise with noise_pred_net
                pred_noise = ema_agent.noise_pred_net(
                    noisy_actions,
                    timesteps,
                    global_cond=obs_emb
                )
                
                # Compute diffusion loss
                val_diff_loss = F.mse_loss(pred_noise, noise)
                total_val_diff_loss += val_diff_loss.item()
                
                # Compute reconstruction loss if applicable
                val_rec_loss = 0.0
                if args.use_mask_loss and feature_map is not None and hasattr(ema_agent, "mask_decoder"):
                    # Reconstruct segmentation from visual features
                    pred_seg = ema_agent.mask_decoder(feature_map)
                    target_seg = val_batch["observations"].get("segmentation", None)
                    if target_seg is not None:
                        gt_mask = target_seg.float()
                        gt_mask = (gt_mask.flatten(0, 1) > 0).float()  # Binary mask
                        
                        loss_components = args.mask_loss.split("+")
                        for loss_name in loss_components:
                            if loss_name == "bce":
                                val_rec_loss += F.binary_cross_entropy_with_logits(pred_seg, gt_mask)
                            elif loss_name == "mse":
                                val_rec_loss += F.mse_loss(torch.sigmoid(pred_seg), gt_mask)
                            elif loss_name == "dice" and hasattr(ema_agent, "mask_loss_fn"):
                                val_rec_loss += ema_agent.mask_loss_fn(torch.sigmoid(pred_seg), gt_mask)
                            elif loss_name == "wbce":
                                pos_weight = torch.tensor([args.positive_weight], device=pred_seg.device)
                                val_rec_loss += F.binary_cross_entropy_with_logits(
                                    pred_seg, gt_mask, pos_weight=pos_weight
                                )
                        total_val_rec_loss += val_rec_loss.item()
                
                num_batches += 1
        
        timings["validation"] = timings.get("validation", 0.0) + time.time() - last_tick
        
        avg_val_diff_loss = total_val_diff_loss / num_batches if num_batches > 0 else 0.0
        avg_val_rec_loss = total_val_rec_loss / num_batches if num_batches > 0 else 0.0
        
        # Log validation metrics
        writer.add_scalar("losses/val_diffusion_loss", avg_val_diff_loss, iteration)
        writer.add_scalar("losses/val_reconstruction_loss", avg_val_rec_loss, iteration)
        
        if args.track:
            wandb.log({
                "losses/val_diffusion_loss": avg_val_diff_loss,
                "losses/val_reconstruction_loss": avg_val_rec_loss,
            }, step=iteration)
        
        print(f"\n[Validation] Diffusion Loss: {avg_val_diff_loss:.6f}, Reconstruction Loss: {avg_val_rec_loss:.6f}\n")
        
        agent.train()  # Switch back to training mode


    def log_metrics(iteration):
        if iteration % args.log_freq == 0:
            writer.add_scalar(
                "charts/learning_rate", optimizer.param_groups[0]["lr"], iteration
            )
            # After gradient accumulation, losses are floats
            writer.add_scalar("losses/diffusion_loss", diff_loss, iteration)
            writer.add_scalar("losses/reconstruction_loss", rec_loss, iteration)
            writer.add_scalar("losses/mask_loss_weight", current_mask_loss_weight, iteration)
            writer.add_scalar("losses/total_loss", total_loss, iteration)
            for k, v in timings.items():
                writer.add_scalar(f"time/{k}", v, iteration)

    # ---------------------------------------------------------------------------- #
    # Training begins.
    # ---------------------------------------------------------------------------- #
    agent.train()
    pbar = tqdm(total=args.total_iters)
    last_tick = time.time()
    final_iter_decay = args.decay_end_iter
    print("Starting training...")
    if args.warmup_iters > 0:
        print(f"Warmup for {args.warmup_iters} iterations with GT keypoints (if available)")
        warmup_iterator = None
        if val_dataloader is not None:
             warmup_iterator = iter(val_dataloader)

    for iteration, data_batch in enumerate(train_dataloader):
        timings["data_loading"] += time.time() - last_tick
        
        # CRITICAL: Move data to device here (not in Dataset) to avoid memory leaks
        for key in data_batch:
            if isinstance(data_batch[key], dict):
                for subkey in data_batch[key]:
                    data_batch[key][subkey] = data_batch[key][subkey].to(device, non_blocking=True)
            else:
                data_batch[key] = data_batch[key].to(device, non_blocking=True)

        # --- Warmup Logic ---
        if iteration < args.warmup_iters:
             if warmup_iterator is not None:
                 try:
                     data_batch = next(warmup_iterator)
                 except StopIteration:
                     warmup_iterator = iter(val_dataloader)
                     data_batch = next(warmup_iterator)

             # Check if we have segmentation for warmup
             warmup_seg = None
             if "warmup_segmentation" in data_batch["observations"]:
                 warmup_seg = data_batch["observations"]["warmup_segmentation"]
             elif "segmentation" in data_batch["observations"]:
                 warmup_seg = data_batch["observations"]["segmentation"]
                  
             if warmup_seg is None:
                 # Skip main training if warmup data is missing
                 pbar.update(1)
                 print("Missing seg")
                 continue

             if warmup_seg is not None:
                  obs_seq = data_batch["observations"]
                  
                  # Feature Extraction (Only Encoder)
                  _, _, keypoints, _ = agent.encode_obs(obs_seq, eval_mode=False)
                  
                  if keypoints is None:
                      pbar.update(1)
                      continue
                      
                  if keypoints is not None:
                        # Prepare inputs for Rigidity Loss
                        # keypoints: (B*T, Flat_Dim) -> (B*T, Flat_Dim) [Expected]
                        
                        # segmentation: (B, T, Cams, H, W) -> Flatten to (B*T, Cams, H, W)
                        B, T, C, H, W = warmup_seg.shape
                        flat_masks = warmup_seg.reshape(B*T, C, H, W)
                        
                        total_mask_loss, total_sep_loss, total_magnet_loss, total_dynamic_rigid_loss = agent.rigidity_loss_fn(keypoints, flat_masks, agent.id_to_kp_group)
                        
                        warmup_loss = total_mask_loss + total_sep_loss + total_magnet_loss + total_dynamic_rigid_loss

                        actions = data_batch["actions"] # Shape: (B, T, Action_Dim)
                        # Flatten actions to match keypoints: (B*T, Action_Dim)
                        target_action = actions[:, 0, :] # Shape: (256, 4)                            
                        # Calculate Ghost Loss
                        # Assumes agent.ghost_loss_fn is your ActionAwareGhostLoss module
                        #ghost_loss = agent.ghost_loss_fn(keypoints, target_action)
                        #warmup_loss = 100*ghost_loss
                        ghost_loss = torch.tensor([0.0])
                        optimizer.zero_grad()
                        if isinstance(warmup_loss, torch.Tensor) and warmup_loss.requires_grad:
                            warmup_loss.backward()
                            optimizer.step()
                            lr_scheduler.step()
                        else:
                            # If no loss (e.g. no valid keypoints/masks), just step to keep sync
                            lr_scheduler.step()
                        
                        pbar.set_postfix({"warmup_loss": warmup_loss.item() if isinstance(warmup_loss, torch.Tensor) else warmup_loss})
                        pbar.update(1)
                        
                        if args.track and iteration % args.log_freq == 0:
                            wandb.log({"pretrain/warmup_loss": warmup_loss.item() if isinstance(warmup_loss, torch.Tensor) else warmup_loss, 
                                       "pretrain/mask_loss": total_mask_loss.item() if isinstance(total_mask_loss, torch.Tensor) else total_mask_loss,
                                       "pretrain/sep_loss": total_sep_loss.item() if isinstance(total_sep_loss, torch.Tensor) else total_sep_loss,
                                       "pretrain/magnet_loss": total_magnet_loss.item() if isinstance(total_magnet_loss, torch.Tensor) else total_magnet_loss, 
                                       "pretrain/dynamic_rigid_loss": total_dynamic_rigid_loss.item() if isinstance(total_dynamic_rigid_loss, torch.Tensor) else total_dynamic_rigid_loss,
                                       "pretrain/ghost_loss": ghost_loss.item() if isinstance(ghost_loss, torch.Tensor) else ghost_loss}, step=iteration)
                        
                        ema.step(agent.parameters())
                        continue
        
        # --- End of Warmup Handling ---
        # Reset Scheduler if we just finished warmup
        if iteration == args.warmup_iters:
            print(f"Warmup finished after {args.warmup_iters} iterations. Resetting LR scheduler for main training.")
            # Re-initialize scheduler to give the full model (U-Net) a proper warmup
            lr_scheduler = get_scheduler(
                name="cosine",
                optimizer=optimizer,
                num_warmup_steps=500,
                num_training_steps=args.total_iters - args.warmup_iters,
            )
        # --------------------

        # Decay mask loss weight linearly
        if args.decay_mask_loss:
            decay_factor = max(0, 1.0 - (iteration / args.decay_end_iter))
            current_mask_loss_weight = args.mask_loss_weight * decay_factor
        else:
            current_mask_loss_weight = args.mask_loss_weight

        # GRADIENT ACCUMULATION with AMP
        # Split batch into micro-batches for memory efficiency
        optimizer.zero_grad()
        
        # Calculate micro-batch size
        micro_batch_size = args.batch_size // args.gradient_accumulation_steps
        accumulated_diff_loss = 0.0
        accumulated_rec_loss = 0.0
        
        last_tick = time.time()
        for accum_step in range(args.gradient_accumulation_steps):
            # Slice micro-batch
            start_idx = accum_step * micro_batch_size
            end_idx = start_idx + micro_batch_size
            
            micro_obs = {k: v[start_idx:end_idx] for k, v in data_batch["observations"].items()}
            micro_actions = data_batch["actions"][start_idx:end_idx]
            
            # Forward pass with AMP
            if args.use_amp:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    diff_loss, rec_loss = agent.compute_loss(
                        obs_seq=micro_obs,
                        action_seq=micro_actions,
                    )
                    # Scale losses by accumulation steps
                    total_loss = (diff_loss + current_mask_loss_weight * rec_loss) / args.gradient_accumulation_steps
                
                # Backward with gradient scaling
                scaler.scale(total_loss).backward()
            else:
                # Standard forward/backward without AMP
                diff_loss, rec_loss = agent.compute_loss(
                    obs_seq=micro_obs,
                    action_seq=micro_actions,
                )
                total_loss = (diff_loss + current_mask_loss_weight * rec_loss) / args.gradient_accumulation_steps
                total_loss.backward()
            
            # Accumulate losses for logging
            accumulated_diff_loss += diff_loss.item()
            # rec_loss might be a float or tensor depending on whether mask loss is used
            accumulated_rec_loss += rec_loss if isinstance(rec_loss, (int, float)) else rec_loss.item()
        
        timings["forward"] += time.time() - last_tick
        
        # Optimizer step (after accumulating all gradients)
        last_tick = time.time()
        if args.use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        
        lr_scheduler.step()  # step lr scheduler every batch
        timings["backward"] += time.time() - last_tick
        
        # Use accumulated losses for logging
        diff_loss = accumulated_diff_loss / args.gradient_accumulation_steps
        rec_loss = accumulated_rec_loss / args.gradient_accumulation_steps
        total_loss = diff_loss + current_mask_loss_weight * rec_loss

        # ema step
        last_tick = time.time()
        ema.step(agent.parameters())
        timings["ema"] += time.time() - last_tick

        # Evaluation
        evaluate_and_save_best(iteration)
        validate_offline(iteration)
        log_metrics(iteration)

        # Checkpoint
        if args.save_freq is not None and iteration % args.save_freq == 0:
            save_ckpt(base_log_path, str(iteration))
        pbar.update(1)
        pbar.set_postfix({"loss": total_loss})  # total_loss is already a float
        last_tick = time.time()

    evaluate_and_save_best(args.total_iters)
    log_metrics(args.total_iters)

    # --- Cross-Simulation Evaluation ---
    if args.env_id == "StackCube-v1":
        if "v1" in args.env_id:
            target_env_id = args.env_id.replace("v1", "v2")
        elif "v2" in args.env_id:
            target_env_id = args.env_id.replace("v2", "v1")
        else:
            target_env_id = None
            
        if target_env_id is not None:
            print(f"\n--- Starting Cross-Simulation Evaluation on {target_env_id} ---")
            try:
                # Create new evaluation environments
                cross_envs = make_eval_envs(
                    target_env_id,
                    args.num_eval_envs,
                    args.sim_backend,
                    env_kwargs,
                    other_kwargs,
                    video_dir=os.path.join(base_log_path, f"videos_{target_env_id}") if args.capture_video else None,
                    wrappers=[create_wrapper],
                )
                
                # Evaluate
                cross_metrics = evaluate(
                    args.num_eval_episodes, ema_agent, cross_envs, device, args.sim_backend
                )
                
                print(f"Cross-Eval {target_env_id}: Evaluated {len(cross_metrics['success_at_end'])} episodes")
                
                # Log metrics
                for k in cross_metrics.keys():
                    mean_val = np.mean(cross_metrics[k])
                    print(f"Cross-Eval {k}: {mean_val:.4f}")
                    if args.track and is_main_process:
                        import wandb
                        wandb.log({f"eval/cross_sim/{target_env_id}/{k}": mean_val}, step=args.total_iters)
                    writer.add_scalar(f"eval/cross_sim/{target_env_id}/{k}", mean_val, args.total_iters)
                
                # Save a video if possible (reuse existing logic if compatible or just skip for now)
                # log_best_video_to_wandb(args.total_iters, cross_metrics) # Might need adjustment for key names if dependent on env_id
                
                cross_envs.close()
                
            except Exception as e:
                print(f"Cross-simulation evaluation failed: {e}")
                import traceback
                traceback.print_exc()

    envs.close()
    writer.close()






