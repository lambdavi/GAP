import copy
from typing import Dict, List

import gymnasium as gym
import gymnasium.spaces.utils
import numpy as np
import torch
import sys
from scipy.ndimage import distance_transform_edt
from gymnasium.vector.utils import batch_space
import pdb
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils import common


def create_soft_mask(binary_mask, sigma=10):
    """
    binary_mask: 2D numpy array (0 or 1)
    sigma: controls how 'fuzzy' the blob is
    """
    # 1. Compute distance from the background (0)
    # This gives high values inside the object, increasing towards the center
    dist = distance_transform_edt(binary_mask)
    
    # 2. Normalize to 0-1 range based on the max width of the object
    if dist.max() > 0:
        dist = dist / dist.max()
        
    # 3. (Optional) Gaussian smoothness if you want a bell curve
    # Alternatively, just use the linear distance map
    soft_mask = np.exp(-(1 - dist)**2 / (2 * (sigma/100)**2))
    
    return soft_mask

class FlattenUnifiedObservationWrapper(gym.ObservationWrapper):
    """
    Unified observation wrapper that supports RGB, depth, and segmentation modes.
    Flattens observations into a dictionary with keys "rgb", "depth", "segmentation", and "state"

    Args:
        rgb (bool): Whether to include rgb images in the observation
        depth (bool): Whether to include depth images in the observation
        segmentation (bool): Whether to include segmentation images in the observation
        state (bool): Whether to include state data in the observation
        active_seg (bool): Whether to filter segmentation masks to only keep IDs 10-18 (excluding goal_region)
        soft_segmentation (bool): Whether to use soft segmentation masks (gaussian blobs) instead of binary masks
        goal_conditioning (bool): Whether to include goal conditioning
        eval_episodes (List): List of evaluation episodes for goal conditioning
        goal_images (List): List of goal images for goal conditioning

    Note that the returned observations will have "rgb", "depth", "segmentation", and "state" keys depending on the flags.
    """

    def __init__(self, env, rgb=True, depth=True, segmentation=True, binary_segmentation=False, mask_loss=False, state=True, include_velocity=True, active_seg=False, soft_segmentation=False,
                 goal_conditioning=False, eval_episodes=None, goal_images=None) -> None:
        self.base_env: BaseEnv = env.unwrapped
        super().__init__(env)
        self.include_rgb = rgb
        self.include_depth = depth
        self.include_segmentation = segmentation
        self.binary_segmentation = binary_segmentation
        self.include_state = state
        self.include_velocity = include_velocity
        self.active_seg = active_seg
        self.soft_segmentation = soft_segmentation
        self.goal_conditioning = goal_conditioning
        self.eval_episodes = eval_episodes
        self.goal_images = goal_images
        self.current_episode_idx = 0
        
        # check if rgb/depth/segmentation data exists in first camera's sensor data
        first_cam = next(iter(self.base_env._init_raw_obs["sensor_data"].values()))
        if "rgb" not in first_cam:
            self.include_rgb = False
        if "depth" not in first_cam:
            self.include_depth = False
        if "segmentation" not in first_cam or mask_loss:
            self.include_segmentation = False
        
        # DEBUG: Print initial keys in agent dict
        if "agent" in self.base_env._init_raw_obs:
            print(f"DEBUG FlattenUnified: keys in _init_raw_obs[agent]: {list(self.base_env._init_raw_obs['agent'].keys())}, include_velocity={self.include_velocity}")

        # Use deepcopy to avoid modifying the original _init_raw_obs which might be used by the base environment
        new_obs = self.observation(copy.deepcopy(self.base_env._init_raw_obs))
        self.base_env.update_obs_space(new_obs)
        self.observation_space = self.base_env.observation_space
        
 
        # Update observation space to include goal if goal conditioning is enabled
        if self.goal_conditioning:
            self._update_obs_space_for_goal()
    
    def _update_obs_space_for_goal(self):
        """Update observation space to include goal conditioning channels"""
        if hasattr(self.env, 'single_observation_space'):
            # For vectorized environments
            obs_space = self.env.single_observation_space
        else:
            # For single environments
            obs_space = self.env.observation_space
        
        # Add goal to observation space
        if 'segmentation' in obs_space:
            goal_segmentation_space = obs_space['segmentation']
            obs_space['goal'] = goal_segmentation_space
        elif 'rgb' in obs_space:
            goal_rgb_space = obs_space['rgb']
            obs_space['goal'] = goal_rgb_space
        
        # Update the observation space
        if hasattr(self.env, 'single_observation_space'):
            self.env.single_observation_space = obs_space
        else:
            self.env.observation_space = obs_space

    def reset(self, **kwargs):
        """Reset environment using original reset kwargs from dataset if goal conditioning is enabled"""
        if self.goal_conditioning and self.eval_episodes is not None and len(self.eval_episodes) > 0:
            # Get the reset kwargs from the original episode
            episode = self.eval_episodes[self.current_episode_idx % len(self.eval_episodes)]
            reset_kwargs = episode["reset_kwargs"]
            
            # Reset with original parameters (this ensures identical initial state)
            obs, info = self.env.reset(**reset_kwargs)
            
            # Move to next episode for next reset
            self.current_episode_idx += 1
            
            # Add goal conditioning to observations
            obs = self.observation(obs)
            
            return obs, info
        else:
            # Fallback to normal reset
            obs, info = self.env.reset(**kwargs)
            return self.observation(obs), info

    def observation(self, observation: Dict):
        sensor_data = observation.pop("sensor_data")
        del observation["sensor_param"]
        
        # Remove velocity from agent state if requested
        if not self.include_velocity and "agent" in observation:
            if "qvel" in observation["agent"]:
                # print("DEBUG: Removing qvel from agent observation")
                del observation["agent"]["qvel"]
            else:
                pass
                # print("DEBUG: qvel not found in agent observation")
        
        rgb_images = []
        depth_images = []
        segmentation_images = []
        for cam_data in sensor_data.values():
            if self.include_rgb:
                rgb_images.append(cam_data["rgb"])
            if self.include_depth:
                depth_images.append(cam_data["depth"])
            if self.include_segmentation:
                segmentation_images.append(cam_data["segmentation"])
        if len(rgb_images) > 0:
            rgb_images = torch.concat(rgb_images, axis=-1)
        if len(depth_images) > 0:
            depth_images = torch.concat(depth_images, axis=-1)
        if len(segmentation_images) > 0:
            segmentation_images = torch.concat(segmentation_images, axis=-1)
            # Apply segmentation filtering if active_seg is enabled
            if self.active_seg:
                # Filter segmentation masks to only keep IDs 10-18 (excluding goal_region)
                seg_mask = segmentation_images.clone()
                # Create a mask for valid segmentation IDs (10-18)
                valid_mask = ((seg_mask >= 10) & (seg_mask <= 15)) | (seg_mask >= 18)
                # Set invalid pixels to 0 (background)
                seg_mask[~valid_mask] = 0
                if self.binary_segmentation:
                    # Convert to binary mask (foreground vs background)
                    seg_mask = (seg_mask > 0).float()
                segmentation_images = seg_mask
        
        if self.soft_segmentation:
            # segmentation_images is (K, H, W) or (H, W)
            # We need to convert to numpy to use distance_transform_edt
            is_torch = isinstance(segmentation_images, torch.Tensor)
            if is_torch:
                seg_np = segmentation_images.cpu().numpy()
            else:
                seg_np = segmentation_images
            
            was_squeezed = False
            if seg_np.ndim == 2:
                seg_np = seg_np[:, :, None] # (H, W) -> (H, W, 1)
            elif seg_np.ndim == 4:
                # Handle case where shape is (1, H, W, K) or similar
                seg_np = seg_np.squeeze(0)
                was_squeezed = True
            
            # Assuming (H, W, K) layout from concat(axis=-1)
            H, W, K = seg_np.shape
            # print(f"DEBUG: Soft Seg Input Shape: {seg_np.shape}")
            soft_seg = np.zeros_like(seg_np, dtype=np.float32)
            
            for k in range(K):
                bin_mask = (seg_np[..., k] > 0).astype(np.uint8)
                if bin_mask.max() > 0:
                    soft_seg[..., k] = create_soft_mask(bin_mask)
            
            if is_torch:
                segmentation_images = torch.from_numpy(soft_seg).to(segmentation_images.device)
            else:
                segmentation_images = soft_seg
                
            if was_squeezed:
                if is_torch:
                    segmentation_images = segmentation_images.unsqueeze(0)
                else:
                    segmentation_images = segmentation_images[None, ...]

        # flatten the rest of the data which should just be state data
        observation = common.flatten_state_dict(
            observation, use_torch=True, device=self.base_env.device
        )
        ret = dict()
        if self.include_state:
            ret["state"] = observation
        if self.include_rgb:
            ret["rgb"] = rgb_images
        if self.include_depth:
            ret["depth"] = depth_images
        if self.include_segmentation:
            ret["segmentation"] = segmentation_images
        
        # Add goal conditioning if enabled
        if self.goal_conditioning and self.goal_images is not None and len(self.goal_images) > 0:
            goal_idx = (self.current_episode_idx - 1) % len(self.goal_images)
            goal = self.goal_images[goal_idx]  # This should be a single image (C, H, W)
            goal = goal.unsqueeze(0).permute(0, 2, 3, 1) # (1, C, H, W) -> (1, H, W, C)
            ret["goal"] = goal
        
        return ret


class FlattenObservationWrapper(gym.ObservationWrapper):
    """
    Flattens the observations into a single vector
    """

    def __init__(self, env) -> None:
        super().__init__(env)
        self.base_env.update_obs_space(
            common.flatten_state_dict(self.base_env._init_raw_obs)
        )

    @property
    def base_env(self) -> BaseEnv:
        return self.env.unwrapped

    def observation(self, observation):
        return common.flatten_state_dict(observation, use_torch=True)


class FlattenActionSpaceWrapper(gym.ActionWrapper):
    """
    Flattens the action space. The original action space must be spaces.Dict
    """

    def __init__(self, env) -> None:
        super().__init__(env)
        self._orig_single_action_space = copy.deepcopy(
            self.base_env.single_action_space
        )
        self.single_action_space = gymnasium.spaces.utils.flatten_space(
            self.base_env.single_action_space
        )
        if self.base_env.num_envs > 1:
            self.action_space = batch_space(
                self.single_action_space, n=self.base_env.num_envs
            )
        else:
            self.action_space = self.single_action_space

    @property
    def base_env(self) -> BaseEnv:
        return self.env.unwrapped

    def action(self, action):
        if (
            self.base_env.num_envs == 1
            and action.shape == self.single_action_space.shape
        ):
            action = common.batch(action)

        # TODO (stao): This code only supports flat dictionary at the moment
        unflattened_action = dict()
        start, end = 0, 0
        for k, space in self._orig_single_action_space.items():
            end += space.shape[0]
            unflattened_action[k] = action[:, start:end]
            start += space.shape[0]
        return unflattened_action
