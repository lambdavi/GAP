import sys
import diffusion_policy.huggingface_hub_compat  # noqa: F401
import os
import pathlib
import click
import hydra
import torch
import dill
import cv2
import numpy as np
import tqdm
from torch.utils.data import DataLoader
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.common.pytorch_util import dict_apply
import matplotlib.cm as cm
import matplotlib.pyplot as plt

# Function to get keypoints
def get_keypoints(policy, batch):
    with torch.no_grad():
        # normalize
        nobs = policy.normalizer.normalize(batch['obs'])
        rgb_keys = policy.obs_encoder.rgb_keys
        
        keypoints_list = []
        
        for key in rgb_keys:
            img_seq = nobs[key] # (B, T, C, H, W)
            # Flatten (B, T) -> (B*T)
            if img_seq.dim() == 5:
                img = img_seq.flatten(0, 1)
            else:
                img = img_seq
            
            # Resolve model
            if hasattr(policy.obs_encoder, 'key_model_map'):
                if 'rgb' in policy.obs_encoder.key_model_map:
                    rgb_model = policy.obs_encoder.key_model_map['rgb']
                else:
                    if key not in policy.obs_encoder.key_model_map:
                        continue
                    rgb_model = policy.obs_encoder.key_model_map[key]
            else:
                # Fallback if no key_model_map (e.g. single encoder?)
                rgb_model = policy.obs_encoder

                
            # Run
            try:
                ret = rgb_model(img, return_heatmaps=True)
            except Exception as e:
                # print(f"Error executing model for {key}: {e}")
                continue
            
            if len(ret) >= 2:
                kps = ret[1] # (BT, K*2) or (BT, K, 2)
                print(f"DEBUG: Key {key}, kps shape {kps.shape}, sum {kps.sum().item()}")
                if kps.dim() == 2:
                    K = kps.shape[1] // 2
                    kps = kps.view(kps.shape[0], K, 2)
                keypoints_list.append(kps)
            else:
                continue

        if not keypoints_list:
            return None, rgb_keys
            
        # Stack: list of (BT, K, 2) -> (N, BT, K, 2) -> (BT, N, K, 2)
        keypoints_reshaped = torch.stack(keypoints_list, dim=0).transpose(0, 1)
        return keypoints_reshaped, rgb_keys

@click.command()
@click.option('-c', '--checkpoint', required=True, help='Path to .ckpt file')
@click.option('-o', '--output', required=True, help='Output video path (e.g. viz.mp4)')
@click.option('-d', '--device', default='cuda:0')
@click.option('--batch_size', default=16)
@click.option('--steps', default=50, help="Number of batches to visualize")
@click.option('--dataset_path', default=None, help='Override dataset path')
@click.option('--resize', default=4.0, help="Resize factor for visualization (default 4x)")
def main(checkpoint, output, device, batch_size, steps, dataset_path, resize):
    
    # load checkpoint
    payload = torch.load(open(checkpoint, 'rb'), pickle_module=dill)
    cfg = payload['cfg']
    
    # Overrides for viz
    if dataset_path is not None:
        cfg.task.dataset.dataset_path = dataset_path
        
    cfg.dataloader.shuffle = False 
    cfg.dataloader.num_workers = 0 
    cfg.dataloader.batch_size = batch_size
    
    # Remove segmentation keys from shape_meta to avoid loading them
    if 'shape_meta' in cfg.task.dataset:
        if 'obs' in cfg.task.dataset.shape_meta:
            from omegaconf import OmegaConf
            OmegaConf.set_struct(cfg, False) # Allow modification
            obs_meta = cfg.task.dataset.shape_meta.obs
            keys_to_remove = [k for k in obs_meta.keys() if 'segmentation' in k]
            for k in keys_to_remove:
                print(f"Removing {k} from shape_meta to avoid loading mismatch")
                del obs_meta[k]

    # Instantiate workspace
    cls = hydra.utils.get_class(cfg._target_)
    # Workspace init usually requires output_dir
    workspace = cls(cfg, output_dir=os.path.dirname(output))
    
    # Custom loading to handle pos_grid mismatch
    # workspace.load_payload(payload, exclude_keys=None, include_keys=None, strict=False)
    
    # Manual load loop to handle size mismatches
    exclude_keys = tuple()
    include_keys = payload['pickles'].keys()
    
    for key, value in payload['state_dicts'].items():
        if key not in exclude_keys:
            if key == 'optimizer':
                print("Skipping optimizer load for visualization.")
                continue

            target_obj = workspace.__dict__[key]
            
            # Check if it is an nn.Module (supports strict=False)
            is_module = isinstance(target_obj, torch.nn.Module)
            
            if is_module:
                 current_state = target_obj.state_dict()
                 filtered_value = {}
                 for k, v in value.items():
                    if k in current_state:
                        # Check shape only if both are tensors
                        curr_v = current_state[k]
                        if hasattr(v, 'shape') and hasattr(curr_v, 'shape'):
                             if v.shape != curr_v.shape:
                                print(f"Skipping key {key}.{k} due to shape mismatch: ckpt {v.shape} vs model {curr_v.shape}")
                                continue
                    filtered_value[k] = v
                 target_obj.load_state_dict(filtered_value, strict=False)
            else:
                # E.g. scaler or other utilities. Try best effort.
                try:
                   target_obj.load_state_dict(value)
                except Exception as e:
                   print(f"Warning: Failed to load {key}: {e}")
            
    for key in include_keys:
        if key in payload['pickles']:
            workspace.__dict__[key] = dill.loads(payload['pickles'][key])
    
    # Get policy
    policy = workspace.model
    if cfg.training.get('use_ema', False):
        policy = workspace.ema_model
    
    device = torch.device(device)
    policy.to(device)
    policy.eval()
    
    # Load dataset
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    dataloader = DataLoader(dataset, **cfg.dataloader)
    
    # Video writer setup
    video_writer = None
    
    cmap = cm.get_cmap('gist_ncar')
    
    print(f"Starting visualization for {steps} batches...")
    
    with tqdm.tqdm(dataloader, total=steps) as pbar:
        for i, batch in enumerate(pbar):
            if i >= steps:
                break
                
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            
            kps, rgb_keys = get_keypoints(policy, batch) # (BT, N, K, 2)
            if kps is None:
                continue
                
            # Helper to get raw images
            raw_imgs_list = []
            for key in rgb_keys:
                imgs = batch['obs'][key] # (B, T, C, H, W)
                if imgs.dim() == 5:
                    imgs = imgs.flatten(0, 1) # (BT, C, H, W)
                raw_imgs_list.append(imgs)
            
            # Iterate over BT
            BT = kps.shape[0]
            for idx in range(BT):
                
                N = len(rgb_keys)
                # Matches workspace visualization size logic: (4*N, 4)
                fig, axes = plt.subplots(1, N, figsize=(4*N, 4), squeeze=False)
                
                for cam_idx, key in enumerate(rgb_keys):
                    ax = axes[0, cam_idx]
                    
                    # Get image (C, H, W)
                    img_tensor = raw_imgs_list[cam_idx][idx]
                    img_np = img_tensor.detach().cpu().permute(1, 2, 0).numpy() # (H, W, C)
                    
                    # Workspace logic: clip and scale if needed
                    # "Background Image (Raw / Un-normalized for display)"
                    if img_np.max() > 1.1:
                        img_np = img_np / 255.0
                    img_np = np.clip(img_np, 0, 1)
                    
                    ax.imshow(img_np)
                    ax.set_title(key)
                    ax.axis('off')

                    # Draw KPs
                    # kps[idx, cam_idx] -> (K, 2) in [-1, 1]
                    frame_kps = kps[idx, cam_idx].detach().cpu().numpy()
                    H, W = img_np.shape[:2]
                    K = frame_kps.shape[0]
                    
                    for k in range(K):
                        kx, ky = frame_kps[k]
                        # Map [-1, 1] to [0, W]
                        cx = (kx + 1) / 2 * W
                        cy = (ky + 1) / 2 * H
                        
                        color = cmap(k / max(K, 1))
                        # Markers: +, size 10, width 2
                        ax.plot(cx, cy, marker='+', color=color, markersize=10, markeredgewidth=2)
                        ax.text(cx+2, cy+2, str(k), color=color, fontsize=8, fontweight='bold')
                
                plt.tight_layout()
                fig.canvas.draw()
                
                # Convert to numpy buffer (H_fig, W_fig, 3)
                img_data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
                img_data = img_data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
                plt.close(fig)
                
                # Resize if requested (on the final matplotlib render)
                if resize != 1.0:
                    img_data = cv2.resize(img_data, (0, 0), fx=resize, fy=resize, interpolation=cv2.INTER_LINEAR)

                # Convert RGB to BGR for VideoWriter
                img_bgr = cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR)
                
                # Check video writer
                if video_writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    h, w = img_bgr.shape[:2]
                    video_writer = cv2.VideoWriter(output, fourcc, 10.0, (w, h))
                
                video_writer.write(img_bgr)
                
    if video_writer:
        video_writer.release()
        print(f"Saved video to {output}")
    else:
        print("No video saved (maybe no keypoints found or empty batches?)")

if __name__ == "__main__":
    main()
