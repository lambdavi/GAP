if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import os
import hydra
import torch
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
import shutil
import dill
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.common.lr_scheduler import get_scheduler

OmegaConf.register_new_resolver("eval", eval, replace=True)

# rgb_model(..., return_heatmaps=True) returns plottable (B, N*K, 2) keypoints for these strategies.
RGB_SPATIAL_KEYPOINT_VIZ_STRATEGIES = frozenset(("vanilla",))


class TrainDiffusionUnetImageWorkspace(BaseWorkspace):
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        # set seed
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        
        if cfg.task.name in ["tool_hang_image", "tool_hang"]:
            cfg.policy.obs_encoder.resize_shape = [84, 84]
        # configure model
        self.model: DiffusionUnetImagePolicy = hydra.utils.instantiate(cfg.policy)

        self.ema_model: DiffusionUnetImagePolicy = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)

        # configure training state
        self.optimizer = hydra.utils.instantiate(
            cfg.optimizer, params=self.model.parameters())

        # configure training state
        self.global_step = 0
        self.epoch = 0
        self.best_test_mean_score = -float('inf')
        self.best_saved_test_mean_score = -float('inf')

        if cfg.training.get('pretrained_obs_encoder_checkpoint'):
            self.load_pretrained_encoder(cfg.training.pretrained_obs_encoder_checkpoint)

    def _check_gap_ckpt_compat(self, ckpt_cfg):
        """A GAP checkpoint must match the policy encoder's backbone and input resolution."""
        rgb_cfg = self.cfg.policy.obs_encoder.get('rgb_model') or {}
        getter = str(rgb_cfg.get('_target_', ''))
        name = str(rgb_cfg.get('name', ''))
        if 'vc1' in getter:
            policy_vision = 'vc1'
        elif 'dino' in getter:
            policy_vision = 'dino_v2_s' if name.endswith(('v2s', 'v2_s')) else ('dino_v2' if 'v2' in name else 'dino_v3')
        else:
            policy_vision = None
        ckpt_vision = ckpt_cfg.get('vision_model')
        if policy_vision and ckpt_vision and ckpt_vision != policy_vision:
            raise RuntimeError(
                f"GAP checkpoint was pre-trained with vision_model={ckpt_vision!r} but the policy "
                f"uses {policy_vision!r} ({getter}:{name}). Use matching backbones.")
        ckpt_size = ckpt_cfg.get('vit_input_size')
        policy_size = rgb_cfg.get('vit_input_size', 128)
        if ckpt_size is not None and ckpt_size != policy_size:
            raise RuntimeError(
                f"GAP checkpoint was pre-trained with vit_input_size={ckpt_size} but the policy "
                f"uses vit_input_size={policy_size}. Use the same input resolution.")

    def load_pretrained_encoder(self, checkpoint_path):
        import dill
        print(f"Loading pretrained encoder from {checkpoint_path}")
        import sys
        repo_root = str(pathlib.Path(__file__).resolve().parents[3])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from gap.hub import resolve_checkpoint
        checkpoint_path = pathlib.Path(resolve_checkpoint(checkpoint_path))
        payload = torch.load(checkpoint_path.open('rb'), pickle_module=dill)
        
        encoder_state_dict = dict()
        
        # Handle different checkpoint formats
        if 'state_dicts' in payload and 'model' in payload['state_dicts']:
            # Diffusion policy checkpoint format
            print("Detected diffusion policy checkpoint format")
            pretrained_state_dict = payload['state_dicts']['model']
            prefix = 'obs_encoder.'
            for k, v in pretrained_state_dict.items():
                if k.startswith(prefix):
                    encoder_state_dict[k[len(prefix):]] = v
        
        elif 'visual_encoder' in payload:
            # GAP shared pretrain checkpoint (gap/trainer.py)
            print("Detected GAP pretrain checkpoint format")
            self._check_gap_ckpt_compat(payload.get('cfg') or {})
            ve_sd = payload['visual_encoder']
            if hasattr(self.model.obs_encoder, 'rgb_model'):
                # Multi-view GAP encoder (MultiViewWrapperAdvSplit) shared across RGB cameras
                encoder_state_dict = {f"rgb_model.{k}": v for k, v in ve_sd.items()}
            elif hasattr(self.model.obs_encoder, 'key_model_map') and 'rgb' in self.model.obs_encoder.key_model_map:
                encoder_state_dict = {f"key_model_map.rgb.{k}": v for k, v in ve_sd.items()}
            else:
                encoder_state_dict = ve_sd
            print(f"Extracted {len(encoder_state_dict)} encoder parameters from 'visual_encoder'")

        elif 'agent' in payload or 'ema_agent' in payload:
            # Maniskill (train_sphere_fix.py) checkpoint format
            print("Detected Maniskill checkpoint format")
            # Prefer ema_agent if available, otherwise use agent
            agent_key = 'ema_agent' if 'ema_agent' in payload else 'agent'
            pretrained_state_dict = payload[agent_key]
            
            # Extract visual_encoder params and map to obs_encoder
            prefix = 'visual_encoder.'
            for k, v in pretrained_state_dict.items():
                if k.startswith(prefix):
                    # Remove 'visual_encoder.' prefix
                    new_key = k[len(prefix):]
                    
                    # Map 'backbones.0.' or 'backbone.' to temporary rgb_backbone format
                    # The Maniskill encoder has structure: visual_encoder.backbones.0.*
                    # The diffusion policy has: obs_encoder.key_model_map.<camera>.* 
                    if new_key.startswith('backbones.'):
                        # Extract backbone index and rest of key
                        # e.g., 'backbones.0.conv1.weight' -> 'conv1.weight'
                        parts = new_key.split('.', 2)  # ['backbones', '0', 'conv1.weight']
                        if len(parts) >= 3:
                            backbone_idx = parts[1]
                            rest_of_key = parts[2]
                            # For now, only use the first backbone (index 0)
                            # Multi-camera Maniskill -> multi-camera robomimic not yet supported
                            if backbone_idx == '0':
                                new_key = 'rgb_backbone.' + rest_of_key
                            else:
                                continue  # Skip other backbones for now
                        else:
                            continue  # Skip invalid keys
                    elif new_key.startswith('backbone.'):
                        # Legacy format if someone uses single backbone (not ModuleList)
                        new_key = 'rgb_backbone.' + new_key[len('backbone.'):]
                    else:
                        # Keep other visual_encoder keys as-is (e.g., pooling layers)
                        # These might not map and will show as unexpected, which is fine
                        pass
                    
                    encoder_state_dict[new_key] = v
            
            print(f"Extracted {len(encoder_state_dict)} encoder parameters from '{agent_key}'")
        
        else:
            raise ValueError(
                "Unrecognized checkpoint format. Expected 'state_dicts.model', "
                "'visual_encoder', or 'agent'/'ema_agent' keys in checkpoint."
            )
        
        
        if len(encoder_state_dict) == 0:
            raise ValueError("No encoder weights found in checkpoint!")
        
        # Smart Loading for Key Mismatches (e.g. 'rgb' -> 'agentview_image')
        loaded_keys = list(encoder_state_dict.keys())
        model_keys = list(self.model.obs_encoder.state_dict().keys())
        
        def get_cam_name(key):
            parts = key.split('.')
            if len(parts) > 1 and parts[0] == 'key_model_map':
                return parts[1]
            elif len(parts) > 1 and parts[0] == 'rgb_backbone':
                # Handle Maniskill format which uses 'rgb_backbone' instead of key_model_map
                return 'rgb'
            return None

        loaded_cams = set(filter(None, [get_cam_name(k) for k in loaded_keys]))
        target_cams = set(filter(None, [get_cam_name(k) for k in model_keys]))
        
        print(f"Checkpoint cameras: {loaded_cams}")
        print(f"Target cameras: {target_cams}")
        
        # If we have exactly one source camera (e.g. 'rgb') and multiple targets
        if len(loaded_cams) == 1:
            src_cam = list(loaded_cams)[0]
            # If src_cam is not in targets, we need to map
            if src_cam not in target_cams:
                print(f"Remapping weights from '{src_cam}' to {target_cams}")
                new_state_dict = encoder_state_dict.copy()
                
                # Remove the old keys
                keys_to_remove = [k for k in new_state_dict if get_cam_name(k) == src_cam]
                src_weights = {k: new_state_dict.pop(k) for k in keys_to_remove}
                
                # Populate new keys for each target cam
                for tgt_cam in target_cams:
                    for key, val in src_weights.items():
                        # Handle both formats
                        if 'rgb_backbone.' in key:
                            new_key = key.replace('rgb_backbone.', f'key_model_map.{tgt_cam}.')
                        else:
                            new_key = key.replace(f"key_model_map.{src_cam}", f"key_model_map.{tgt_cam}")
                        new_state_dict[new_key] = val
                
                encoder_state_dict = new_state_dict
        elif len(loaded_cams) > 1 and loaded_cams != target_cams:
            print(f"Cameras do not match exactly. Attempting heuristic mapping...")
            
            new_state_dict = encoder_state_dict.copy()
            
            # Helper to rename keys
            def rename_cam_keys(src, tgt, state_dict):
                print(f"Mapping '{src}' -> '{tgt}'")
                keys_list = list(state_dict.keys())
                for k in keys_list:
                    if get_cam_name(k) == src:
                        val = state_dict.pop(k)
                        # Handle both formats
                        if 'rgb_backbone.' in k:
                            new_key = k.replace('rgb_backbone.', f'key_model_map.{tgt}.')
                        else:
                            new_key = k.replace(f"key_model_map.{src}", f"key_model_map.{tgt}")
                        state_dict[new_key] = val

            used_src = set()
            used_tgt = set()
            
            # 1. Exact Matches
            for cam in loaded_cams:
                if cam in target_cams:
                    used_src.add(cam)
                    used_tgt.add(cam)
            
            remaining_src = sorted(list(loaded_cams - used_src))
            remaining_tgt = sorted(list(target_cams - used_tgt))

            # 2. Heuristic: "eye" <-> "eye" (Prioritize specific parts)
            for src in list(remaining_src):
                if "eye" in src:
                    match = next((t for t in remaining_tgt if "eye" in t), None)
                    if match:
                        rename_cam_keys(src, match, new_state_dict)
                        remaining_src.remove(src)
                        remaining_tgt.remove(match)

            # 3. Heuristic: "agent" <-> "view" (User request)
            for src in list(remaining_src):
                if "agent" in src:
                    match = next((t for t in remaining_tgt if "view" in t), None)
                    if match:
                        rename_cam_keys(src, match, new_state_dict)
                        remaining_src.remove(src)
                        remaining_tgt.remove(match)

            encoder_state_dict = new_state_dict

        # Filter out size-mismatched parameters (e.g., pos_grid from spatial softmax)
        model_state = self.model.obs_encoder.state_dict()
        filtered_state_dict = {}
        size_mismatches = []
        
        for key, value in encoder_state_dict.items():
            if key in model_state:
                if value.shape == model_state[key].shape:
                    filtered_state_dict[key] = value
                else:
                    size_mismatches.append(f"{key}: checkpoint {value.shape} vs model {model_state[key].shape}")
            else:
                # Key not in model, will show as unexpected
                filtered_state_dict[key] = value
        
        if size_mismatches:
            print(f"Skipping {len(size_mismatches)} parameters with size mismatches:")
            for mismatch in size_mismatches:
                print(f"  - {mismatch}")
        
        # Load into model
        missing, unexpected = self.model.obs_encoder.load_state_dict(filtered_state_dict, strict=False)
        n_bb = sum("backbone" in k for k in missing)
        print(f"Loaded pretrained encoder into model. Missing: {len(missing)} ({n_bb} frozen backbone weights, loaded from the backbone itself), "
              f"other missing: {[k for k in missing if 'backbone' not in k][:5]}, unexpected: {list(unexpected)[:5]}")

        if 'visual_encoder' in payload:
            # A GAP checkpoint must initialize every adapter weight; never skip silently.
            missing_adapter = [k for k in missing if 'backbone' not in k and k != '_dummy_variable']
            if size_mismatches or missing_adapter or unexpected:
                raise RuntimeError(
                    "GAP checkpoint does not match the obs encoder. "
                    f"Size mismatches: {size_mismatches[:5]}; missing adapter keys: {missing_adapter[:5]}; "
                    f"unexpected keys: {list(unexpected)[:5]}. Check that rgb_model (backbone, num keypoints, "
                    "fusion) matches the GAP pre-training config."
                )
        
        # Load into EMA model if it exists
        if self.ema_model is not None:
            missing, unexpected = self.ema_model.obs_encoder.load_state_dict(filtered_state_dict, strict=False)
            print(f"Loaded pretrained encoder into EMA model. Missing: {len(missing)}, unexpected: {len(unexpected)}")

    def visualize_keypoints(self, batch):
        import matplotlib.pyplot as plt
        import numpy as np
        import cv2

        # Access policy components
        policy = self.model
        if self.cfg.training.use_ema:
            policy = self.ema_model

        policy.eval()
        with torch.no_grad():
            nobs = policy.normalizer.normalize(batch['obs'])
            rgb_keys = policy.obs_encoder.rgb_keys

            keypoints_list = []
            heatmaps_list = []

            if hasattr(policy.obs_encoder, "rgb_model"):
                imgs = []
                for key in rgb_keys:
                    img_seq = nobs[key]
                    imgs.append(img_seq.flatten(0, 1) if img_seq.dim() == 5 else img_seq)
                if len(imgs) == 0:
                    return {}

                stacked = torch.cat(imgs, dim=1)
                try:
                    ret = policy.obs_encoder.rgb_model(stacked, return_heatmaps=True)
                except TypeError:
                    return {}

                if len(ret) < 2:
                    return {}
                kps_all = ret[1]
                if kps_all.dim() == 2:
                    kps_all = kps_all.view(kps_all.shape[0], -1, 2)
                if kps_all.dim() != 3 or kps_all.shape[-1] != 2:
                    return {}

                n_cam = len(rgb_keys)
                total_k = kps_all.shape[1]
                if n_cam <= 0 or (total_k % n_cam) != 0:
                    return {}
                k_per_cam = total_k // n_cam
                kps_split = kps_all.view(kps_all.shape[0], n_cam, k_per_cam, 2)
                for cam_idx in range(n_cam):
                    keypoints_list.append(kps_split[:, cam_idx])

                if len(ret) >= 3 and ret[2] is not None:
                    hm_all = ret[2]
                    if hm_all.dim() == 3:
                        hm_all = hm_all.unsqueeze(1)
                    if hm_all.dim() == 4:
                        total_hm_k = hm_all.shape[1]
                        if total_hm_k % n_cam == 0:
                            hm_per_cam = total_hm_k // n_cam
                            hm_split = hm_all.view(
                                hm_all.shape[0], n_cam, hm_per_cam, hm_all.shape[2], hm_all.shape[3]
                            )
                            for cam_idx in range(n_cam):
                                heatmaps_list.append(hm_split[:, cam_idx])
            else:
                return {}

            if not keypoints_list:
                return {}

            keypoints_reshaped = torch.stack(keypoints_list, dim=0).transpose(0, 1)
            if batch['obs'][rgb_keys[0]].dim() == 5:
                target_idx = batch['obs'][rgb_keys[0]].shape[1] - 1
            else:
                target_idx = 0

            n_cams = len(rgb_keys)
            fig, axes = plt.subplots(1, n_cams, figsize=(4 * n_cams, 4), squeeze=False)
            for i, key in enumerate(rgb_keys):
                ax = axes[0, i]
                raw_img = batch['obs'][key][0, -1].detach().cpu()
                raw_img = raw_img.permute(1, 2, 0).numpy()
                if raw_img.max() > 1.1:
                    raw_img = raw_img / 255.0
                raw_img = np.clip(raw_img, 0, 1)

                h_img, w_img = raw_img.shape[:2]
                ax.imshow(raw_img)
                ax.set_title(key)
                ax.axis('off')

                if len(heatmaps_list) == n_cams:
                    hm = heatmaps_list[i][target_idx].detach().cpu()
                    if hm.dim() == 3 and hm.shape[0] > 0:
                        hm = hm.float().mean(dim=0).numpy()
                        hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
                        hm = cv2.resize(hm, (w_img, h_img))
                        ax.imshow(hm, cmap="magma", alpha=0.42)

                kps = keypoints_reshaped[target_idx, i].detach().cpu().numpy()
                k_count = kps.shape[0]
                import matplotlib.cm as cm
                cmap = cm.get_cmap('gist_ncar')

                for k in range(k_count):
                    kx, ky = kps[k]
                    cx = (kx + 1) / 2 * w_img
                    cy = (ky + 1) / 2 * h_img
                    color = cmap(k / max(k_count, 1))
                    ax.plot(cx, cy, marker='+', color=color, markersize=10, markeredgewidth=2)
                    ax.text(cx + 2, cy + 2, str(k), color=color, fontsize=8, fontweight='bold')

            plt.tight_layout()
            fig.canvas.draw()
            img_data = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            plt.close(fig)
            return {'keypoints': img_data}

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        # resume training
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                print(f"Resuming from checkpoint {lastest_ckpt_path}")
                self.load_checkpoint(path=lastest_ckpt_path)

        # configure dataset
        dataset: BaseImageDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseImageDataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()

        # configure validation dataset
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        # configure lr scheduler
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs) \
                    // cfg.training.gradient_accumulate_every,
            # pytorch assumes stepping LRScheduler every epoch
            # however huggingface diffusers steps it every batch
            last_epoch=self.global_step-1
        )

        # configure ema
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(
                cfg.ema,
                model=self.ema_model)

        # configure env
        env_runner: BaseImageRunner
        env_runner = hydra.utils.instantiate(
            cfg.task.env_runner,
            output_dir=self.output_dir)
        assert isinstance(env_runner, BaseImageRunner)

        # append seed to wandb run name
        if 'seed' in cfg.training:
            cfg.logging.name = f"{cfg.max_train_episodes}_{cfg.logging.name}_seed{cfg.training.seed}"
        # configure logging
        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging
        )
        wandb.config.update(
            {
                "output_dir": self.output_dir,
            }
        )

        # configure checkpoint
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        # device transfer
        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        # configure amp
        use_amp = cfg.training.get("use_amp", False)
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        # save batch for sampling
        train_sampling_batch = None

        if cfg.training.debug:
            cfg.training.num_epochs = 2
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 1
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1

        # training loop
        log_path = os.path.join(self.output_dir, 'logs.json.txt')
        with JsonLogger(log_path) as json_logger:
            for local_epoch_idx in range(cfg.training.num_epochs):
                step_log = dict()
                # ========= train for this epoch ==========
                if cfg.training.freeze_encoder:
                    self.model.obs_encoder.eval()
                    self.model.obs_encoder.requires_grad_(False)

                train_losses = list()
                with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}", 
                        leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        # device transfer
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        if train_sampling_batch is None:
                            train_sampling_batch = batch

                        # compute loss
                        with torch.cuda.amp.autocast(enabled=use_amp):
                            raw_loss = self.model.compute_loss(batch)
                            loss = raw_loss / cfg.training.gradient_accumulate_every
                        scaler.scale(loss).backward()

                        # step optimizer
                        if self.global_step % cfg.training.gradient_accumulate_every == 0:
                            scaler.step(self.optimizer)
                            scaler.update()
                            self.optimizer.zero_grad()
                            lr_scheduler.step()
                        
                        # update ema
                        if cfg.training.use_ema:
                            ema.step(self.model)

                        # logging
                        raw_loss_cpu = raw_loss.item()
                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                        train_losses.append(raw_loss_cpu)
                        step_log = {
                            'train_loss': raw_loss_cpu,
                            'global_step': self.global_step,
                            'epoch': self.epoch,
                            'lr': lr_scheduler.get_last_lr()[0]
                        }

                        
                        is_last_batch = (batch_idx == (len(train_dataloader)-1))
                        log_every = 50
                        if not is_last_batch:
                            if self.global_step % log_every == 0:
                            # log of last step is combined with validation and rollout
                                wandb_run.log(step_log, step=self.global_step)
                                json_logger.log(step_log)
                                self.global_step += 1

                        if (cfg.training.max_train_steps is not None) \
                            and batch_idx >= (cfg.training.max_train_steps-1):
                            break

                # at the end of each epoch
                # replace train_loss with epoch average
                train_loss = np.mean(train_losses)
                step_log['train_loss'] = train_loss

                # ========= eval for this epoch ==========
                policy = self.model
                if cfg.training.use_ema:
                    policy = self.ema_model
                policy.eval()

                # run rollout
                if (self.epoch > 0) and ((self.epoch % cfg.training.rollout_every) == 0 or (self.epoch == cfg.training.num_epochs - 1)):
                    runner_log = env_runner.run(policy)
                    # log all
                    step_log.update(runner_log)

                    if 'test/mean_score' in runner_log:
                        self.best_test_mean_score = max(self.best_test_mean_score, runner_log['test/mean_score'])



                # run validation
                if (self.epoch % cfg.training.val_every) == 0 or (self.epoch == cfg.training.num_epochs - 1):
                    with torch.no_grad():
                        val_losses = list()
                        with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}", 
                                leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                            for batch_idx, batch in enumerate(tepoch):
                                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                loss = self.model.compute_loss(batch)
                                val_losses.append(loss)
                                if (cfg.training.max_val_steps is not None) \
                                    and batch_idx >= (cfg.training.max_val_steps-1):
                                    break
                        if len(val_losses) > 0:
                            val_loss = torch.mean(torch.tensor(val_losses)).item()
                            # log epoch average validation loss
                            step_log['val_loss'] = val_loss

                # run diffusion sampling on a training batch
                if (self.epoch % cfg.training.sample_every) == 0 or (self.epoch == cfg.training.num_epochs - 1):
                    with torch.no_grad():
                        # sample trajectory from training set, and evaluate difference
                        batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                        obs_dict = batch['obs']
                        gt_action = batch['action']
                        
                        result = policy.predict_action(obs_dict)
                        pred_action = result['action_pred']
                        mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                        step_log['train_action_mse_error'] = mse.item()
                        del batch
                        del obs_dict
                        del gt_action
                        del result
                        del pred_action
                        del mse
                
                # checkpoint
                if (self.epoch % cfg.training.checkpoint_every) == 0 or (self.epoch == cfg.training.num_epochs - 1):
                    # checkpointing
                    if cfg.checkpoint.save_last_ckpt:
                        current_test_mean_score = step_log.get('test/mean_score')
                        should_save_best_last_ckpt = (
                            current_test_mean_score is not None
                            and current_test_mean_score > self.best_saved_test_mean_score
                        )
                        if should_save_best_last_ckpt:
                            self.save_checkpoint()
                            self.best_saved_test_mean_score = current_test_mean_score
                    if cfg.checkpoint.save_last_snapshot:
                        self.save_snapshot()

                    # sanitize metric names
                    metric_dict = dict()
                    for key, value in step_log.items():
                        new_key = key.replace('/', '_')
                        metric_dict[new_key] = value
                    
                    # We can't copy the last checkpoint here
                    # since save_checkpoint uses threads.
                    # therefore at this point the file might have been empty!
                    # Only try to save topk checkpoint if monitor_key is in the log
                    if cfg.checkpoint.topk.monitor_key in metric_dict:
                        topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)

                        if topk_ckpt_path is not None:
                            self.save_checkpoint(path=topk_ckpt_path)
                    else:
                        pass
                        # print(f"Warning: monitor_key {cfg.checkpoint.topk.monitor_key} not in metrics. Skipping topk checkpoint.")
            
                    # Visualize Keypoints
                    if train_sampling_batch is not None and cfg.policy.obs_encoder.rgb_model.use_spatial_softmax and cfg.policy.obs_encoder.rgb_model.spatial_softmax_strategy in RGB_SPATIAL_KEYPOINT_VIZ_STRATEGIES:
                        batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                        viz_dict = self.visualize_keypoints(batch)
                        if len(viz_dict) > 0:
                            wandb_dict = {}
                            import cv2
                            debug_viz_dir = os.path.join(self.output_dir, 'vis_keypoints')
                            os.makedirs(debug_viz_dir, exist_ok=True)
                            
                            for k, v in viz_dict.items():
                                wandb_dict[k] = wandb.Image(v)
                                v_bgr = cv2.cvtColor(v, cv2.COLOR_RGB2BGR)
                                cv2.imwrite(os.path.join(debug_viz_dir, f"{k}_epoch_{self.epoch}_step_{self.global_step}.png"), v_bgr)
                            
                            wandb_run.log(wandb_dict, step=self.global_step)
                        else:
                            print("Keypoint visualization returned empty dict.")
                        del batch

                # ========= eval end for this epoch ==========
                policy.train()

                # end of epoch
                # log of last step is combined with validation and rollout
                if self.best_test_mean_score > -float('inf'):
                    step_log['best/mean_score'] = self.best_test_mean_score

                wandb_run.log(step_log, step=self.global_step)
                json_logger.log(step_log)
                self.global_step += 1
                self.epoch += 1

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
    config_name=pathlib.Path(__file__).stem)
def main(cfg):
    workspace = TrainDiffusionUnetImageWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()


