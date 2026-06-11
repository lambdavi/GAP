"""
Usage:
python eval.py --checkpoint data/image/pusht/diffusion_policy_cnn/train_0/checkpoints/latest.ckpt -o data/pusht_eval_output
python eval.py -c path/to/latest.ckpt -o eval_output --n-test 50 --n-train 0
"""

import sys
# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

#import diffusion_policy.huggingface_hub_compat  # noqa: F401
import os
import pathlib
import click
import hydra
import torch
import dill
import wandb
import json
from omegaconf import open_dict
from diffusion_policy.workspace.base_workspace import BaseWorkspace


def apply_env_runner_overrides(cfg, n_test, n_train, n_test_vis):
    env_runner_cfg = cfg.task.env_runner
    with open_dict(env_runner_cfg):
        if n_train is not None:
            env_runner_cfg.n_train = n_train
            if n_train == 0:
                env_runner_cfg.n_train_vis = 0
        if n_test is not None:
            env_runner_cfg.n_test = n_test
        if n_test_vis is not None:
            env_runner_cfg.n_test_vis = n_test_vis
        elif n_test is not None and env_runner_cfg.n_test_vis > env_runner_cfg.n_test:
            env_runner_cfg.n_test_vis = env_runner_cfg.n_test


@click.command()
@click.option('-c', '--checkpoint', required=True)
@click.option('-o', '--output_dir', required=True)
@click.option('-d', '--device', default='cuda:0')
@click.option('--n-test', type=int, default=None, help='Override number of test episodes.')
@click.option('--n-train', type=int, default=None, help='Override number of train episodes (use 0 for test-only eval).')
@click.option('--n-test-vis', type=int, default=None, help='Override number of test episodes to record video for.')
def main(checkpoint, output_dir, device, n_test, n_train, n_test_vis):
    if os.path.exists(output_dir):
        click.confirm(f"Output path {output_dir} already exists! Overwrite?", abort=True)
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # load checkpoint
    payload = torch.load(open(checkpoint, 'rb'), pickle_module=dill)
    cfg = payload['cfg']
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=output_dir)
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    
    # get policy from workspace
    policy = workspace.model
    if cfg.training.use_ema:
        policy = workspace.ema_model
    
    device = torch.device(device)
    policy.to(device)
    policy.eval()

    apply_env_runner_overrides(cfg, n_test=n_test, n_train=n_train, n_test_vis=n_test_vis)
    if n_test is not None or n_train is not None:
        click.echo(
            f"Eval episodes: n_train={cfg.task.env_runner.n_train}, "
            f"n_test={cfg.task.env_runner.n_test}, "
            f"n_test_vis={cfg.task.env_runner.n_test_vis}"
        )
    
    # run eval
    env_runner = hydra.utils.instantiate(
        cfg.task.env_runner,
        output_dir=output_dir)
    runner_log = env_runner.run(policy)
    
    # dump log to json
    json_log = dict()
    for key, value in runner_log.items():
        if isinstance(value, wandb.sdk.data_types.video.Video):
            json_log[key] = value._path
        else:
            json_log[key] = value
    out_path = os.path.join(output_dir, 'eval_log.json')
    json.dump(json_log, open(out_path, 'w'), indent=2, sort_keys=True)

if __name__ == '__main__':
    main()
