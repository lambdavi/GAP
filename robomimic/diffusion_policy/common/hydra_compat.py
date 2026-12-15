"""Hydra / OmegaConf compatibility helpers across package versions."""
from __future__ import annotations

import inspect
from typing import Any, Callable, Dict

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf


def register_eval_resolver() -> None:
    """Register the ${eval:...} resolver used by diffusion policy configs."""
    if hasattr(OmegaConf, "register_new_resolver"):
        OmegaConf.register_new_resolver("eval", eval, replace=True)
    else:
        OmegaConf.register_resolver("eval", eval)


def get_hydra_output_dir() -> str:
    """Return Hydra's run output directory across Hydra 1.0 and 1.1+."""
    hydra_cfg = HydraConfig.get()
    output_dir = getattr(hydra_cfg.runtime, "output_dir", None)
    if output_dir is not None:
        return output_dir
    return hydra_cfg.run.dir


def hydra_main_kwargs(config_path: str) -> Dict[str, Any]:
    """Build @hydra.main kwargs compatible with Hydra 1.0 and 1.1+."""
    kwargs: Dict[str, Any] = {"config_path": config_path}
    if "version_base" in inspect.signature(hydra.main).parameters:
        kwargs["version_base"] = None
    return kwargs


def hydra_main(config_path: str) -> Callable:
    """Decorator factory matching the project's train.py entry pattern."""
    return hydra.main(**hydra_main_kwargs(config_path))
