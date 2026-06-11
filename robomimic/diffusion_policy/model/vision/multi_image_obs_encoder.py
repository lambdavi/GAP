from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torchvision

from diffusion_policy.common.pytorch_util import replace_submodules
from diffusion_policy.model.common.module_attr_mixin import ModuleAttrMixin
from diffusion_policy.model.vision.crop_randomizer import CropRandomizer


class MultiImageObsEncoder(ModuleAttrMixin):
    """
    Multi-camera observation encoder with a shared backbone and per-camera adapters.

    RGB cameras are channel-stacked (B, num_cameras * C, H, W) and passed to a single
    rgb_model (e.g. MultiViewWrapperAdvSplit from get_dino_branch_model /
    get_vc1_branch_model). Low-dim observations are concatenated to the RGB features.
    """

    def __init__(
        self,
        shape_meta: dict,
        rgb_model: nn.Module,
        resize_shape: Union[Tuple[int, int], Dict[str, tuple], None] = None,
        crop_shape: Union[Tuple[int, int], Dict[str, tuple], None] = None,
        random_crop: bool = True,
        use_group_norm: bool = False,
        imagenet_norm: bool = False,
    ):
        super().__init__()
        assert isinstance(rgb_model, nn.Module)

        obs_shape_meta = shape_meta["obs"]
        rgb_keys = []
        low_dim_keys = []
        key_shape_map = {}
        key_transform_map = nn.ModuleDict()

        for key, attr in obs_shape_meta.items():
            shape = tuple(attr["shape"])
            obs_type = attr.get("type", "low_dim")
            key_shape_map[key] = shape
            if obs_type == "rgb":
                rgb_keys.append(key)
                input_shape = shape
                this_resizer = nn.Identity()
                if resize_shape is not None:
                    h, w = resize_shape[key] if isinstance(resize_shape, dict) else resize_shape
                    this_resizer = torchvision.transforms.Resize(size=(h, w))
                    input_shape = (shape[0], h, w)

                this_randomizer = nn.Identity()
                if crop_shape is not None:
                    h, w = crop_shape[key] if isinstance(crop_shape, dict) else crop_shape
                    if random_crop:
                        this_randomizer = CropRandomizer(
                            input_shape=input_shape,
                            crop_height=h,
                            crop_width=w,
                            num_crops=1,
                            pos_enc=False,
                        )
                    else:
                        this_randomizer = torchvision.transforms.CenterCrop(size=(h, w))

                this_normalizer = nn.Identity()
                if imagenet_norm:
                    this_normalizer = torchvision.transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    )
                key_transform_map[key] = nn.Sequential(this_resizer, this_randomizer, this_normalizer)
            elif obs_type == "low_dim":
                low_dim_keys.append(key)
            elif obs_type == "segmentation":
                pass
            else:
                raise RuntimeError(f"Unsupported obs type: {obs_type}")

        if use_group_norm:
            rgb_model = replace_submodules(
                root_module=rgb_model,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(num_groups=x.num_features // 16, num_channels=x.num_features),
            )

        self.shape_meta = shape_meta
        self.rgb_model = rgb_model
        self.key_transform_map = key_transform_map
        self.key_shape_map = key_shape_map
        self.rgb_keys = sorted(rgb_keys)
        self.low_dim_keys = sorted(low_dim_keys)
        self.num_cameras = len(self.rgb_keys)

    def forward(self, obs_dict):
        batch_size = None
        features = []

        if self.num_cameras > 0:
            imgs = []
            for key in self.rgb_keys:
                img = obs_dict[key]
                if batch_size is None:
                    batch_size = img.shape[0]
                else:
                    assert batch_size == img.shape[0]
                assert img.shape[1:] == self.key_shape_map[key]
                imgs.append(self.key_transform_map[key](img))

            stacked = torch.cat(imgs, dim=1)  # (B, num_cameras * C, H, W)
            rgb_feature = self.rgb_model(stacked)
            features.append(rgb_feature)

        for key in self.low_dim_keys:
            data = obs_dict[key]
            if batch_size is None:
                batch_size = data.shape[0]
            else:
                assert batch_size == data.shape[0]
            assert data.shape[1:] == self.key_shape_map[key]
            features.append(data)

        return torch.cat(features, dim=-1)

    @torch.no_grad()
    def output_shape(self):
        example_obs_dict = {}
        batch_size = 1
        for key, attr in self.shape_meta["obs"].items():
            shape = tuple(attr["shape"])
            example_obs_dict[key] = torch.zeros((batch_size,) + shape, dtype=self.dtype, device=self.device)
        example_output = self.forward(example_obs_dict)
        return example_output.shape[1:]
