import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from typing import Callable, Tuple, Optional

try:
    from r3m import load_r3m
    R3M_AVAILABLE = True
except ImportError:
    R3M_AVAILABLE = False
    print("Warning: r3m not available. Install with: pip install r3m")

def replace_submodules(
    root_module: nn.Module, predicate: Callable[[nn.Module], bool], func: Callable[[nn.Module], nn.Module]
) -> nn.Module:
    """
    Utility to recursively replace submodules (e.g., BN -> GN).
    """
    if predicate(root_module):
        return func(root_module)

    replace_list = [k.split(".") for k, m in root_module.named_modules(remove_duplicate=True) if predicate(m)]
    for *parents, k in replace_list:
        parent_module = root_module
        if len(parents) > 0:
            parent_module = root_module.get_submodule(".".join(parents))
        if isinstance(parent_module, nn.Sequential):
            src_module = parent_module[int(k)]
        else:
            src_module = getattr(parent_module, k)
        tgt_module = func(src_module)
        if isinstance(parent_module, nn.Sequential):
            parent_module[int(k)] = tgt_module
        else:
            setattr(parent_module, k, tgt_module)
    return root_module

class LeRobotResNetBackbone(nn.Module):
    """
    Unified class handling LeRobot pre-adaptation (crop, channel grafting) and ResNet backbone logic.
    Outputs feature map [B, C, H, W] for the adapter to pool.
    """
    def __init__(
        self,
        in_channels: int,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        crop_shape: Optional[Tuple[int, int]] = None, # (H, W) if you want cropping
        crop_is_random: bool = True,
        pretrain_model: Optional[str] = None,
        use_group_norm: bool = False,
    ):
        super().__init__()
        self.pretrain_model = pretrain_model
        self.freeze_backbone = freeze_backbone
        
        # --- 1. Image Preprocessing (LeRobot Logic) ---
        if crop_shape is not None:
            self.do_crop = True
            self.center_crop = torchvision.transforms.CenterCrop(crop_shape)
            if crop_is_random:
                self.maybe_random_crop = torchvision.transforms.RandomCrop(crop_shape)
            else:
                self.maybe_random_crop = self.center_crop
        else:
            self.do_crop = False

        # --- 2. Backbone Loading ---
        weights = "IMAGENET1K_V1" if pretrained else None
        if pretrained and pretrain_model == "r3m":
            if not R3M_AVAILABLE:
                raise ImportError("r3m not available. Install with: pip install r3m")
            import r3m
            r3m.device = 'cpu'
            full_model = load_r3m(backbone).module.convnet.cpu()
        else:
            full_model = getattr(torchvision.models, backbone)(weights=weights)

        # --- 3. Smart Input Grafting (The fix for >3 channels) ---
        if in_channels != 3:
            old_conv = full_model.conv1
            new_conv = nn.Conv2d(
                in_channels, 
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size, 
                stride=old_conv.stride, 
                padding=old_conv.padding, 
                bias=old_conv.bias
            )
            
            new_conv = new_conv.to(old_conv.weight.device)
            with torch.no_grad():
                new_conv.weight[:, :3] = old_conv.weight
                for i in range(3, in_channels):
                    new_conv.weight[:, i] = old_conv.weight[:, i % 3]
            
            full_model.conv1 = new_conv

        # --- 4. Drop pool/fc layers ---
        self.backbone = nn.Sequential(*(list(full_model.children())[:-2])) 

        # --- 5. GroupNorm Replacement ---
        if not freeze_backbone or use_group_norm:
            self.backbone = replace_submodules(
                root_module=self.backbone,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(
                    num_groups=x.num_features // 16 if x.num_features >= 16 else 1, 
                    num_channels=x.num_features
                ).to(x.weight.device), 
            )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

        # Dummy run to find feature_map_channels
        params_iter = self.backbone.parameters()
        try:
            device = next(params_iter).device
        except StopIteration:
            device = torch.device('cpu')

        input_res = 128
        dummy_input = torch.zeros(1, in_channels, input_res, input_res, device=device)
        if self.do_crop:
            dummy_input = self.center_crop(dummy_input)
            
        with torch.no_grad():
            feature_map = self.backbone(dummy_input)
        
        self.feature_map_channels = feature_map.shape[1]

    def forward(self, x):
        if self.do_crop:
            if self.training:
                x = self.maybe_random_crop(x)
            else:
                x = self.center_crop(x)

        return self.backbone(x)

    def freeze_backbone_func(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self
