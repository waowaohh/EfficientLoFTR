import math
from typing import Dict, Iterable, Set

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Linear layer with frozen base weight and trainable LoRA adapter."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        if base.bias is None:
            self.bias = None
        else:
            self.bias = nn.Parameter(base.bias.detach().clone(), requires_grad=False)

        self.lora_A = nn.Parameter(torch.zeros(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        lora_out = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base_out + self.scaling * lora_out


class LoRAConv2d(nn.Module):
    """Conv2d with frozen base weight and trainable low-rank conv adapters.

    Implementation: x -> Conv(1x1, in->rank) -> Conv(kxk, rank->out), then add to base conv output.
    """

    def __init__(self, base: nn.Conv2d, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        if base.groups != 1:
            raise ValueError("LoRAConv2d currently supports groups=1 only")

        self.in_channels = base.in_channels
        self.out_channels = base.out_channels
        self.kernel_size = base.kernel_size
        self.stride = base.stride
        self.padding = base.padding
        self.dilation = base.dilation
        self.groups = base.groups

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        if base.bias is None:
            self.bias = None
        else:
            self.bias = nn.Parameter(base.bias.detach().clone(), requires_grad=False)

        self.lora_A = nn.Conv2d(
            in_channels=self.in_channels,
            out_channels=rank,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.lora_B = nn.Conv2d(
            in_channels=rank,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=1,
            bias=False,
        )
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.conv2d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        lora_out = self.lora_B(self.lora_A(self.dropout(x)))
        return base_out + self.scaling * lora_out


def _parse_targets(targets: Iterable[str]) -> Set[str]:
    out: Set[str] = set()
    for t in targets:
        if not t:
            continue
        for item in str(t).split(','):
            name = item.strip().lower()
            if name:
                out.add(name)
    return out


def _inject_module_lora(module: nn.Module, rank: int, alpha: float, dropout: float, include_linear: bool, include_conv: bool) -> Dict[str, int]:
    stats = {"linear": 0, "conv": 0}

    def _walk(parent: nn.Module):
        for child_name, child in list(parent.named_children()):
            replaced = False

            if include_linear and isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
                setattr(parent, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
                stats["linear"] += 1
                replaced = True

            if include_conv and isinstance(child, nn.Conv2d) and not isinstance(child, LoRAConv2d):
                # Skip grouped/depthwise conv for safety/stability.
                if child.groups == 1:
                    setattr(parent, child_name, LoRAConv2d(child, rank=rank, alpha=alpha, dropout=dropout))
                    stats["conv"] += 1
                    replaced = True

            if not replaced:
                _walk(child)

    _walk(module)
    return stats


def inject_lora_into_loftr(
    matcher: nn.Module,
    rank: int,
    alpha: float,
    dropout: float = 0.0,
    targets: str = "coarse,fine,backbone_stage3",
) -> Dict[str, int]:
    """Inject LoRA across EfficientLoFTR with configurable target scopes.

    Supported targets:
    - coarse
    - fine
    - backbone_stage2
    - backbone_stage3
    - backbone_all
    """
    target_set = _parse_targets([targets])
    stats = {
        "coarse_linear": 0,
        "coarse_conv": 0,
        "fine_linear": 0,
        "fine_conv": 0,
        "backbone_linear": 0,
        "backbone_conv": 0,
    }

    if "coarse" in target_set and hasattr(matcher, "loftr_coarse"):
        st = _inject_module_lora(matcher.loftr_coarse, rank, alpha, dropout, include_linear=True, include_conv=False)
        stats["coarse_linear"] += st["linear"]
        stats["coarse_conv"] += st["conv"]

    if "fine" in target_set and hasattr(matcher, "fine_preprocess"):
        st = _inject_module_lora(matcher.fine_preprocess, rank, alpha, dropout, include_linear=True, include_conv=True)
        stats["fine_linear"] += st["linear"]
        stats["fine_conv"] += st["conv"]

    if "backbone_all" in target_set and hasattr(matcher, "backbone"):
        st = _inject_module_lora(matcher.backbone, rank, alpha, dropout, include_linear=False, include_conv=True)
        stats["backbone_linear"] += st["linear"]
        stats["backbone_conv"] += st["conv"]
    else:
        if hasattr(matcher, "backbone"):
            if "backbone_stage2" in target_set and hasattr(matcher.backbone, "layer2"):
                st = _inject_module_lora(matcher.backbone.layer2, rank, alpha, dropout, include_linear=False, include_conv=True)
                stats["backbone_linear"] += st["linear"]
                stats["backbone_conv"] += st["conv"]
            if "backbone_stage3" in target_set and hasattr(matcher.backbone, "layer3"):
                st = _inject_module_lora(matcher.backbone.layer3, rank, alpha, dropout, include_linear=False, include_conv=True)
                stats["backbone_linear"] += st["linear"]
                stats["backbone_conv"] += st["conv"]

    stats["replaced_total"] = sum(v for k, v in stats.items() if k.endswith("_linear") or k.endswith("_conv"))
    return stats


def mark_only_lora_trainable(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = False

    for name, p in module.named_parameters():
        if ("lora_A" in name) or ("lora_B" in name):
            p.requires_grad = True
