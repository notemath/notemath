"""Readouts and LoRA adapter for the A--G reviewer comparison.

The variants deliberately share the feature projection, attention dimensions
and upsampler wherever possible.  A/B replace only the attention aggregation
with a conventional local CNN; C/D/E vary only the positional bias.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.lidere_exact_readout import LiDeReExactCenterReadout, UpsampleCNN


class LocalCNNReadout(nn.Module):
    def __init__(self, token_dim: int, dim: int = 192, output_grid: int = 56, out_bias: float = 0.0) -> None:
        super().__init__()
        if output_grid != 56:
            raise ValueError("The controlled comparison uses a 14x14 -> 56x56 readout")
        self.token_dim = int(token_dim)
        self.dim = int(dim)
        self.output_grid = int(output_grid)
        self.project = nn.Conv2d(token_dim, dim, kernel_size=1)
        self.context = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1), nn.ReLU(),
        )
        from types import SimpleNamespace
        self.upsample = UpsampleCNN(SimpleNamespace(dim=dim), up=(2, 2), n_classes=1, out_bias=out_bias)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim != 3 or patch_tokens.shape[1] != 196 or patch_tokens.shape[2] != self.token_dim:
            raise ValueError(f"Expected [B,196,{self.token_dim}], got {tuple(patch_tokens.shape)}")
        batch = patch_tokens.shape[0]
        grid = patch_tokens.transpose(1, 2).reshape(batch, self.token_dim, 14, 14)
        features = self.context(self.project(grid))
        return self.upsample(features[:, :, None])[:, 0, 0]


class FixedDistancePrior(nn.Module):
    """Non-learned spatial affinity, broadcast equally to all heads."""

    def __init__(self, n_heads: int = 8, scale: float = 3.0) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.scale = float(scale)

    def forward(self, descriptor: torch.Tensor) -> torch.Tensor:
        squared_distance = descriptor[..., 0].square() + descriptor[..., 1].square()
        return torch.exp(-self.scale * squared_distance)[..., None].expand(*squared_distance.shape, self.n_heads)


class TwoDimImplicitPrior(nn.Module):
    """Same Sine-MLP width/depth as E, but given only (dx, dy)."""

    def __init__(self, n_heads: int = 8, width: int = 32) -> None:
        super().__init__()
        class Sine(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.sin(x)
        self.net = nn.Sequential(
            nn.Linear(2, width), Sine(), nn.Linear(width, width), Sine(), nn.Linear(width, n_heads),
        )
        self.skip = nn.Linear(2, n_heads, bias=False)
        nn.init.uniform_(self.skip.weight, 0.0, 0.01)

    def forward(self, descriptor: torch.Tensor) -> torch.Tensor:
        xy = descriptor[..., :2]
        return torch.exp(self.net(xy) + self.skip(xy))


class LiDeReBiasVariant(LiDeReExactCenterReadout):
    def __init__(self, *, bias_mode: str = "implicit4d", **kwargs: object) -> None:
        super().__init__(**kwargs)
        if bias_mode == "fixed_distance":
            self.implicit_att.implicit_net = FixedDistancePrior(self.n_heads)
        elif bias_mode == "implicit2d":
            self.implicit_att.implicit_net = TwoDimImplicitPrior(self.n_heads)
        elif bias_mode != "implicit4d":
            raise ValueError(f"Unknown bias_mode={bias_mode}")
        self.bias_mode = bias_mode


class LoRALinear(nn.Module):
    """Rank-r update to a frozen qkv projection (attention-only LoRA)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.alpha / self.rank) * F.linear(F.linear(x, self.lora_a), self.lora_b)


def install_qkv_lora(backbone: nn.Module, rank: int = 8, alpha: float = 16.0) -> list[LoRALinear]:
    adapters: list[LoRALinear] = []
    if not hasattr(backbone, "blocks"):
        raise TypeError("Expected a ViT backbone with transformer blocks")
    for block in backbone.blocks:
        if not hasattr(block, "attn") or not hasattr(block.attn, "qkv"):
            raise TypeError("Expected fused qkv attention projection")
        current = block.attn.qkv
        if isinstance(current, LoRALinear):
            adapters.append(current)
        elif isinstance(current, nn.Linear):
            replacement = LoRALinear(current, rank=rank, alpha=alpha).to(current.weight.device)
            block.attn.qkv = replacement
            adapters.append(replacement)
        else:
            raise TypeError(f"Unsupported qkv type {type(current)}")
    return adapters


def lora_state(backbone: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.cpu() for key, value in backbone.state_dict().items() if ".lora_a" in key or ".lora_b" in key}


def restore_lora_from_payload(model: nn.Module, payload: dict) -> None:
    if "lora" not in payload:
        return
    config = payload.get("lora_config", {})
    install_qkv_lora(model.backbone, rank=int(config.get("rank", 8)), alpha=float(config.get("alpha", 16.0)))
    missing, unexpected = model.backbone.load_state_dict(payload["lora"], strict=False)
    if unexpected or any("lora_" in key for key in missing):
        raise RuntimeError(f"LoRA state mismatch: unexpected={unexpected}, missing_lora={[k for k in missing if 'lora_' in k]}")


def make_reviewer_head_from_payload(payload: dict, device: torch.device | str) -> nn.Module:
    config = payload["head_config"]
    variant = str(config["variant"])
    if variant in {"A", "B", "F"}:
        head = LocalCNNReadout(
            token_dim=int(config["token_dim"]), dim=int(config["dim"]),
            output_grid=int(config["output_grid"]), out_bias=float(config.get("out_bias", 0.0)),
        )
    else:
        bias_mode = {"C": "fixed_distance", "D": "implicit2d", "E": "implicit4d", "G": "implicit4d"}[variant]
        head = LiDeReBiasVariant(
            token_dim=int(config["token_dim"]), dim=int(config["dim"]),
            output_grid=int(config["output_grid"]), base_grid=int(config["base_grid"]),
            token_grid=int(config["token_grid"]), n_heads=int(config["n_heads"]),
            out_bias=float(config.get("out_bias", 0.0)), bias_mode=bias_mode,
        )
    head.load_state_dict(payload["head"])
    return head.to(device).eval()
