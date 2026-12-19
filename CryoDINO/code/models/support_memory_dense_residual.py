"""Support-conditioned dense residual readout for frozen DINO + LiDeRe.

The base LiDeRe head remains frozen.  This module turns support-only positive
and hard-background token prototypes into dense similarity maps and learns a
small residual over the base center logits.  It is deliberately independent
of query labels and can be evaluated with the existing stitching pipeline.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.heatmap_head import infer_token_grid
from models.lidere_exact_readout import LiDeReExactCenterReadout


class SupportMemoryDenseResidualReadout(nn.Module):
    """Fuse frozen LiDeRe logits with support positive/background memories."""

    requires_image_input = False

    def __init__(
        self,
        base_head: LiDeReExactCenterReadout,
        positive_prototypes: torch.Tensor,
        background_prototypes: torch.Tensor,
        channel_mean: torch.Tensor | None = None,
        channel_std: torch.Tensor | None = None,
        memory_token_dim: int = 768,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        if positive_prototypes.ndim != 2 or background_prototypes.ndim != 2:
            raise ValueError("Prototype tensors must have shape [K, C]")
        if positive_prototypes.shape[1] != background_prototypes.shape[1]:
            raise ValueError("Positive/background prototype dimensions differ")
        if int(positive_prototypes.shape[1]) != int(memory_token_dim):
            raise ValueError("memory_token_dim does not match prototype dimension")
        self.base_head = base_head
        self.memory_token_dim = int(memory_token_dim)
        self.output_grid = int(base_head.output_grid)
        self.register_buffer(
            "positive_prototypes",
            F.normalize(positive_prototypes.float(), dim=1),
            persistent=True,
        )
        self.register_buffer(
            "background_prototypes",
            F.normalize(background_prototypes.float(), dim=1),
            persistent=True,
        )
        if channel_mean is None:
            channel_mean = torch.zeros(3, dtype=torch.float32)
        if channel_std is None:
            channel_std = torch.ones(3, dtype=torch.float32)
        self.register_buffer("channel_mean", channel_mean.float().reshape(3), persistent=True)
        self.register_buffer(
            "channel_std", channel_std.float().reshape(3).clamp_min(1e-4), persistent=True
        )
        groups = 8 if int(hidden_dim) % 8 == 0 else 4
        self.residual = nn.Sequential(
            nn.Conv2d(4, int(hidden_dim), kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, int(hidden_dim)),
            nn.SiLU(),
            nn.Conv2d(int(hidden_dim), int(hidden_dim), kernel_size=3, padding=1, groups=int(hidden_dim), bias=False),
            nn.GroupNorm(groups, int(hidden_dim)),
            nn.SiLU(),
            nn.Conv2d(int(hidden_dim), 1, kernel_size=1),
        )
        # Exact identity at initialization keeps this branch conservative.
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        for parameter in self.base_head.parameters():
            parameter.requires_grad_(False)
        self.base_head.eval()

    def train(self, mode: bool = True) -> "SupportMemoryDenseResidualReadout":
        super().train(mode)
        self.base_head.eval()
        return self

    def memory_maps(self, patch_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return support-positive, hard-background, and margin maps at 56x56."""
        if patch_tokens.ndim != 3:
            raise ValueError(f"Expected patch tokens [B,N,C], got {tuple(patch_tokens.shape)}")
        grid = infer_token_grid(int(patch_tokens.shape[1]))
        if grid <= 0 or patch_tokens.shape[-1] < self.memory_token_dim:
            raise ValueError("Patch-token shape is incompatible with the support memory")
        # dino_patch_tokens concatenates final tokens first, then intermediates.
        # The final DINOv3 token is a compact and stable memory descriptor.
        descriptor = F.normalize(patch_tokens[..., : self.memory_token_dim].float(), dim=-1)
        pos = torch.einsum("bnc,kc->bnk", descriptor, self.positive_prototypes).amax(dim=-1)
        bg = torch.einsum("bnc,kc->bnk", descriptor, self.background_prototypes).amax(dim=-1)
        margin = pos - bg
        maps = torch.stack([pos, bg, margin], dim=1).reshape(
            patch_tokens.shape[0], 3, grid, grid
        )
        maps = F.interpolate(maps, size=(self.output_grid, self.output_grid), mode="bilinear", align_corners=False)
        return maps[:, 0], maps[:, 1], maps[:, 2]

    def forward(
        self,
        patch_tokens: torch.Tensor,
        *,
        return_parts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            base_logits = self.base_head(patch_tokens)
        pos, bg, margin = self.memory_maps(patch_tokens)
        memory = torch.stack([pos, bg, margin], dim=1)
        memory = (memory - self.channel_mean[None, :, None, None]) / self.channel_std[None, :, None, None]
        residual = self.residual(torch.cat([base_logits[:, None], memory], dim=1))[:, 0]
        logits = base_logits + residual
        if return_parts:
            return logits, base_logits, residual, memory
        return logits


def make_support_memory_dense_residual_from_payload(
    payload: dict[str, Any], device: torch.device | str
) -> SupportMemoryDenseResidualReadout:
    cfg = dict(payload.get("head_config", {}))
    base_cfg = dict(cfg.get("base_head_config", {}))
    base_head = LiDeReExactCenterReadout(
        token_dim=int(base_cfg.get("token_dim", cfg["token_dim"])),
        dim=int(base_cfg.get("dim", 192)),
        output_grid=int(base_cfg.get("output_grid", cfg.get("output_grid", 56))),
        base_grid=int(base_cfg.get("base_grid", 14)),
        token_grid=int(base_cfg.get("token_grid", 14)),
        n_heads=int(base_cfg.get("n_heads", 8)),
        out_bias=float(base_cfg.get("out_bias", 0.0)),
    )
    head = SupportMemoryDenseResidualReadout(
        base_head=base_head,
        positive_prototypes=torch.as_tensor(payload["positive_prototypes"], dtype=torch.float32),
        background_prototypes=torch.as_tensor(payload["background_prototypes"], dtype=torch.float32),
        channel_mean=torch.as_tensor(payload.get("channel_mean", [0.0, 0.0, 0.0]), dtype=torch.float32),
        channel_std=torch.as_tensor(payload.get("channel_std", [1.0, 1.0, 1.0]), dtype=torch.float32),
        memory_token_dim=int(cfg.get("memory_token_dim", 768)),
        hidden_dim=int(cfg.get("hidden_dim", 32)),
    ).to(device)
    head.load_state_dict(payload["head"])
    head.eval()
    return head
