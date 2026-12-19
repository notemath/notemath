"""Frozen-DINO plus raw-detail dense center readout.

The DINO token grid carries the semantic particle cue, while a shallow raw
image branch preserves the high-frequency information that is discarded when
the 224-pixel tile is reduced to a 14 x 14 token lattice.  Only this readout
is trainable; the DINO backbone remains frozen.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from models.heatmap_head import infer_token_grid


class DinoRawDetailFPN(nn.Module):
    """Fuse frozen spatial DINO tokens with a native-detail image pyramid."""

    requires_image_input = True

    def __init__(
        self,
        token_dim: int,
        *,
        token_grid: int = 14,
        output_grid: int = 112,
        token_dim_hidden: int = 96,
        raw_dim: int = 32,
        out_bias: float = -2.19,
    ) -> None:
        super().__init__()
        if int(output_grid) != int(token_grid) * 8:
            raise ValueError("DinoRawDetailFPN requires output_grid == token_grid * 8")
        self.token_dim = int(token_dim)
        self.token_grid = int(token_grid)
        self.output_grid = int(output_grid)
        self.token_dim_hidden = int(token_dim_hidden)
        self.raw_dim = int(raw_dim)

        self.token_norm = nn.LayerNorm(self.token_dim)
        self.token_proj = nn.Conv2d(self.token_dim, self.token_dim_hidden, kernel_size=1)
        self.token_stem = nn.Sequential(
            nn.Conv2d(self.token_dim_hidden, self.token_dim_hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.token_dim_hidden, self.token_dim_hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.up_14_28 = self._up_block(self.token_dim_hidden, 80)
        self.up_28_56 = self._up_block(80, 56)
        self.up_56_112 = self._up_block(56, 40)

        # A high-pass residual gives the detail branch local contrast without
        # imposing a hand-tuned frequency cutoff.
        self.raw_detail = nn.Sequential(
            nn.Conv2d(2, self.raw_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv2d(self.raw_dim, self.raw_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.raw_dim, self.raw_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(40 + self.raw_dim, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.constant_(self.fuse[-1].bias, float(out_bias))

    @staticmethod
    def _up_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, patch_tokens: torch.Tensor, image_patch: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim != 3:
            raise ValueError(f"Expected patch tokens [B,N,C], got {tuple(patch_tokens.shape)}")
        if patch_tokens.shape[-1] != self.token_dim:
            raise ValueError(f"Expected token_dim={self.token_dim}, got {patch_tokens.shape[-1]}")
        if image_patch.ndim != 4 or image_patch.shape[1] != 1:
            raise ValueError(f"Expected image patch [B,1,H,W], got {tuple(image_patch.shape)}")
        grid = infer_token_grid(int(patch_tokens.shape[1]))
        if grid != self.token_grid:
            raise ValueError(f"Expected token grid {self.token_grid}, got {grid}")

        token_map = self.token_norm(patch_tokens).transpose(1, 2)
        token_map = token_map.reshape(len(token_map), self.token_dim, grid, grid)
        token_map = self.token_stem(self.token_proj(token_map))
        token_map = self.up_14_28(token_map)
        token_map = self.up_28_56(token_map)
        token_map = self.up_56_112(token_map)

        raw = F.interpolate(image_patch, size=(self.output_grid, self.output_grid), mode="bilinear", align_corners=False)
        low = F.avg_pool2d(raw, kernel_size=7, stride=1, padding=3)
        raw_map = self.raw_detail(torch.cat((raw, raw - low), dim=1))
        return self.fuse(torch.cat((token_map, raw_map), dim=1))[:, 0]


def make_dino_raw_detail_fpn_from_payload(
    payload: dict[str, Any], device: torch.device | str
) -> DinoRawDetailFPN:
    cfg = dict(payload.get("head_config", {}))
    head = DinoRawDetailFPN(
        token_dim=int(cfg["token_dim"]),
        token_grid=int(cfg.get("token_grid", 14)),
        output_grid=int(cfg.get("output_grid", 112)),
        token_dim_hidden=int(cfg.get("token_dim_hidden", 96)),
        raw_dim=int(cfg.get("raw_dim", 32)),
        out_bias=float(cfg.get("out_bias", -2.19)),
    ).to(device)
    head.load_state_dict(payload["head"])
    head.eval()
    return head
