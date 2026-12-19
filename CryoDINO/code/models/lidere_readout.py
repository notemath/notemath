from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.heatmap_head import infer_token_grid


class LiDeReCenterReadout(nn.Module):
    """LiDeRe-style lightweight dense readout for frozen DINO patch tokens.

    The backbone stays frozen. This head only learns a small token projection,
    a content-guided interpolation gate, and a shallow dense center predictor.
    It accepts DINO patch tokens [B, N, C] and returns a center heatmap
    [B, output_grid, output_grid].
    """

    def __init__(
        self,
        token_dim: int,
        hidden_dim: int = 192,
        output_grid: int = 56,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.hidden_dim = int(hidden_dim)
        self.output_grid = int(output_grid)
        self.norm = nn.LayerNorm(self.token_dim)
        self.token_proj = nn.Conv2d(self.token_dim, self.hidden_dim, kernel_size=1)
        self.interpolation_prior = nn.Parameter(torch.zeros(1, self.hidden_dim, self.output_grid, self.output_grid))
        self.gate = nn.Sequential(
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout2d(float(dropout)),
            nn.Conv2d(self.hidden_dim, max(32, self.hidden_dim // 2), kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(max(32, self.hidden_dim // 2), 1, kernel_size=1),
        )
        nn.init.normal_(self.interpolation_prior, std=0.02)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim != 3:
            raise ValueError(f"Expected patch_tokens [B,N,C], got {tuple(patch_tokens.shape)}")
        grid = infer_token_grid(int(patch_tokens.shape[1]))
        x = self.norm(patch_tokens)
        x = x.reshape(x.shape[0], grid, grid, x.shape[-1]).permute(0, 3, 1, 2).contiguous()
        x = self.token_proj(x)
        x = F.interpolate(x, size=(self.output_grid, self.output_grid), mode="bilinear", align_corners=False)
        gate = self.gate(x)
        x = gate * x + (1.0 - gate) * self.interpolation_prior
        return self.decoder(x).squeeze(1)


def make_lidere_from_payload(payload: dict, device: torch.device | str) -> LiDeReCenterReadout:
    cfg = dict(payload.get("head_config", {}))
    head = LiDeReCenterReadout(
        token_dim=int(cfg["token_dim"]),
        hidden_dim=int(cfg.get("hidden_dim", 192)),
        output_grid=int(cfg.get("output_grid", cfg.get("token_grid", 56))),
        dropout=float(cfg.get("dropout", 0.05)),
    ).to(device)
    head.load_state_dict(payload["head"])
    head.eval()
    return head
