from __future__ import annotations

import math

import torch
import torch.nn as nn


def infer_token_grid(num_tokens: int) -> int:
    grid = int(math.isqrt(int(num_tokens)))
    if grid * grid != int(num_tokens):
        raise ValueError(f"Patch token count {num_tokens} is not a square")
    return grid


def patch_tokens_from_features(features, num_register_tokens: int = 4) -> torch.Tensor:
    """Return DINO patch tokens as [B, N, C]."""
    if isinstance(features, dict):
        tokens = features.get("x_norm_patchtokens")
        if tokens is not None:
            return tokens
        # Fall through for timm variants that expose the full sequence.
        for key in ("x_norm", "tokens", "features"):
            value = features.get(key)
            if torch.is_tensor(value) and value.ndim == 3:
                features = value
                break
        else:
            tensors = [value for value in features.values() if torch.is_tensor(value) and value.ndim == 3]
            if not tensors:
                raise RuntimeError("DINO forward_features returned no patch-token tensor")
            features = tensors[0]
    if not torch.is_tensor(features) or features.ndim != 3:
        raise RuntimeError(f"Expected DINO token tensor [B,N,C], got {type(features).__name__}")
    start = 1 + max(0, int(num_register_tokens))
    if features.shape[1] <= start:
        start = 1
    return features[:, start:, :]


class LightweightHeatmapHead(nn.Module):
    """A tiny dense head over frozen DINO patch-token grids."""

    def __init__(self, token_dim: int, hidden_dim: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.hidden_dim = int(hidden_dim)
        self.norm = nn.LayerNorm(self.token_dim)
        self.net = nn.Sequential(
            nn.Conv2d(self.token_dim, self.hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout2d(float(dropout)),
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.hidden_dim, 1, kernel_size=1),
        )

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim != 3:
            raise ValueError(f"Expected patch_tokens [B,N,C], got {tuple(patch_tokens.shape)}")
        grid = infer_token_grid(patch_tokens.shape[1])
        x = self.norm(patch_tokens)
        x = x.reshape(x.shape[0], grid, grid, x.shape[-1]).permute(0, 3, 1, 2).contiguous()
        return self.net(x).squeeze(1)
