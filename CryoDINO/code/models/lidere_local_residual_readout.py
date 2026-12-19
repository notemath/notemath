from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.lidere_exact_readout import LiDeReExactCenterReadout


def _gaussian_kernel(size: int, sigma: float) -> torch.Tensor:
    if size % 2 == 0:
        raise ValueError("Gaussian kernel size must be odd")
    axis = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    kernel = torch.exp(-(axis * axis) / (2.0 * float(sigma) ** 2))
    kernel = kernel / kernel.sum()
    return torch.outer(kernel, kernel)[None, None]


class DepthwiseResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 4
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.block(x))


class LocalTextureResidualBranch(nn.Module):
    """Dense cryo-EM texture correction over a frozen semantic heatmap.

    The branch receives the normalized image patch together with the frozen
    LiDeRe logit map. Fixed filters expose local high-frequency, Laplacian, and
    edge responses before a small CNN predicts an additive logit residual.
    """

    def __init__(
        self,
        output_grid: int = 56,
        hidden_dim: int = 48,
        gaussian_sigma: float = 2.0,
    ) -> None:
        super().__init__()
        self.output_grid = int(output_grid)
        self.hidden_dim = int(hidden_dim)
        self.gaussian_sigma = float(gaussian_sigma)
        self.register_buffer(
            "gaussian_kernel",
            _gaussian_kernel(9, self.gaussian_sigma),
            persistent=False,
        )
        self.register_buffer(
            "laplacian_kernel",
            torch.tensor(
                [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
                dtype=torch.float32,
            )[None, None],
            persistent=False,
        )
        self.register_buffer(
            "sobel_x_kernel",
            torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                dtype=torch.float32,
            )[None, None]
            / 8.0,
            persistent=False,
        )
        self.register_buffer(
            "sobel_y_kernel",
            torch.tensor(
                [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                dtype=torch.float32,
            )[None, None]
            / 8.0,
            persistent=False,
        )
        first_groups = 8 if hidden_dim % 8 == 0 else 4
        self.image_encoder = nn.Sequential(
            nn.Conv2d(5, hidden_dim // 2, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(4, hidden_dim // 2),
            nn.SiLU(),
            nn.Conv2d(hidden_dim // 2, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(first_groups, hidden_dim),
            nn.SiLU(),
            DepthwiseResidualBlock(hidden_dim),
            DepthwiseResidualBlock(hidden_dim),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_dim + 1, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(first_groups, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )
        # Exact identity at initialization: composite output equals base LiDeRe.
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    @staticmethod
    def _rms_normalize(value: torch.Tensor) -> torch.Tensor:
        rms = value.square().mean(dim=(-2, -1), keepdim=True).sqrt()
        return value / (rms + 1e-4)

    def fixed_texture_channels(self, image_patch: torch.Tensor) -> torch.Tensor:
        if image_patch.ndim != 4 or image_patch.shape[1] != 1:
            raise ValueError(f"Expected image_patch [B,1,H,W], got {tuple(image_patch.shape)}")
        raw = image_patch.float()
        low = F.conv2d(raw, self.gaussian_kernel.to(raw), padding=4)
        high = self._rms_normalize(raw - low)
        laplacian = self._rms_normalize(
            F.conv2d(raw, self.laplacian_kernel.to(raw), padding=1)
        )
        grad_x = F.conv2d(raw, self.sobel_x_kernel.to(raw), padding=1)
        grad_y = F.conv2d(raw, self.sobel_y_kernel.to(raw), padding=1)
        gradient = self._rms_normalize(
            torch.sqrt(grad_x.square() + grad_y.square() + 1e-8)
        )
        return torch.cat([raw, low, high, laplacian, gradient], dim=1)

    def forward(self, image_patch: torch.Tensor, base_logits: torch.Tensor) -> torch.Tensor:
        texture = self.image_encoder(self.fixed_texture_channels(image_patch))
        if texture.shape[-2:] != (self.output_grid, self.output_grid):
            texture = F.interpolate(
                texture,
                size=(self.output_grid, self.output_grid),
                mode="bilinear",
                align_corners=False,
            )
        base = base_logits.detach()[:, None]
        if base.shape[-2:] != texture.shape[-2:]:
            base = F.interpolate(base, size=texture.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([texture, base], dim=1))[:, 0]


class LiDeReLocalResidualReadout(nn.Module):
    """Frozen LiDeRe semantics plus a trainable local cryo-texture residual."""

    requires_image_input = True

    def __init__(
        self,
        base_head: LiDeReExactCenterReadout,
        local_hidden_dim: int = 48,
        gaussian_sigma: float = 2.0,
    ) -> None:
        super().__init__()
        self.base_head = base_head
        self.local_branch = LocalTextureResidualBranch(
            output_grid=base_head.output_grid,
            hidden_dim=int(local_hidden_dim),
            gaussian_sigma=float(gaussian_sigma),
        )
        for parameter in self.base_head.parameters():
            parameter.requires_grad_(False)
        self.base_head.eval()

    def train(self, mode: bool = True) -> "LiDeReLocalResidualReadout":
        super().train(mode)
        self.base_head.eval()
        return self

    def forward(
        self,
        patch_tokens: torch.Tensor,
        image_patch: torch.Tensor,
        *,
        return_parts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            base_logits = self.base_head(patch_tokens)
        residual = self.local_branch(image_patch, base_logits)
        logits = base_logits + residual
        if return_parts:
            return logits, base_logits, residual
        return logits


def make_lidere_local_residual_from_payload(
    payload: dict[str, Any],
    device: torch.device | str,
) -> LiDeReLocalResidualReadout:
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
    head = LiDeReLocalResidualReadout(
        base_head,
        local_hidden_dim=int(cfg.get("local_hidden_dim", 48)),
        gaussian_sigma=float(cfg.get("gaussian_sigma", 2.0)),
    ).to(device)
    head.load_state_dict(payload["head"])
    head.eval()
    return head
