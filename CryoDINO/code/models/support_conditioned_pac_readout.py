"""Appearance calibration over a frozen LiDeRe center readout.

The active PAC path intentionally has no support-conditioned semantic reader,
prototype memory, or semantic extent branch.  It calibrates only the frozen
LiDeRe base-center logit ``B`` using local cryo-EM appearance features ``A``
and the confidence map ``sigmoid(B)``.  The residual branch is zero
initialized, so a newly created PAC model is identical to LiDeRe before
support-only PAC training.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.pac_components import ResidualContextBlock, group_count
from models.lidere_exact_readout import (
    LiDeReExactCenterReadout,
    make_lidere_exact_from_payload,
)


def _gaussian_kernel(size: int, sigma: float) -> torch.Tensor:
    if int(size) % 2 == 0:
        raise ValueError("Gaussian kernel size must be odd")
    axis = torch.arange(int(size), dtype=torch.float32) - (int(size) - 1) / 2.0
    kernel = torch.exp(-axis.square() / (2.0 * float(sigma) ** 2))
    kernel = kernel / kernel.sum()
    return torch.outer(kernel, kernel)[None, None]


class CryoAppearanceEncoder(nn.Module):
    """Encode fixed local frequency, contrast, and shape evidence."""

    CHANNEL_NAMES = (
        "raw", "low_small", "low_large", "high", "band", "laplacian",
        "gradient", "local_std",
    )

    def __init__(
        self, output_grid: int, hidden_dim: int = 64,
        dropped_channels: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        self.output_grid = int(output_grid)
        self.hidden_dim = int(hidden_dim)
        unknown = set(dropped_channels) - set(self.CHANNEL_NAMES)
        if unknown:
            raise ValueError(f"Unknown appearance channels: {sorted(unknown)}")
        self.dropped_channels = tuple(dropped_channels)
        self.register_buffer(
            "gaussian_small",
            _gaussian_kernel(7, 1.5),
            persistent=False,
        )
        self.register_buffer(
            "gaussian_large",
            _gaussian_kernel(17, 4.0),
            persistent=False,
        )
        self.register_buffer(
            "laplacian",
            torch.tensor(
                [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
                dtype=torch.float32,
            )[None, None],
            persistent=False,
        )
        self.register_buffer(
            "sobel_x",
            torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                dtype=torch.float32,
            )[None, None]
            / 8.0,
            persistent=False,
        )
        self.register_buffer(
            "sobel_y",
            torch.tensor(
                [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                dtype=torch.float32,
            )[None, None]
            / 8.0,
            persistent=False,
        )
        mid = max(24, self.hidden_dim // 2)
        self.encoder = nn.Sequential(
            nn.Conv2d(8, mid, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(group_count(mid), mid),
            nn.SiLU(),
            nn.Conv2d(mid, self.hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(group_count(self.hidden_dim), self.hidden_dim),
            nn.SiLU(),
            ResidualContextBlock(self.hidden_dim),
            ResidualContextBlock(self.hidden_dim),
        )

    @staticmethod
    def _standardize(value: torch.Tensor) -> torch.Tensor:
        mean = value.mean(dim=(-2, -1), keepdim=True)
        std = value.std(dim=(-2, -1), keepdim=True, unbiased=False)
        return (value - mean) / (std + 1e-4)

    def fixed_channels(self, image_patch: torch.Tensor) -> torch.Tensor:
        if image_patch.ndim != 4 or int(image_patch.shape[1]) != 1:
            raise ValueError(
                f"Expected image_patch [B,1,H,W], got {tuple(image_patch.shape)}"
            )
        raw = image_patch.float()
        low_small = F.conv2d(raw, self.gaussian_small.to(raw), padding=3)
        low_large = F.conv2d(raw, self.gaussian_large.to(raw), padding=8)
        high = raw - low_small
        band = low_small - low_large
        laplacian = F.conv2d(raw, self.laplacian.to(raw), padding=1)
        grad_x = F.conv2d(raw, self.sobel_x.to(raw), padding=1)
        grad_y = F.conv2d(raw, self.sobel_y.to(raw), padding=1)
        gradient = torch.sqrt(grad_x.square() + grad_y.square() + 1e-8)
        local_mean = F.avg_pool2d(raw, kernel_size=9, stride=1, padding=4)
        local_second = F.avg_pool2d(raw.square(), kernel_size=9, stride=1, padding=4)
        local_std = (local_second - local_mean.square()).clamp_min(0.0).sqrt()
        channels = [
            raw,
            low_small,
            low_large,
            high,
            band,
            laplacian,
            gradient,
            local_std,
        ]
        standardized = [self._standardize(value) for value in channels]
        for index, name in enumerate(self.CHANNEL_NAMES):
            if name in self.dropped_channels:
                standardized[index] = torch.zeros_like(standardized[index])
        return torch.cat(standardized, dim=1)

    def forward(self, image_patch: torch.Tensor) -> torch.Tensor:
        features = self.encoder(self.fixed_channels(image_patch))
        if features.shape[-2:] != (self.output_grid, self.output_grid):
            features = F.interpolate(
                features,
                size=(self.output_grid, self.output_grid),
                mode="bilinear",
                align_corners=False,
            )
        return features


class LiDeRePACReadout(nn.Module):
    """PAC calibration using only frozen LiDeRe center logits and appearance.

    PAC receives ``[A, B, sigmoid(B)]`` where ``A`` is the 64-channel local
    appearance representation and ``B`` is the frozen LiDeRe center logit.
    No support-conditioned semantic reader is instantiated or queried.
    """

    requires_image_input = True

    def __init__(
        self,
        base_head: LiDeReExactCenterReadout,
        *,
        appearance_dim: int = 64,
        calibration_blocks: int = 2,
        dropped_appearance_channels: tuple[str, ...] = (),
        radial_branch_enabled: bool = True,
    ) -> None:
        super().__init__()
        self.base_head = base_head
        self.output_grid = int(base_head.output_grid)
        self.appearance_dim = int(appearance_dim)
        self.radial_branch_enabled = bool(radial_branch_enabled)
        self.appearance = CryoAppearanceEncoder(
            output_grid=self.output_grid,
            hidden_dim=self.appearance_dim,
            dropped_channels=dropped_appearance_channels,
        )

        fusion_dim = max(48, self.appearance_dim)
        self.calibration = nn.Sequential(
            nn.Conv2d(
                self.appearance_dim + 2,
                fusion_dim,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(group_count(fusion_dim), fusion_dim),
            nn.SiLU(),
            *[
                ResidualContextBlock(fusion_dim)
                for _ in range(max(1, int(calibration_blocks)))
            ],
        )
        self.radial_out = nn.Conv2d(fusion_dim, 1, kernel_size=1)
        self.gate_out = nn.Conv2d(fusion_dim, 1, kernel_size=1)
        self.residual_out = nn.Conv2d(fusion_dim + 2, 1, kernel_size=1)

        nn.init.constant_(self.gate_out.bias, -1.0)
        nn.init.zeros_(self.residual_out.weight)
        nn.init.zeros_(self.residual_out.bias)

        for parameter in self.base_head.parameters():
            parameter.requires_grad_(False)
        self.base_head.eval()

    def train(self, mode: bool = True) -> "LiDeRePACReadout":
        super().train(mode)
        self.base_head.eval()
        return self

    def trainable_parameters(self):
        for name, parameter in self.named_parameters():
            if (not name.startswith("base_head.")
                    and (self.radial_branch_enabled or not name.startswith("radial_out."))
                    and parameter.requires_grad):
                yield parameter

    def forward(
        self,
        patch_tokens: torch.Tensor,
        image_patch: torch.Tensor,
        *,
        return_parts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.no_grad():
            base_logits = self.base_head(patch_tokens)
        appearance = self.appearance(image_patch)
        size = appearance.shape[-2:]
        base_center = F.interpolate(
            base_logits[:, None],
            size=size,
            mode="bilinear",
            align_corners=False,
        )
        calibrated = self.calibration(
            torch.cat([appearance, base_center, base_center.sigmoid()], dim=1)
        )
        radial_logits = (
            self.radial_out(calibrated)[:, 0]
            if self.radial_branch_enabled else torch.zeros_like(calibrated[:, 0])
        )
        gate = self.gate_out(calibrated).sigmoid()
        raw_residual = self.residual_out(
            torch.cat(
                [
                    calibrated,
                    radial_logits[:, None],
                    base_center,
                ],
                dim=1,
            )
        )
        residual = (gate * raw_residual)[:, 0]
        if residual.shape[-2:] != base_logits.shape[-2:]:
            output_size = base_logits.shape[-2:]
            residual = F.interpolate(
                residual[:, None],
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            radial_logits = F.interpolate(
                radial_logits[:, None],
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            gate = F.interpolate(
                gate,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
        center_logits = base_logits + residual
        if return_parts:
            return center_logits, {
                "base_logits": base_logits,
                "center_residual": residual,
                "radial_logits": radial_logits,
                "calibration_gate": gate[:, 0],
            }
        return center_logits


def make_lidere_pac_from_payload(
    payload: dict[str, Any],
    device: torch.device | str,
) -> LiDeRePACReadout:
    base_payload = payload.get("base_payload")
    if not isinstance(base_payload, dict):
        raise ValueError(
            "LiDeRe PAC checkpoint is missing embedded base_payload. "
            "Active PAC checkpoints must embed a frozen LiDeRe readout."
        )
    base_head = make_lidere_exact_from_payload(base_payload, device)
    cfg = dict(payload.get("head_config", {}))
    head = LiDeRePACReadout(
        base_head,
        appearance_dim=int(cfg.get("appearance_dim", 64)),
        calibration_blocks=int(cfg.get("calibration_blocks", 2)),
        dropped_appearance_channels=tuple(cfg.get("dropped_appearance_channels", ())),
        radial_branch_enabled=bool(cfg.get("radial_branch_enabled", True)),
    ).to(device)
    head.load_state_dict(payload["head"])
    head.eval()
    return head
