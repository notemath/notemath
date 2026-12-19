"""Support-only crop targets and losses for direct LiDeRe PAC training."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from train_heatmap_head import HeatmapCropDataset
from train_lidere_exact_readout import gaussian_focal_loss


class PACHeatmapCropDataset(HeatmapCropDataset):
    """Generate center and radial targets from support GT coordinates only."""

    def __init__(
        self,
        *args,
        particle_radius_grid: float,
        augment: bool,
        contrast_jitter: float = 0.15,
        noise_std: float = 0.025,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.particle_radius_grid = float(particle_radius_grid)
        self.augment = bool(augment)
        self.contrast_jitter = float(contrast_jitter)
        self.noise_std = float(noise_std)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        patch, center = super().__getitem__(index)
        sigma = max(float(self.target_sigma), 1e-3)
        radius = max(float(self.particle_radius_grid), sigma)
        exponent = (sigma / radius) ** 2
        positive = center > 1e-7
        radial = torch.zeros_like(center)
        radial[positive] = center[positive].clamp_min(1e-7).pow(exponent)
        radius_level = float(np.exp(-0.5))
        extent = torch.sigmoid((radial - radius_level) / 0.045)
        extent = torch.where(positive, extent, torch.zeros_like(extent))

        if self.augment:
            rng = np.random.default_rng(self.seed + int(index) * 130363 + 17)
            k = int(rng.integers(0, 4))
            if k:
                patch = torch.rot90(patch, k=k, dims=(-2, -1))
                center = torch.rot90(center, k=k, dims=(-2, -1))
                extent = torch.rot90(extent, k=k, dims=(-2, -1))
                radial = torch.rot90(radial, k=k, dims=(-2, -1))
            if float(rng.random()) < 0.5:
                patch = torch.flip(patch, dims=(-1,))
                center = torch.flip(center, dims=(-1,))
                extent = torch.flip(extent, dims=(-1,))
                radial = torch.flip(radial, dims=(-1,))
            if float(rng.random()) < 0.5:
                patch = torch.flip(patch, dims=(-2,))
                center = torch.flip(center, dims=(-2,))
                extent = torch.flip(extent, dims=(-2,))
                radial = torch.flip(radial, dims=(-2,))
            contrast = float(
                rng.uniform(1.0 - self.contrast_jitter, 1.0 + self.contrast_jitter)
            )
            patch = patch * contrast
            if self.noise_std > 0:
                generator = torch.Generator().manual_seed(
                    self.seed + int(index) * 65537 + 31
                )
                patch = patch + torch.randn(
                    patch.shape,
                    generator=generator,
                    dtype=patch.dtype,
                ) * self.noise_std
        return patch, center, extent, radial


def ranking_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    margin: float = 0.75,
) -> torch.Tensor:
    """Separate true center cells from the strongest background cells."""
    losses: list[torch.Tensor] = []
    for sample_logits, sample_target in zip(logits, target):
        positive = sample_logits[sample_target >= 0.70]
        negative = sample_logits[sample_target <= 0.02]
        if positive.numel() == 0 or negative.numel() == 0:
            continue
        hard_count = min(int(negative.numel()), max(32, int(positive.numel()) * 8))
        hard_negative = negative.topk(k=hard_count).values
        losses.append(F.softplus(float(margin) + hard_negative.mean() - positive.mean()))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def direct_pac_loss(
    center_logits: torch.Tensor,
    parts: dict[str, torch.Tensor],
    center_target: torch.Tensor,
    extent_target: torch.Tensor,
    radial_target: torch.Tensor,
    *,
    pos_weight: float,
    focal_weight: float,
    ranking_weight: float,
    residual_weight: float,
    radial_weight: float,
    bce_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Direct-PAC loss without semantic extent or consistency branches."""
    center_weight = 1.0 + center_target * float(pos_weight)
    center_bce = F.binary_cross_entropy_with_logits(
        center_logits,
        center_target,
        weight=center_weight,
    )
    focal = gaussian_focal_loss(center_logits, center_target, alpha=2.0, beta=4.0)
    ranking = ranking_loss(center_logits, center_target)
    residual_l2 = parts["center_residual"].square().mean()
    radial = parts["radial_logits"].sigmoid()
    radial_l1 = F.smooth_l1_loss(radial, radial_target, reduction="none")
    radial_l1 = (radial_l1 * (1.0 + 2.0 * extent_target)).mean()
    total = (
        float(bce_weight) * center_bce
        + float(focal_weight) * focal
        + float(ranking_weight) * ranking
        + float(residual_weight) * residual_l2
        + float(radial_weight) * radial_l1
    )
    return total, {
        "center_bce": center_bce,
        "focal": focal,
        "ranking": ranking,
        "residual_l2": residual_l2,
        "radial_l1": radial_l1,
    }
