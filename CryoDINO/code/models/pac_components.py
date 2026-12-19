"""Reusable building blocks for the direct LiDeRe PAC calibration path."""
from __future__ import annotations

import torch
import torch.nn as nn


def group_count(channels: int) -> int:
    """Choose a valid, small GroupNorm group count."""
    for value in (8, 4, 2):
        if int(channels) % value == 0:
            return value
    return 1


class ResidualContextBlock(nn.Module):
    """Depthwise multi-dilation context block with a residual connection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        channels = int(channels)
        branch_channels = max(8, channels // 3)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                        groups=channels,
                        bias=False,
                    ),
                    nn.Conv2d(channels, branch_channels, kernel_size=1, bias=False),
                    nn.GroupNorm(group_count(branch_channels), branch_channels),
                    nn.SiLU(),
                )
                for dilation in (1, 2, 3)
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(3 * branch_channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(group_count(channels), channels),
            nn.SiLU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.fuse(
            torch.cat([branch(value) for branch in self.branches], dim=1)
        )
