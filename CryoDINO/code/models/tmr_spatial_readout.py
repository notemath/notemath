from __future__ import annotations

"""TMR-style spatial-template residual for the frozen v38 LiDeRe readout.

The module deliberately leaves the v38 head intact.  Support templates are
frozen DINO token grids centred on selected support particles.  Their spatial
layout is retained during channel-wise correlation with every query tile.
Only the small correlation projection and residual heatmap branch are trained.
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.heatmap_head import infer_token_grid
from models.lidere_exact_readout import LiDeReExactCenterReadout


def _make_base_head(config: dict[str, Any], device: torch.device | str) -> LiDeReExactCenterReadout:
    return LiDeReExactCenterReadout(
        token_dim=int(config["token_dim"]),
        dim=int(config.get("dim", config.get("hidden_dim", 192))),
        output_grid=int(config.get("output_grid", 56)),
        base_grid=int(config.get("base_grid", max(1, int(config.get("output_grid", 56)) // 4))),
        token_grid=int(config.get("token_grid", 14)),
        n_heads=int(config.get("n_heads", 8)),
        out_bias=float(config.get("out_bias", 0.0)),
    ).to(device)


class V38TMRSpatialAuxReadout(nn.Module):
    """Frozen v38 logits plus a TMR-inspired spatial-template residual.

    ``template_tokens`` has shape ``[K, C, T, T]`` and comes only from the
    five support micrographs.  It is a buffer, not a trainable memory bank.
    The correlation is performed after a learned pointwise projection, but the
    two-dimensional template layout is never pooled away.
    """

    def __init__(
        self,
        base_head_config: dict[str, Any],
        template_tokens: torch.Tensor,
        correlation_dim: int = 64,
        context_dim: int = 64,
    ) -> None:
        super().__init__()
        if template_tokens.ndim != 4:
            raise ValueError(f"Expected templates [K,C,T,T], got {tuple(template_tokens.shape)}")
        template_grid = int(template_tokens.shape[-1])
        if template_grid < 1 or template_grid % 2 != 1:
            raise ValueError(f"Template grid must be positive and odd, got {template_grid}")

        self.base_head_config = dict(base_head_config)
        self.token_dim = int(base_head_config["token_dim"])
        self.token_grid = int(base_head_config.get("token_grid", 14))
        self.output_grid = int(base_head_config.get("output_grid", 56))
        self.template_count = int(template_tokens.shape[0])
        self.template_grid = template_grid
        self.correlation_dim = int(correlation_dim)
        self.context_dim = int(context_dim)
        if int(template_tokens.shape[1]) != self.token_dim:
            raise ValueError(
                f"Template channel count {template_tokens.shape[1]} does not match token_dim={self.token_dim}"
            )

        self.base_head = _make_base_head(self.base_head_config, device="cpu")
        for parameter in self.base_head.parameters():
            parameter.requires_grad_(False)

        self.register_buffer("template_tokens", template_tokens.detach().float().contiguous(), persistent=True)
        self.template_projection = nn.Conv2d(self.token_dim, self.correlation_dim, kernel_size=1, bias=False)
        self.context_projection = nn.Conv2d(self.token_dim, self.context_dim, kernel_size=1, bias=True)
        self.residual = nn.Sequential(
            nn.Conv2d(self.context_dim + self.template_count, self.context_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.context_dim, 1, kernel_size=1),
        )
        # Exact v38 behaviour at step zero. The residual branch can only add
        # evidence after training has learned a non-zero final projection.
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def load_base_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.base_head.load_state_dict(state, strict=True)
        for parameter in self.base_head.parameters():
            parameter.requires_grad_(False)

    def _feature_maps(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim != 3:
            raise ValueError(f"Expected patch tokens [B,N,C], got {tuple(patch_tokens.shape)}")
        grid = infer_token_grid(int(patch_tokens.shape[1]))
        if grid != self.token_grid:
            raise ValueError(f"Expected token grid {self.token_grid}x{self.token_grid}, got {grid}x{grid}")
        if int(patch_tokens.shape[-1]) != self.token_dim:
            raise ValueError(f"Expected token_dim={self.token_dim}, got {patch_tokens.shape[-1]}")
        return patch_tokens.reshape(patch_tokens.shape[0], grid, grid, self.token_dim).permute(0, 3, 1, 2).contiguous()

    def template_response(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Return one spatial-correlation map per support template, ``[B,K,H,W]``."""
        feature_map = self._feature_maps(patch_tokens)
        query = F.normalize(self.template_projection(feature_map), dim=1, eps=1e-6)
        templates = self.template_projection(self.template_tokens)
        templates = F.normalize(templates, dim=1, eps=1e-6)
        response = F.conv2d(query, templates, padding=self.template_grid // 2)
        # Query/template vectors are already L2-normalized along channels, so
        # each spatial dot product is a cosine similarity. Average only over
        # template positions, matching the official TMR cross-correlation.
        response = response / float(self.template_grid * self.template_grid)
        return response

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            base_logits = self.base_head(patch_tokens)
        feature_map = self._feature_maps(patch_tokens)
        response = self.template_response(patch_tokens)
        context = self.context_projection(feature_map)
        residual_grid = self.residual(torch.cat([context, response], dim=1))
        residual_logits = F.interpolate(
            residual_grid,
            size=(self.output_grid, self.output_grid),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        return base_logits + residual_logits


class V38TMRChannelwiseAuxReadout(nn.Module):
    """Frozen v38 logits plus channel-wise TMR spatial correlation.

    Unlike :class:`V38TMRSpatialAuxReadout`, this variant does not sum the
    projected channels inside the template matcher. It follows the official
    TMR matcher more closely: every channel is correlated spatially and is
    retained for the lightweight decoder. Multiple support templates are
    combined only along the template axis.
    """

    def __init__(
        self,
        base_head_config: dict[str, Any],
        template_tokens: torch.Tensor,
        correlation_dim: int = 64,
        context_dim: int = 64,
    ) -> None:
        super().__init__()
        if template_tokens.ndim != 4:
            raise ValueError(f"Expected templates [K,C,T,T], got {tuple(template_tokens.shape)}")
        template_grid = int(template_tokens.shape[-1])
        if template_grid < 1 or template_grid % 2 != 1:
            raise ValueError(f"Template grid must be positive and odd, got {template_grid}")

        self.base_head_config = dict(base_head_config)
        self.token_dim = int(base_head_config["token_dim"])
        self.token_grid = int(base_head_config.get("token_grid", 14))
        self.output_grid = int(base_head_config.get("output_grid", 56))
        self.template_count = int(template_tokens.shape[0])
        self.template_grid = template_grid
        self.correlation_dim = int(correlation_dim)
        self.context_dim = int(context_dim)
        if int(template_tokens.shape[1]) != self.token_dim:
            raise ValueError(
                f"Template channel count {template_tokens.shape[1]} does not match token_dim={self.token_dim}"
            )

        self.base_head = _make_base_head(self.base_head_config, device="cpu")
        for parameter in self.base_head.parameters():
            parameter.requires_grad_(False)

        self.register_buffer("template_tokens", template_tokens.detach().float().contiguous(), persistent=True)
        self.template_projection = nn.Conv2d(self.token_dim, self.correlation_dim, kernel_size=1, bias=False)
        self.context_projection = nn.Conv2d(self.token_dim, self.context_dim, kernel_size=1, bias=True)
        self.match_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.residual = nn.Sequential(
            nn.Conv2d(self.context_dim + self.correlation_dim, self.context_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.context_dim, 1, kernel_size=1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def load_base_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.base_head.load_state_dict(state, strict=True)
        for parameter in self.base_head.parameters():
            parameter.requires_grad_(False)

    def _feature_maps(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim != 3:
            raise ValueError(f"Expected patch tokens [B,N,C], got {tuple(patch_tokens.shape)}")
        grid = infer_token_grid(int(patch_tokens.shape[1]))
        if grid != self.token_grid:
            raise ValueError(f"Expected token grid {self.token_grid}x{self.token_grid}, got {grid}x{grid}")
        if int(patch_tokens.shape[-1]) != self.token_dim:
            raise ValueError(f"Expected token_dim={self.token_dim}, got {patch_tokens.shape[-1]}")
        return patch_tokens.reshape(patch_tokens.shape[0], grid, grid, self.token_dim).permute(0, 3, 1, 2).contiguous()

    def template_response(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Return channel-preserving support-template responses, ``[B,C,H,W]``."""
        feature_map = self._feature_maps(patch_tokens)
        query = self.template_projection(feature_map)
        templates = self.template_projection(self.template_tokens)
        batch, channels, height, width = query.shape
        area = self.template_grid * self.template_grid
        query_patches = F.unfold(
            query,
            kernel_size=self.template_grid,
            padding=self.template_grid // 2,
        ).reshape(batch, channels, area, height * width)
        template_patches = templates.flatten(2)
        responses = torch.einsum("bcan,kca->bkcn", query_patches, template_patches)
        responses = responses / float(area)
        response = responses.amax(dim=1).reshape(batch, channels, height, width)
        return response * self.match_scale

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            base_logits = self.base_head(patch_tokens)
        feature_map = self._feature_maps(patch_tokens)
        response = self.template_response(patch_tokens)
        context = self.context_projection(feature_map)
        residual_grid = self.residual(torch.cat([context, response], dim=1))
        residual_logits = F.interpolate(
            residual_grid,
            size=(self.output_grid, self.output_grid),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        return base_logits + residual_logits


def make_v38_tmr_spatial_from_payload(
    payload: dict[str, Any], device: torch.device | str
) -> V38TMRSpatialAuxReadout:
    config = dict(payload.get("head_config", {}))
    base_config = dict(config["base_head_config"])
    template_shape = tuple(int(value) for value in config["template_shape"])
    template_tokens = torch.zeros(template_shape, dtype=torch.float32)
    head = V38TMRSpatialAuxReadout(
        base_head_config=base_config,
        template_tokens=template_tokens,
        correlation_dim=int(config.get("correlation_dim", 64)),
        context_dim=int(config.get("context_dim", 64)),
    ).to(device)
    head.load_state_dict(payload["head"], strict=True)
    for parameter in head.base_head.parameters():
        parameter.requires_grad_(False)
    head.eval()
    return head


def make_v38_tmr_channelwise_from_payload(
    payload: dict[str, Any], device: torch.device | str
) -> V38TMRChannelwiseAuxReadout:
    config = dict(payload.get("head_config", {}))
    base_config = dict(config["base_head_config"])
    template_shape = tuple(int(value) for value in config["template_shape"])
    template_tokens = torch.zeros(template_shape, dtype=torch.float32)
    head = V38TMRChannelwiseAuxReadout(
        base_head_config=base_config,
        template_tokens=template_tokens,
        correlation_dim=int(config.get("correlation_dim", 64)),
        context_dim=int(config.get("context_dim", 64)),
    ).to(device)
    head.load_state_dict(payload["head"], strict=True)
    for parameter in head.base_head.parameters():
        parameter.requires_grad_(False)
    head.eval()
    return head
