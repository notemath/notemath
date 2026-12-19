"""CryoMAE-inspired masked-token adapter for the v38 DINO/LiDeRe pipeline.

The DINOv3 backbone remains frozen.  This module only contains a small
residual adapter and a masked-patch reconstruction decoder.  It is kept
separate from the v38 readout so that the original method remains unchanged.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.heatmap_head import patch_tokens_from_features


class CryoMAEResidualTokenAdapter(nn.Module):
    """Small identity-initialized adapter over concatenated DINO patch tokens."""

    def __init__(self, token_dim: int, bottleneck_dim: int = 256, residual_scale: float = 0.1) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.residual_scale = float(residual_scale)
        self.norm = nn.LayerNorm(self.token_dim)
        self.down = nn.Linear(self.token_dim, self.bottleneck_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(self.bottleneck_dim, self.token_dim)
        # Start exactly at the v38 representation.  The self-supervised branch
        # must earn any change rather than replacing the established baseline.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.shape[-1] != self.token_dim:
            raise ValueError(f"Expected [B,N,{self.token_dim}] tokens, got {tuple(tokens.shape)}")
        return tokens + self.residual_scale * self.up(self.act(self.down(self.norm(tokens))))


class MaskedPatchDecoder(nn.Module):
    """Per-token decoder matching the 16x16 MAE patch reconstruction target."""

    def __init__(self, token_dim: int, patch_size: int = 16, hidden_dim: int = 256) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.patch_size = int(patch_size)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(self.token_dim),
            nn.Linear(self.token_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.patch_size * self.patch_size),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.shape[-1] != self.token_dim:
            raise ValueError(f"Expected [B,N,{self.token_dim}] tokens, got {tuple(tokens.shape)}")
        return self.net(tokens)


class CryoMAEProjectionHead(nn.Module):
    """Training-only projection head for self-cross/PU objectives."""

    def __init__(self, token_dim: int, hidden_dim: int = 256, output_dim: int = 128) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(self.token_dim),
            nn.Linear(self.token_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.output_dim),
        )

    def forward(self, pooled_tokens: torch.Tensor) -> torch.Tensor:
        if pooled_tokens.ndim != 2 or pooled_tokens.shape[-1] != self.token_dim:
            raise ValueError(f"Expected pooled tokens [B,{self.token_dim}], got {tuple(pooled_tokens.shape)}")
        return F.normalize(self.net(pooled_tokens), dim=-1)


def patchify(images: torch.Tensor, patch_size: int = 16) -> torch.Tensor:
    """Convert [B,1,H,W] images to [B,N,patch_size**2] patches."""
    if images.ndim != 4 or images.shape[1] != 1:
        raise ValueError(f"Expected grayscale images [B,1,H,W], got {tuple(images.shape)}")
    p = int(patch_size)
    b, c, h, w = images.shape
    if h % p or w % p:
        raise ValueError(f"Image size {(h, w)} is not divisible by patch size {p}")
    x = images.reshape(b, c, h // p, p, w // p, p)
    x = torch.einsum("bchpwq->bhwpqc", x)
    return x.reshape(b, (h // p) * (w // p), p * p * c)


def random_patch_mask(
    images: torch.Tensor,
    mask_ratio: float = 0.75,
    patch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask image patches with their per-image mean, returning image and [B,N] mask."""
    if not 0.0 <= float(mask_ratio) < 1.0:
        raise ValueError(f"mask_ratio must be in [0,1), got {mask_ratio}")
    p = int(patch_size)
    patches = patchify(images, p)
    b, n, _ = patches.shape
    num_mask = int(round(n * float(mask_ratio)))
    noise = torch.rand(b, n, device=images.device)
    order = torch.argsort(noise, dim=1)
    mask = torch.zeros(b, n, device=images.device, dtype=images.dtype)
    if num_mask:
        mask.scatter_(1, order[:, :num_mask], 1.0)
    image_patches = patches.clone()
    fill = patches.mean(dim=1, keepdim=True)
    image_patches = torch.where(mask.unsqueeze(-1).bool(), fill, image_patches)
    h, w = images.shape[-2:]
    masked = image_patches.reshape(b, h // p, w // p, p, p).permute(0, 1, 3, 2, 4).reshape_as(images)
    return masked, mask


def masked_reconstruction_loss(
    prediction: torch.Tensor,
    target_images: torch.Tensor,
    mask: torch.Tensor,
    patch_size: int = 16,
) -> torch.Tensor:
    target = patchify(target_images, patch_size)
    mse = (prediction - target).pow(2).mean(dim=-1)
    return (mse * mask).sum() / mask.sum().clamp_min(1.0)


def dino_patch_tokens_with_layers(
    model: torch.nn.Module,
    batch: torch.Tensor,
    num_register_tokens: int,
    feature_concat_layers: list[int],
) -> torch.Tensor:
    """Differentiable DINO token extraction; gradients stop at frozen DINO weights."""
    if not hasattr(model, "backbone") or not hasattr(model, "_prepare_input"):
        raise TypeError("Expected the local FrozenDinoMLP baseline model")
    x = model._prepare_input(batch)  # noqa: SLF001
    activations: dict[int, torch.Tensor] = {}
    handles = []
    for layer_i in feature_concat_layers:
        if layer_i < 0 or layer_i >= len(model.backbone.blocks):
            raise ValueError(f"Invalid DINO block index {layer_i}")
        handles.append(
            model.backbone.blocks[layer_i].register_forward_hook(
                lambda module, inputs, output, layer_i=layer_i: activations.__setitem__(layer_i, output)
            )
        )
    try:
        features = model.backbone.forward_features(x)
    finally:
        for handle in handles:
            handle.remove()
    parts = [patch_tokens_from_features(features, num_register_tokens=num_register_tokens)]
    for layer_i in feature_concat_layers:
        if layer_i not in activations:
            raise RuntimeError(f"DINO block {layer_i} did not produce an activation")
        parts.append(patch_tokens_from_features(activations[layer_i], num_register_tokens=num_register_tokens))
    return torch.cat(parts, dim=2)


def attach_adapter(model: torch.nn.Module, checkpoint: str | Any, device: torch.device | str) -> dict[str, Any]:
    """Load a v67 adapter checkpoint onto an existing frozen DINO model."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(payload.get("adapter_config", {}))
    adapter = CryoMAEResidualTokenAdapter(
        token_dim=int(cfg["token_dim"]),
        bottleneck_dim=int(cfg.get("bottleneck_dim", 256)),
        residual_scale=float(cfg.get("residual_scale", 0.1)),
    ).to(device)
    adapter.load_state_dict(payload["adapter"])
    adapter.eval()
    model._cryomae_token_adapter = adapter  # type: ignore[attr-defined]
    model._cryomae_token_adapter_config = cfg  # type: ignore[attr-defined]
    return payload


def apply_optional_adapter(tokens: torch.Tensor, model: torch.nn.Module) -> torch.Tensor:
    adapter = getattr(model, "_cryomae_token_adapter", None)
    if adapter is None:
        return tokens
    return adapter(tokens)
