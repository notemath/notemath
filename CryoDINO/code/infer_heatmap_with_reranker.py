#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from hard_negative_utils import (  # noqa: E402
    evaluate_predictions,
    load_config,
    load_gt,
    require_path,
    resolve_checkpoint,
    runtime_config,
    save_overlay,
    write_particles,
    write_rows,
)
from models.candidate_reranker import CandidateQualityReranker  # noqa: E402
from models.cryomae_selfsupervised_adapter import apply_optional_adapter  # noqa: E402
from models.heatmap_head import LightweightHeatmapHead, infer_token_grid, patch_tokens_from_features  # noqa: E402
from repro.cryomae.reproduce import (  # noqa: E402
    CryoPPP,
    PAPER_DIAMETERS,
    distance_nms,
    effective_window_size,
    exemplar_features,
    load_gray,
    load_model_from_checkpoint,
    normalize_patch,
    prepare_region,
    resize_region,
)


def display_image(arr: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    return np.clip((arr - lo) / (hi - lo + 1e-6) * 255.0, 0, 255).astype(np.uint8)


def load_reranker(path: Path, device: torch.device) -> tuple[CandidateQualityReranker, dict[str, Any]]:
    payload = torch.load(require_path(path, "reranker checkpoint"), map_location="cpu", weights_only=False)
    scalar_features = list(payload.get("scalar_features", []))
    use_scalar = bool(payload.get("use_scalar_features", bool(scalar_features)))
    model = CandidateQualityReranker(
        feature_dim=int(payload["feature_dim"]),
        num_scalar_features=len(scalar_features) if use_scalar else 0,
        hidden_dim=int(payload.get("hidden_dim", 128)),
        dropout=float(payload.get("dropout", 0.2)),
    )
    model.load_state_dict(payload["model"])
    model.to(device)
    model.eval()
    return model, payload


def _parse_feature_concat_layers(feature_concat_layers: Any = None) -> list[int]:
    if feature_concat_layers is None or feature_concat_layers == "":
        return []
    if isinstance(feature_concat_layers, str):
        return [int(item.strip()) for item in feature_concat_layers.split(",") if item.strip()]
    return [int(item) for item in feature_concat_layers]


def dino_patch_tokens(
    model: torch.nn.Module,
    batch: torch.Tensor,
    num_register_tokens: int,
    feature_concat_layers: Any = None,
) -> torch.Tensor:
    if not hasattr(model, "backbone") or not hasattr(model, "_prepare_input"):
        raise TypeError("Heatmap inference expects the local FrozenDinoMLP baseline model")
    x = model._prepare_input(batch)  # noqa: SLF001 - local research wrapper exposes this helper.
    concat_layers = _parse_feature_concat_layers(feature_concat_layers)
    activations: dict[int, torch.Tensor] = {}
    handles = []
    if concat_layers:
        if not hasattr(model.backbone, "blocks"):
            raise TypeError("feature_concat_layers requires a backbone with a blocks attribute")
        for layer_i in concat_layers:
            if layer_i < 0 or layer_i >= len(model.backbone.blocks):
                raise ValueError(f"feature_concat_layers contains invalid layer {layer_i}")
            handles.append(
                model.backbone.blocks[layer_i].register_forward_hook(
                    lambda module, inputs, output, layer_i=layer_i: activations.__setitem__(layer_i, output.detach())
                )
            )
    with torch.no_grad():
        try:
            features = model.backbone.forward_features(x)
        finally:
            for handle in handles:
                handle.remove()
    final_tokens = patch_tokens_from_features(features, num_register_tokens=num_register_tokens)
    if not concat_layers:
        return apply_optional_adapter(final_tokens, model)
    parts = [final_tokens]
    for layer_i in concat_layers:
        if layer_i not in activations:
            raise RuntimeError(f"Did not capture DINO activation for layer {layer_i}")
        parts.append(patch_tokens_from_features(activations[layer_i], num_register_tokens=num_register_tokens))
    return apply_optional_adapter(torch.cat(parts, dim=2), model)


def forward_heatmap_head(
    head: torch.nn.Module,
    tokens: torch.Tensor,
    image_patch: torch.Tensor,
) -> torch.Tensor:
    """Call token-only or token-plus-image dense readouts uniformly."""
    if bool(getattr(head, "requires_image_input", False)):
        return head(tokens, image_patch)
    return head(tokens)


def tile_positions(length: int, window: int, stride: int) -> list[int]:
    if length <= window:
        return [0]
    values = list(range(0, max(1, length - window + 1), stride))
    last = length - window
    if values[-1] != last:
        values.append(last)
    return values


def tile_tensor(image: np.ndarray, x0: int, y0: int, window: int, crop_size: int, normalize_mode: str) -> torch.Tensor:
    crop = image[y0 : y0 + window, x0 : x0 + window]
    if crop.shape != (window, window):
        padded = np.zeros((window, window), dtype=np.float32)
        padded[: crop.shape[0], : crop.shape[1]] = crop
        crop = padded
    return normalize_patch(resize_region(crop, crop_size), normalize_mode)


def local_maxima_mask(prob: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(prob[None, None].astype(np.float32))
    pooled = F.max_pool2d(tensor, kernel_size=3, stride=1, padding=1)
    return (tensor == pooled).squeeze().numpy()


def _stitch_weights(grid: int, floor: float = 0.05) -> np.ndarray:
    """Smooth tile blending weights with non-zero image-border support."""
    if grid <= 1:
        return np.ones((grid, grid), dtype=np.float32)
    axis = np.hanning(grid).astype(np.float32)
    weights = np.outer(axis, axis)
    weights /= float(weights.max() + 1e-8)
    return np.maximum(weights, float(floor)).astype(np.float32)


def _subpixel_peak_offsets(
    logits: np.ndarray,
    valid: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine lattice maxima with a bounded 1-D quadratic fit per axis.

    The readout produces one logit per dense lattice cell.  A local maximum
    frequently lies between cells, especially when a particle falls near a
    sliding-window boundary.  The fit is intentionally local and never moves
    a peak by more than half a lattice cell, so it cannot create a new peak or
    alter candidate ordering.
    """
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    dx = np.zeros(len(rows), dtype=np.float32)
    dy = np.zeros(len(rows), dtype=np.float32)
    height, width = logits.shape
    for index, (row, col) in enumerate(zip(rows, cols)):
        if not (0 < row < height - 1 and 0 < col < width - 1):
            continue
        if not (valid[row, col - 1] and valid[row, col + 1]):
            continue
        if not (valid[row - 1, col] and valid[row + 1, col]):
            continue
        center = float(logits[row, col])
        left, right = float(logits[row, col - 1]), float(logits[row, col + 1])
        up, down = float(logits[row - 1, col]), float(logits[row + 1, col])
        denom_x = left - 2.0 * center + right
        denom_y = up - 2.0 * center + down
        if denom_x < -1e-8:
            dx[index] = float(np.clip(0.5 * (left - right) / denom_x, -0.5, 0.5))
        if denom_y < -1e-8:
            dy[index] = float(np.clip(0.5 * (up - down) / denom_y, -0.5, 0.5))
    return dx, dy


@torch.no_grad()
def stitched_heatmap_logit_map(
    model: torch.nn.Module,
    head: torch.nn.Module,
    image: np.ndarray,
    cfg,
    heatmap_window: int,
    heatmap_stride: int,
    batch_size: int,
    num_register_tokens: int,
    feature_concat_layers: Any = None,
    progress_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return a Hann-blended micrograph logit map before peak extraction.

    This is the map-building half of :func:`stitched_heatmap_candidates`.
    Keeping it public lets support-only experiments combine multiple physical
    fields of view before any threshold, top-k, or NMS decision is made.
    """
    device = next(model.parameters()).device
    h, w = image.shape
    xs = tile_positions(w, int(heatmap_window), int(heatmap_stride))
    ys = tile_positions(h, int(heatmap_window), int(heatmap_stride))
    tiles = [(x, y) for y in ys for x in xs]
    if not tiles:
        return (
            np.empty((0, 0), dtype=np.float32),
            np.empty((0, 0), dtype=bool),
            0.0,
        )

    sum_logits: np.ndarray | None = None
    sum_weights: np.ndarray | None = None
    pixel_size = 0.0
    blend: np.ndarray | None = None
    started = time.time()
    for start in tqdm(
        range(0, len(tiles), max(1, int(batch_size))),
        desc="global heatmap logit map",
    ):
        batch_tiles = tiles[start : start + max(1, int(batch_size))]
        batch = torch.stack(
            [
                tile_tensor(
                    image,
                    x0,
                    y0,
                    int(heatmap_window),
                    cfg.crop_size,
                    cfg.normalize_mode,
                )
                for x0, y0 in batch_tiles
            ]
        ).to(device)
        tokens = dino_patch_tokens(
            model,
            batch,
            int(num_register_tokens),
            feature_concat_layers=feature_concat_layers,
        )
        tile_logits = forward_heatmap_head(head, tokens, batch).detach().float().cpu().numpy()
        grid = int(tile_logits.shape[-1])
        if sum_logits is None:
            pixel_size = float(heatmap_window) / float(grid)
            global_h = int(math.ceil(float(h) / pixel_size))
            global_w = int(math.ceil(float(w) / pixel_size))
            sum_logits = np.zeros((global_h, global_w), dtype=np.float32)
            sum_weights = np.zeros((global_h, global_w), dtype=np.float32)
            blend = _stitch_weights(grid)
        assert sum_weights is not None and blend is not None
        rows, cols = np.indices((grid, grid), dtype=np.float32)
        for (x0, y0), logits in zip(batch_tiles, tile_logits):
            x_centers = (
                float(x0)
                + (cols + 0.5) * float(heatmap_window) / float(grid)
            )
            y_centers = (
                float(y0)
                + (rows + 0.5) * float(heatmap_window) / float(grid)
            )
            gx = np.rint(x_centers / pixel_size - 0.5).astype(np.int64)
            gy = np.rint(y_centers / pixel_size - 0.5).astype(np.int64)
            valid_tile = (
                (gx >= 0)
                & (gy >= 0)
                & (gx < sum_logits.shape[1])
                & (gy < sum_logits.shape[0])
            )
            np.add.at(
                sum_logits,
                (gy[valid_tile], gx[valid_tile]),
                (logits * blend)[valid_tile],
            )
            np.add.at(
                sum_weights,
                (gy[valid_tile], gx[valid_tile]),
                blend[valid_tile],
            )
        if progress_path is not None:
            payload = {
                "status": "running",
                "stage": "global_heatmap_logit_map",
                "tiles_done": min(start + len(batch_tiles), len(tiles)),
                "tiles_total": len(tiles),
                "percent": (
                    100.0
                    * min(start + len(batch_tiles), len(tiles))
                    / max(1, len(tiles))
                ),
                "elapsed_seconds": time.time() - started,
            }
            tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n")
            tmp.replace(progress_path)

    assert sum_logits is not None and sum_weights is not None
    valid = sum_weights > 0
    fused_logits = np.full_like(sum_logits, -20.0, dtype=np.float32)
    fused_logits[valid] = sum_logits[valid] / sum_weights[valid]
    if progress_path is not None:
        payload = {
            "status": "done",
            "stage": "global_heatmap_logit_map_ready",
            "tiles_done": len(tiles),
            "tiles_total": len(tiles),
            "percent": 100.0,
            "elapsed_seconds": time.time() - started,
        }
        tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(progress_path)
    return fused_logits, valid, float(pixel_size)


def gaussian_kernel_softargmax(
    scoremaps: np.ndarray,
    temperature: float = 0.04,
    sigma: float = 2.0,
) -> np.ndarray:
    """Return sub-cell ``(x, y)`` peaks using a Gaussian-localized soft-argmax.

    This is the keypoint readout used by INSID3, adapted to NumPy score maps.
    A Gaussian window centered on each hard argmax prevents unrelated peaks
    elsewhere in the map from pulling the expectation.  The function only
    refines an existing peak; candidate creation and ranking remain unchanged.
    """
    maps = np.asarray(scoremaps, dtype=np.float32)
    if maps.ndim == 2:
        maps = maps[None]
    if maps.ndim != 3:
        raise ValueError(f"scoremaps must have shape [N,H,W] or [H,W], got {maps.shape}")
    if float(temperature) <= 0.0:
        raise ValueError("temperature must be positive")
    if float(sigma) <= 0.0:
        raise ValueError("sigma must be positive")
    count, height, width = maps.shape
    if count == 0:
        return np.empty((0, 2), dtype=np.float32)

    flat_argmax = np.argmax(maps.reshape(count, -1), axis=1)
    peak_y = (flat_argmax // width).astype(np.float32)
    peak_x = (flat_argmax % width).astype(np.float32)
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    distance2 = (
        (xx[None] - peak_x[:, None, None]) ** 2
        + (yy[None] - peak_y[:, None, None]) ** 2
    )
    gaussian = np.exp(-distance2 / (2.0 * float(sigma) ** 2)).astype(np.float32)
    localized = maps * gaussian
    logits = localized.reshape(count, -1) / float(temperature)
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(np.clip(logits, -80.0, 0.0))
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    x_coord = weights @ xx.reshape(-1)
    y_coord = weights @ yy.reshape(-1)
    return np.stack([x_coord, y_coord], axis=1).astype(np.float32)


def save_candidate_score_map(image: np.ndarray, coords: np.ndarray, scores: np.ndarray, out_path: Path, title: str) -> None:
    base = Image.fromarray(display_image(image), mode="L").convert("RGB")
    w0, h0 = base.size
    base.thumbnail((1600, 1600), Image.Resampling.BILINEAR)
    sx = base.size[0] / w0
    sy = base.size[1] / h0
    fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
    ax.imshow(base)
    if len(coords):
        sc = ax.scatter(coords[:, 0] * sx, coords[:, 1] * sy, c=scores, s=8, cmap="magma", alpha=0.75)
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


@torch.no_grad()
def heatmap_candidates(
    model: torch.nn.Module,
    head: LightweightHeatmapHead,
    image: np.ndarray,
    cfg,
    heatmap_window: int,
    heatmap_stride: int,
    batch_size: int,
    score_threshold: float,
    topk_per_tile: int,
    pre_nms_topk: int,
    nms_radius: float,
    num_register_tokens: int,
    feature_concat_layers: Any = None,
    progress_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    h, w = image.shape
    xs = tile_positions(w, heatmap_window, heatmap_stride)
    ys = tile_positions(h, heatmap_window, heatmap_stride)
    tiles = [(x, y) for y in ys for x in xs]
    all_coords: list[list[float]] = []
    all_scores: list[float] = []
    started = time.time()
    for start in tqdm(range(0, len(tiles), max(1, batch_size)), desc="heatmap tiles"):
        batch_tiles = tiles[start : start + max(1, batch_size)]
        batch = torch.stack(
            [
                tile_tensor(image, x0, y0, heatmap_window, cfg.crop_size, cfg.normalize_mode)
                for x0, y0 in batch_tiles
            ]
        ).to(device)
        tokens = dino_patch_tokens(model, batch, num_register_tokens, feature_concat_layers=feature_concat_layers)
        prob = torch.sigmoid(forward_heatmap_head(head, tokens, batch)).detach().cpu().numpy()
        grid = prob.shape[-1]
        for (x0, y0), tile_prob in zip(batch_tiles, prob):
            mask = local_maxima_mask(tile_prob)
            flat_scores = tile_prob.reshape(-1)
            flat_mask = mask.reshape(-1) & (flat_scores >= score_threshold)
            chosen = np.where(flat_mask)[0]
            if topk_per_tile > 0:
                local_order = np.argsort(-flat_scores)
                local_top = local_order[: min(topk_per_tile, len(local_order))]
                chosen = np.union1d(chosen, local_top).astype(np.int64)
            if len(chosen) == 0:
                continue
            if topk_per_tile > 0 and len(chosen) > topk_per_tile:
                chosen = chosen[np.argsort(-flat_scores[chosen])[:topk_per_tile]]
            rows = chosen // grid
            cols = chosen % grid
            for row, col, score in zip(rows, cols, flat_scores[chosen]):
                x = x0 + (float(col) + 0.5) / grid * heatmap_window
                y = y0 + (float(row) + 0.5) / grid * heatmap_window
                all_coords.append([x, y])
                all_scores.append(float(score))
        if progress_path is not None:
            payload = {
                "status": "running",
                "stage": "heatmap_tiles",
                "tiles_done": min(start + len(batch_tiles), len(tiles)),
                "tiles_total": len(tiles),
                "percent": 100.0 * min(start + len(batch_tiles), len(tiles)) / max(1, len(tiles)),
                "raw_candidates": len(all_scores),
                "elapsed_seconds": time.time() - started,
            }
            tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n")
            tmp.replace(progress_path)
    if not all_coords:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)
    coords = np.asarray(all_coords, dtype=np.float32)
    scores = np.asarray(all_scores, dtype=np.float32)
    if pre_nms_topk > 0 and len(scores) > pre_nms_topk:
        keep = np.argsort(-scores)[:pre_nms_topk]
        coords = coords[keep]
        scores = scores[keep]
    keep_nms = distance_nms(coords, scores, nms_radius)
    return coords[keep_nms], scores[keep_nms]


@torch.no_grad()
def stitched_heatmap_candidates(
    model: torch.nn.Module,
    head: torch.nn.Module,
    image: np.ndarray,
    cfg,
    heatmap_window: int,
    heatmap_stride: int,
    batch_size: int,
    score_threshold: float,
    pre_nms_topk: int,
    nms_radius: float,
    num_register_tokens: int,
    feature_concat_layers: Any = None,
    progress_path: Path | None = None,
    subpixel_refine: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse overlapping tile logits before extracting global center candidates.

    The LiDeRe readout is still evaluated per tile, but local decisions are not
    made independently. Logits from every overlapping tile are mapped to one
    micrograph-level lattice and blended with a smooth spatial window. Global
    local maxima are extracted only after fusion, removing tile-boundary peaks
    and making the score scale consistent across the full micrograph.
    """
    device = next(model.parameters()).device
    h, w = image.shape
    xs = tile_positions(w, int(heatmap_window), int(heatmap_stride))
    ys = tile_positions(h, int(heatmap_window), int(heatmap_stride))
    tiles = [(x, y) for y in ys for x in xs]
    if not tiles:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)

    sum_logits: np.ndarray | None = None
    sum_weights: np.ndarray | None = None
    pixel_size = 0.0
    blend: np.ndarray | None = None
    started = time.time()
    for start in tqdm(range(0, len(tiles), max(1, int(batch_size))), desc="global heatmap stitching"):
        batch_tiles = tiles[start : start + max(1, int(batch_size))]
        batch = torch.stack(
            [
                tile_tensor(image, x0, y0, int(heatmap_window), cfg.crop_size, cfg.normalize_mode)
                for x0, y0 in batch_tiles
            ]
        ).to(device)
        tokens = dino_patch_tokens(
            model,
            batch,
            int(num_register_tokens),
            feature_concat_layers=feature_concat_layers,
        )
        tile_logits = forward_heatmap_head(head, tokens, batch).detach().float().cpu().numpy()
        grid = int(tile_logits.shape[-1])
        if sum_logits is None:
            pixel_size = float(heatmap_window) / float(grid)
            global_h = int(math.ceil(float(h) / pixel_size))
            global_w = int(math.ceil(float(w) / pixel_size))
            sum_logits = np.zeros((global_h, global_w), dtype=np.float32)
            sum_weights = np.zeros((global_h, global_w), dtype=np.float32)
            blend = _stitch_weights(grid)
        assert sum_weights is not None and blend is not None
        rows, cols = np.indices((grid, grid), dtype=np.float32)
        for (x0, y0), logits in zip(batch_tiles, tile_logits):
            x_centers = float(x0) + (cols + 0.5) * float(heatmap_window) / float(grid)
            y_centers = float(y0) + (rows + 0.5) * float(heatmap_window) / float(grid)
            gx = np.rint(x_centers / pixel_size - 0.5).astype(np.int64)
            gy = np.rint(y_centers / pixel_size - 0.5).astype(np.int64)
            valid = (
                (gx >= 0)
                & (gy >= 0)
                & (gx < sum_logits.shape[1])
                & (gy < sum_logits.shape[0])
            )
            np.add.at(sum_logits, (gy[valid], gx[valid]), (logits * blend)[valid])
            np.add.at(sum_weights, (gy[valid], gx[valid]), blend[valid])
        if progress_path is not None:
            payload = {
                "status": "running",
                "stage": "global_logit_stitching",
                "tiles_done": min(start + len(batch_tiles), len(tiles)),
                "tiles_total": len(tiles),
                "percent": 100.0 * min(start + len(batch_tiles), len(tiles)) / max(1, len(tiles)),
                "elapsed_seconds": time.time() - started,
            }
            tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n")
            tmp.replace(progress_path)

    assert sum_logits is not None and sum_weights is not None
    valid = sum_weights > 0
    fused_logits = np.full_like(sum_logits, -20.0, dtype=np.float32)
    fused_logits[valid] = sum_logits[valid] / sum_weights[valid]
    fused_prob = 1.0 / (1.0 + np.exp(-np.clip(fused_logits, -30.0, 30.0)))
    maxima = local_maxima_mask(fused_prob)
    chosen = np.where((maxima & valid & (fused_prob >= float(score_threshold))).reshape(-1))[0]
    if len(chosen) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)
    flat_scores = fused_prob.reshape(-1)
    if int(pre_nms_topk) > 0 and len(chosen) > int(pre_nms_topk):
        chosen = chosen[np.argsort(-flat_scores[chosen], kind="mergesort")[: int(pre_nms_topk)]]
    global_w = int(fused_prob.shape[1])
    out_rows = chosen // global_w
    out_cols = chosen % global_w
    offset_x = offset_y = np.zeros(len(chosen), dtype=np.float32)
    if subpixel_refine:
        offset_x, offset_y = _subpixel_peak_offsets(fused_logits, valid, out_rows, out_cols)
    coords = np.stack(
        [
            np.clip((out_cols.astype(np.float32) + 0.5 + offset_x) * pixel_size, 0.0, float(w - 1)),
            np.clip((out_rows.astype(np.float32) + 0.5 + offset_y) * pixel_size, 0.0, float(h - 1)),
        ],
        axis=1,
    ).astype(np.float32)
    scores = flat_scores[chosen].astype(np.float32)
    keep_nms = distance_nms(coords, scores, float(nms_radius))
    if progress_path is not None:
        payload = {
            "status": "done",
            "stage": "global_candidates_ready",
            "tiles_done": len(tiles),
            "tiles_total": len(tiles),
            "percent": 100.0,
            "global_candidates": int(len(keep_nms)),
            "elapsed_seconds": time.time() - started,
        }
        tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(progress_path)
    return coords[keep_nms], scores[keep_nms]


@torch.no_grad()
def tiled_peak_consistency(
    model: torch.nn.Module,
    head: torch.nn.Module,
    image: np.ndarray,
    cfg,
    heatmap_window: int,
    heatmap_stride: int,
    batch_size: int,
    num_register_tokens: int,
    candidate_coords: np.ndarray,
    feature_concat_layers: Any = None,
    local_radius: int = 1,
    progress_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Measure how consistently overlapping tiles support existing candidates.

    This deliberately does not generate, move, rank, or suppress candidates.
    For every tile covering a candidate, it finds the strongest local logit in
    a small neighborhood around that candidate.  A stable particle produces
    similar local-peak positions and logits across its overlapping tiles;
    tile-boundary artefacts tend to have a larger positional spread or logit
    variance.  Callers can use these diagnostics only on recovery candidates.
    """
    coords = np.asarray(candidate_coords, dtype=np.float32)
    empty_float = np.empty((0,), dtype=np.float32)
    if len(coords) == 0:
        return {
            "tile_support_count": np.empty((0,), dtype=np.int32),
            "tile_peak_spread": empty_float,
            "tile_peak_offset": empty_float,
            "tile_logit_std": empty_float,
        }
    device = next(model.parameters()).device
    h, w = image.shape
    xs = tile_positions(w, int(heatmap_window), int(heatmap_stride))
    ys = tile_positions(h, int(heatmap_window), int(heatmap_stride))
    tiles = [(x, y) for y in ys for x in xs]
    count = np.zeros(len(coords), dtype=np.int32)
    sum_x = np.zeros(len(coords), dtype=np.float64)
    sum_y = np.zeros(len(coords), dtype=np.float64)
    sum_x2 = np.zeros(len(coords), dtype=np.float64)
    sum_y2 = np.zeros(len(coords), dtype=np.float64)
    sum_offset = np.zeros(len(coords), dtype=np.float64)
    sum_logit = np.zeros(len(coords), dtype=np.float64)
    sum_logit2 = np.zeros(len(coords), dtype=np.float64)
    pixel_size = 0.0
    started = time.time()
    for start in tqdm(range(0, len(tiles), max(1, int(batch_size))), desc="tile consistency"):
        batch_tiles = tiles[start : start + max(1, int(batch_size))]
        batch = torch.stack(
            [
                tile_tensor(image, x0, y0, int(heatmap_window), cfg.crop_size, cfg.normalize_mode)
                for x0, y0 in batch_tiles
            ]
        ).to(device)
        tokens = dino_patch_tokens(
            model,
            batch,
            int(num_register_tokens),
            feature_concat_layers=feature_concat_layers,
        )
        tile_logits = forward_heatmap_head(head, tokens, batch).detach().float().cpu().numpy()
        grid = int(tile_logits.shape[-1])
        if pixel_size == 0.0:
            pixel_size = float(heatmap_window) / float(grid)
        for (x0, y0), logits in zip(batch_tiles, tile_logits):
            local_cols = np.rint((coords[:, 0] - float(x0)) / pixel_size - 0.5).astype(np.int64)
            local_rows = np.rint((coords[:, 1] - float(y0)) / pixel_size - 0.5).astype(np.int64)
            valid_indices = np.flatnonzero(
                (local_cols >= 0)
                & (local_rows >= 0)
                & (local_cols < grid)
                & (local_rows < grid)
            )
            for index in valid_indices:
                row = int(local_rows[index])
                col = int(local_cols[index])
                y_min, y_max = max(0, row - int(local_radius)), min(grid, row + int(local_radius) + 1)
                x_min, x_max = max(0, col - int(local_radius)), min(grid, col + int(local_radius) + 1)
                local = logits[y_min:y_max, x_min:x_max]
                peak_flat = int(np.argmax(local))
                peak_row, peak_col = np.unravel_index(peak_flat, local.shape)
                peak_row += y_min
                peak_col += x_min
                peak_x = float(x0) + (float(peak_col) + 0.5) * pixel_size
                peak_y = float(y0) + (float(peak_row) + 0.5) * pixel_size
                value = float(logits[row, col])
                count[index] += 1
                sum_x[index] += peak_x
                sum_y[index] += peak_y
                sum_x2[index] += peak_x * peak_x
                sum_y2[index] += peak_y * peak_y
                sum_offset[index] += float(np.hypot(peak_x - coords[index, 0], peak_y - coords[index, 1]))
                sum_logit[index] += value
                sum_logit2[index] += value * value
        if progress_path is not None:
            payload = {
                "status": "running",
                "stage": "tile_consistency",
                "tiles_done": min(start + len(batch_tiles), len(tiles)),
                "tiles_total": len(tiles),
                "percent": 100.0 * min(start + len(batch_tiles), len(tiles)) / max(1, len(tiles)),
                "elapsed_seconds": time.time() - started,
            }
            tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n")
            tmp.replace(progress_path)

    safe_count = np.maximum(count, 1).astype(np.float64)
    mean_x = sum_x / safe_count
    mean_y = sum_y / safe_count
    spread2 = np.maximum(sum_x2 / safe_count - mean_x * mean_x, 0.0) + np.maximum(sum_y2 / safe_count - mean_y * mean_y, 0.0)
    logit_var = np.maximum(sum_logit2 / safe_count - (sum_logit / safe_count) ** 2, 0.0)
    return {
        "tile_support_count": count,
        "tile_peak_spread": np.sqrt(spread2).astype(np.float32),
        "tile_peak_offset": (sum_offset / safe_count).astype(np.float32),
        "tile_logit_std": np.sqrt(logit_var).astype(np.float32),
    }


def _ring_mean_map(values: np.ndarray, valid: np.ndarray, outer: int = 7, inner: int = 3) -> np.ndarray:
    """Return the valid-pixel mean in an outer square ring around each cell."""
    if outer % 2 != 1 or inner % 2 != 1 or outer <= inner:
        raise ValueError(f"Expected odd outer > inner, got outer={outer}, inner={inner}")
    kernel = torch.ones((1, 1, outer, outer), dtype=torch.float32)
    margin = (outer - inner) // 2
    kernel[:, :, margin : margin + inner, margin : margin + inner] = 0.0
    value_tensor = torch.from_numpy((values * valid).astype(np.float32))[None, None]
    valid_tensor = torch.from_numpy(valid.astype(np.float32))[None, None]
    ring_sum = F.conv2d(value_tensor, kernel, padding=outer // 2)
    ring_count = F.conv2d(valid_tensor, kernel, padding=outer // 2)
    ring_mean = ring_sum / ring_count.clamp_min(1.0)
    return ring_mean[0, 0].numpy().astype(np.float32)


@torch.no_grad()
def stitched_heatmap_peak_features(
    model: torch.nn.Module,
    head: torch.nn.Module,
    image: np.ndarray,
    cfg,
    heatmap_window: int,
    heatmap_stride: int,
    batch_size: int,
    pre_nms_topk: int,
    nms_radius: float,
    num_register_tokens: int,
    feature_concat_layers: Any = None,
    progress_path: Path | None = None,
    prominence_outer: int = 7,
    prominence_inner: int = 3,
    subpixel_refine: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return global peaks with raw logits and local ring prominence.

    Unlike ``stitched_heatmap_candidates``, this path never applies sigmoid to
    the scores used for calibration. Peak prominence is the center raw logit
    minus the valid-cell mean in a square ring around it.
    """
    device = next(model.parameters()).device
    h, w = image.shape
    xs = tile_positions(w, int(heatmap_window), int(heatmap_stride))
    ys = tile_positions(h, int(heatmap_window), int(heatmap_stride))
    tiles = [(x, y) for y in ys for x in xs]
    if not tiles:
        empty = np.empty((0,), dtype=np.float32)
        return np.empty((0, 2), dtype=np.float32), empty, empty

    sum_logits: np.ndarray | None = None
    sum_weights: np.ndarray | None = None
    pixel_size = 0.0
    blend: np.ndarray | None = None
    started = time.time()
    for start in tqdm(range(0, len(tiles), max(1, int(batch_size))), desc="global raw-logit stitching"):
        batch_tiles = tiles[start : start + max(1, int(batch_size))]
        batch = torch.stack(
            [
                tile_tensor(image, x0, y0, int(heatmap_window), cfg.crop_size, cfg.normalize_mode)
                for x0, y0 in batch_tiles
            ]
        ).to(device)
        tokens = dino_patch_tokens(
            model,
            batch,
            int(num_register_tokens),
            feature_concat_layers=feature_concat_layers,
        )
        tile_logits = forward_heatmap_head(head, tokens, batch).detach().float().cpu().numpy()
        grid = int(tile_logits.shape[-1])
        if sum_logits is None:
            pixel_size = float(heatmap_window) / float(grid)
            global_h = int(math.ceil(float(h) / pixel_size))
            global_w = int(math.ceil(float(w) / pixel_size))
            sum_logits = np.zeros((global_h, global_w), dtype=np.float32)
            sum_weights = np.zeros((global_h, global_w), dtype=np.float32)
            blend = _stitch_weights(grid)
        assert sum_weights is not None and blend is not None
        rows, cols = np.indices((grid, grid), dtype=np.float32)
        for (x0, y0), logits in zip(batch_tiles, tile_logits):
            x_centers = float(x0) + (cols + 0.5) * float(heatmap_window) / float(grid)
            y_centers = float(y0) + (rows + 0.5) * float(heatmap_window) / float(grid)
            gx = np.rint(x_centers / pixel_size - 0.5).astype(np.int64)
            gy = np.rint(y_centers / pixel_size - 0.5).astype(np.int64)
            valid_tile = (
                (gx >= 0)
                & (gy >= 0)
                & (gx < sum_logits.shape[1])
                & (gy < sum_logits.shape[0])
            )
            np.add.at(sum_logits, (gy[valid_tile], gx[valid_tile]), (logits * blend)[valid_tile])
            np.add.at(sum_weights, (gy[valid_tile], gx[valid_tile]), blend[valid_tile])
        if progress_path is not None:
            payload = {
                "status": "running",
                "stage": "global_raw_logit_stitching",
                "tiles_done": min(start + len(batch_tiles), len(tiles)),
                "tiles_total": len(tiles),
                "percent": 100.0 * min(start + len(batch_tiles), len(tiles)) / max(1, len(tiles)),
                "elapsed_seconds": time.time() - started,
            }
            tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n")
            tmp.replace(progress_path)

    assert sum_logits is not None and sum_weights is not None
    valid = sum_weights > 0
    fused_logits = np.zeros_like(sum_logits, dtype=np.float32)
    fused_logits[valid] = sum_logits[valid] / sum_weights[valid]
    maxima = local_maxima_mask(fused_logits)
    chosen = np.where((maxima & valid).reshape(-1))[0]
    if len(chosen) == 0:
        empty = np.empty((0,), dtype=np.float32)
        return np.empty((0, 2), dtype=np.float32), empty, empty

    flat_logits = fused_logits.reshape(-1)
    if int(pre_nms_topk) > 0 and len(chosen) > int(pre_nms_topk):
        chosen = chosen[np.argsort(-flat_logits[chosen], kind="mergesort")[: int(pre_nms_topk)]]
    global_w = int(fused_logits.shape[1])
    out_rows = chosen // global_w
    out_cols = chosen % global_w
    offset_x = offset_y = np.zeros(len(chosen), dtype=np.float32)
    if subpixel_refine:
        offset_x, offset_y = _subpixel_peak_offsets(fused_logits, valid, out_rows, out_cols)
    coords = np.stack(
        [
            np.clip((out_cols.astype(np.float32) + 0.5 + offset_x) * pixel_size, 0.0, float(w - 1)),
            np.clip((out_rows.astype(np.float32) + 0.5 + offset_y) * pixel_size, 0.0, float(h - 1)),
        ],
        axis=1,
    ).astype(np.float32)
    raw_logits = flat_logits[chosen].astype(np.float32)
    ring_mean = _ring_mean_map(fused_logits, valid, outer=int(prominence_outer), inner=int(prominence_inner))
    prominence = (raw_logits - ring_mean[out_rows, out_cols]).astype(np.float32)
    keep_nms = distance_nms(coords, raw_logits, float(nms_radius))
    coords = coords[keep_nms]
    raw_logits = raw_logits[keep_nms]
    prominence = prominence[keep_nms]
    if progress_path is not None:
        payload = {
            "status": "done",
            "stage": "global_raw_peaks_ready",
            "tiles_done": len(tiles),
            "tiles_total": len(tiles),
            "percent": 100.0,
            "global_candidates": int(len(coords)),
            "elapsed_seconds": time.time() - started,
        }
        tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(progress_path)
    return coords, raw_logits, prominence


def percentile_rank(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float32)
    if len(scores) == 1:
        ranks[order] = 1.0
    else:
        ranks[order] = np.linspace(0.0, 1.0, len(scores), dtype=np.float32)
    return ranks


def neighbor_score_stats(coords: np.ndarray, scores: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(scores) == 0:
        empty = np.empty((0,), dtype=np.float32)
        return empty, empty, empty
    means = np.empty(len(scores), dtype=np.float32)
    maxes = np.empty(len(scores), dtype=np.float32)
    stds = np.empty(len(scores), dtype=np.float32)
    r2 = float(radius) ** 2
    cell_size = max(float(radius), 1.0)
    cells: dict[tuple[int, int], list[int]] = {}
    for idx, (x, y) in enumerate(coords):
        cell = (int(math.floor(float(x) / cell_size)), int(math.floor(float(y) / cell_size)))
        cells.setdefault(cell, []).append(idx)
    for idx, (x, y) in enumerate(coords):
        cx = int(math.floor(float(x) / cell_size))
        cy = int(math.floor(float(y) / cell_size))
        neighbors: list[int] = []
        for yy in range(cy - 1, cy + 2):
            for xx in range(cx - 1, cx + 2):
                for j in cells.get((xx, yy), []):
                    dx = float(x) - float(coords[j, 0])
                    dy = float(y) - float(coords[j, 1])
                    if dx * dx + dy * dy <= r2:
                        neighbors.append(j)
        values = scores[np.asarray(neighbors, dtype=np.int64)] if neighbors else scores[[idx]]
        means[idx] = float(values.mean())
        maxes[idx] = float(values.max())
        stds[idx] = float(values.std())
    return means, maxes, stds


@torch.no_grad()
def candidate_features(
    model: torch.nn.Module,
    image: np.ndarray,
    coords: np.ndarray,
    heatmap_scores: np.ndarray,
    ex_feat: torch.Tensor,
    cfg,
    batch_size: int,
) -> dict[str, np.ndarray]:
    device = next(model.parameters()).device
    feats = []
    sim_max = []
    sim_mean = []
    for start in tqdm(range(0, len(coords), max(1, batch_size)), desc="candidate features"):
        batch_coords = coords[start : start + max(1, batch_size)]
        patches = torch.stack(
            [
                prepare_region(
                    image,
                    float(x),
                    float(y),
                    effective_window_size(cfg),
                    cfg.crop_size,
                    cfg.normalize_mode,
                    circular_mask=cfg.circular_mask,
                    circular_mask_radius_factor=cfg.circular_mask_radius_factor,
                )
                for x, y in batch_coords
            ]
        ).to(device)
        feat = model.features(patches)
        sim = feat @ ex_feat.T
        feats.append(feat.detach().cpu().float().numpy())
        sim_max.append(sim.max(dim=1).values.detach().cpu().float().numpy())
        sim_mean.append(sim.mean(dim=1).detach().cpu().float().numpy())
    features = np.concatenate(feats, axis=0).astype(np.float32)
    sim_particle_max = np.concatenate(sim_max).astype(np.float32)
    sim_particle_mean = np.concatenate(sim_mean).astype(np.float32)
    local_mean, local_max, local_std = neighbor_score_stats(coords, heatmap_scores, float(PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size)))
    return {
        "coords": coords.astype(np.float32),
        "features": features,
        "heatmap_score": heatmap_scores.astype(np.float32),
        "sim_particle_max": sim_particle_max,
        "sim_particle_mean": sim_particle_mean,
        "score_percentile_rank": percentile_rank(heatmap_scores),
        "local_score_mean": local_mean,
        "local_score_max": local_max,
        "local_score_std": local_std,
    }


def scalar_matrix(candidate_data: dict[str, np.ndarray], indices: np.ndarray, scalar_features: list[str]) -> np.ndarray:
    if not scalar_features:
        return np.empty((len(indices), 0), dtype=np.float32)
    cols = []
    for name in scalar_features:
        if name not in candidate_data:
            raise KeyError(f"candidate data lacks scalar feature {name!r}")
        cols.append(np.asarray(candidate_data[name], dtype=np.float32)[indices])
    return np.stack(cols, axis=1).astype(np.float32)


def select_topk(scores: np.ndarray, topk: int) -> np.ndarray:
    if len(scores) == 0:
        return np.empty((0,), dtype=np.int64)
    k = max(1, min(int(topk), len(scores)))
    return np.argsort(-scores)[:k].astype(np.int64)


def save_config(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DINO patch-token heatmap candidates followed by the current feature-only reranker.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline_checkpoint", type=Path, required=True)
    parser.add_argument("--heatmap_checkpoint", type=Path, required=True)
    parser.add_argument("--reranker_checkpoint", type=Path, required=True)
    parser.add_argument("--micrograph", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/heatmap_reranker_infer"))
    parser.add_argument("--heatmap-window-size", type=int, default=0)
    parser.add_argument("--heatmap-stride", type=int, default=0)
    parser.add_argument("--heatmap-threshold", type=float, default=0.05)
    parser.add_argument("--topk-per-tile", type=int, default=12)
    parser.add_argument("--pre-nms-topk", type=int, default=8000)
    parser.add_argument("--heatmap-nms-radius", type=float, default=20.0)
    parser.add_argument("--stage1-topk", default="100,200,300,500,800,1000,1500,2000")
    parser.add_argument("--quality-thresholds", default="0.1,0.2,0.3,0.4,0.5,0.6")
    parser.add_argument("--inference-batch", type=int, default=256)
    args = parser.parse_args()

    config = load_config(args.config)
    checkpoint = resolve_checkpoint(args.baseline_checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = runtime_config(config, checkpoint, args.output_dir)
    cfg.use_hard_negative_penalty = False
    cfg.use_hard_negatives = False
    cfg.inference_batch = int(args.inference_batch)
    dataset = CryoPPP(Path(cfg.data_root), cfg.empiar)
    model, cfg, ref, exemplar_coords = load_model_from_checkpoint(checkpoint, cfg)
    model.eval()
    device = next(model.parameters()).device

    heat_payload = torch.load(require_path(args.heatmap_checkpoint, "heatmap checkpoint"), map_location="cpu", weights_only=False)
    head_cfg = dict(heat_payload.get("head_config", {}))
    head = LightweightHeatmapHead(
        token_dim=int(head_cfg["token_dim"]),
        hidden_dim=int(head_cfg.get("hidden_dim", 256)),
        dropout=float(head_cfg.get("dropout", 0.0)),
    ).to(device)
    head.load_state_dict(heat_payload["head"])
    head.eval()
    num_register_tokens = int(head_cfg.get("num_register_tokens", 4))
    heat_train_cfg = dict(heat_payload.get("train_config", {}))
    heatmap_window = int(args.heatmap_window_size or heat_train_cfg.get("heatmap_window_size") or round(PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size) * 4))
    heatmap_stride = int(args.heatmap_stride or max(1, round(PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size))))

    reranker, reranker_payload = load_reranker(args.reranker_checkpoint, device)
    scalar_features = list(reranker_payload.get("scalar_features", []))
    use_scalar = bool(reranker_payload.get("use_scalar_features", bool(scalar_features)))
    scalar_mean = np.asarray(reranker_payload.get("scalar_mean", np.zeros(len(scalar_features))), dtype=np.float32)
    scalar_std = np.asarray(reranker_payload.get("scalar_std", np.ones(len(scalar_features))), dtype=np.float32)

    image_path = require_path(args.micrograph, "micrograph")
    stem = image_path.stem
    image = load_gray(image_path)
    gt = load_gt(args.gt, dataset, stem)
    if gt is None or len(gt) == 0:
        raise ValueError(f"No GT coordinates found for {stem}")
    diameter = float(PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size))
    progress_path = args.output_dir / "heatmap_reranker_progress.json"

    ex_feat = exemplar_features(model, dataset, ref, exemplar_coords, cfg)
    heat_coords, heat_scores = heatmap_candidates(
        model,
        head,
        image,
        cfg,
        heatmap_window=heatmap_window,
        heatmap_stride=heatmap_stride,
        batch_size=max(1, cfg.inference_batch),
        score_threshold=float(args.heatmap_threshold),
        topk_per_tile=int(args.topk_per_tile),
        pre_nms_topk=int(args.pre_nms_topk),
        nms_radius=float(args.heatmap_nms_radius),
        num_register_tokens=num_register_tokens,
        progress_path=progress_path,
    )
    if len(heat_coords) == 0:
        raise RuntimeError("Heatmap head generated no candidates")
    save_candidate_score_map(image, heat_coords, heat_scores, args.output_dir / "heatmap_candidate_score_map.png", "heatmap candidate score")
    save_overlay(image, heat_coords, gt, args.output_dir / "heatmap_candidates_overlay.png")
    write_particles(
        stem,
        heat_coords,
        heat_scores,
        float(args.heatmap_threshold),
        args.output_dir / "heatmap_candidates.csv",
        args.output_dir / "heatmap_candidates.star",
    )

    data = candidate_features(model, image, heat_coords, heat_scores, ex_feat, cfg, max(1, cfg.inference_batch))
    all_indices = np.arange(len(heat_coords), dtype=np.int64)
    cand_scalars = scalar_matrix(data, all_indices, scalar_features) if use_scalar else np.empty((len(all_indices), 0), dtype=np.float32)
    if use_scalar:
        cand_scalars = (cand_scalars - scalar_mean) / scalar_std
    with torch.no_grad():
        logits = reranker(
            torch.from_numpy(data["features"]).to(device),
            torch.from_numpy(cand_scalars).to(device) if use_scalar else None,
        )
        quality_logit = logits.detach().cpu().numpy().astype(np.float32)
        quality_prob = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)

    stage1_topks = [int(item.strip()) for item in args.stage1_topk.split(",") if item.strip()]
    quality_thresholds = [float(item.strip()) for item in args.quality_thresholds.split(",") if item.strip()]
    rows: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    for topk in stage1_topks:
        gate = select_topk(heat_scores, topk)
        for qthr in quality_thresholds:
            pre = np.asarray([idx for idx in gate if quality_prob[idx] >= qthr], dtype=np.int64)
            post_local = distance_nms(heat_coords[pre], quality_prob[pre], float(outputs_final_nms := 80.0))
            post = pre[post_local]
            pred_coords = heat_coords[post]
            pred_scores = quality_prob[post]
            metrics = evaluate_predictions(pred_coords, gt, diameter)
            row = {
                "stage1_source": "dino_patch_heatmap",
                "stage1_topk": topk,
                "quality_threshold": qthr,
                "num_predictions": int(len(pred_coords)),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "heatmap_window_size": heatmap_window,
                "heatmap_stride": heatmap_stride,
                "heatmap_threshold": args.heatmap_threshold,
                "topk_per_tile": args.topk_per_tile,
                "pre_nms_topk": args.pre_nms_topk,
                "heatmap_nms_radius": args.heatmap_nms_radius,
                "final_nms_radius": outputs_final_nms,
                "selection_tag": "",
            }
            rows.append(row)
            artifacts.append({"indices": post, "pred_coords": pred_coords.copy(), "pred_scores": pred_scores.copy()})
    if not rows:
        raise RuntimeError("No heatmap-reranker sweep rows produced")
    best_idx = max(
        range(len(rows)),
        key=lambda i: (
            float(rows[i]["f1"]),
            float(rows[i]["recall"]),
            float(rows[i]["precision"]),
            int(rows[i]["num_predictions"]),
        ),
    )
    rows[best_idx]["selection_tag"] = "best_f1"
    best = rows[best_idx]
    best_art = artifacts[best_idx]
    write_rows(args.output_dir / "heatmap_reranker_sweep_results.csv", rows)
    save_overlay(image, best_art["pred_coords"], gt, args.output_dir / "best_heatmap_reranker_predictions_overlay.png")
    write_particles(
        stem,
        best_art["pred_coords"],
        best_art["pred_scores"],
        float(best["quality_threshold"]),
        args.output_dir / "best_particles.csv",
        args.output_dir / "best_particles.star",
    )
    best_cfg = dict(best)
    best_cfg.update(
        {
            "micrograph": stem,
            "baseline_checkpoint": str(checkpoint),
            "heatmap_checkpoint": str(args.heatmap_checkpoint),
            "reranker_checkpoint": str(args.reranker_checkpoint),
            "particle_diameter": diameter,
        }
    )
    save_config(args.output_dir / "best_config.yaml", best_cfg)

    current_metrics_path = REPO_ROOT / "outputs" / "final_current_best" / "metrics.json"
    current = json.loads(current_metrics_path.read_text()) if current_metrics_path.exists() else {}
    comparison = []
    if current:
        comparison.append(
            {
                "model": "current_feature_only_two_gate",
                "precision": current.get("precision"),
                "recall": current.get("recall"),
                "f1": current.get("f1"),
                "tp": current.get("tp"),
                "fp": current.get("fp"),
                "fn": current.get("fn"),
                "num_predictions": current.get("num_predictions"),
                "replace_current_best": False,
            }
        )
    comparison.append(
        {
            "model": "dino_patch_heatmap_plus_feature_reranker",
            "precision": best["precision"],
            "recall": best["recall"],
            "f1": best["f1"],
            "tp": best["tp"],
            "fp": best["fp"],
            "fn": best["fn"],
            "num_predictions": best["num_predictions"],
            "replace_current_best": bool(current and float(best["f1"]) > float(current.get("f1", -1))),
        }
    )
    write_rows(args.output_dir / "comparison_summary.csv", comparison)
    final_decision = {
        "current_feature_only_f1": current.get("f1") if current else None,
        "heatmap_reranker_f1": best["f1"],
        "heatmap_reranker_precision": best["precision"],
        "heatmap_reranker_recall": best["recall"],
        "replace_current_best": bool(current and float(best["f1"]) > float(current.get("f1", -1))),
        "reason": "replace_if_f1_improves_otherwise_keep_current_feature_only",
    }
    (args.output_dir / "final_decision.json").write_text(json.dumps(final_decision, indent=2) + "\n")
    progress_path.write_text(
        json.dumps(
            {
                "status": "done",
                "heatmap_candidates": int(len(heat_coords)),
                "best_f1": best["f1"],
                "best_precision": best["precision"],
                "best_recall": best["recall"],
                "output_dir": str(args.output_dir),
            },
            indent=2,
        )
        + "\n"
    )
    print("Heatmap + reranker inference summary")
    print(f"- heatmap candidates after NMS: {len(heat_coords)}")
    print(
        f"- best: P={best['precision']:.4f} R={best['recall']:.4f} "
        f"F1={best['f1']:.4f} pred={best['num_predictions']}"
    )
    if current:
        print(f"- current best F1: {float(current['f1']):.4f}")
    print(f"- outputs written to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
