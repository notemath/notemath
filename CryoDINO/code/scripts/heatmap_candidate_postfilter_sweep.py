#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.filters import sobel

REPO_ROOT = Path(__file__).resolve().parents[1]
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
)
from infer_heatmap_with_reranker import (  # noqa: E402
    candidate_features,
    heatmap_candidates,
    stitched_heatmap_candidates,
)
from models.heatmap_head import LightweightHeatmapHead  # noqa: E402
from models.dino_raw_detail_fpn import (  # noqa: E402
    DinoRawDetailFPN,
    make_dino_raw_detail_fpn_from_payload,
)
from models.heatmap_ensemble import DenseLogitEnsemble  # noqa: E402
from models.lidere_readout import LiDeReCenterReadout, make_lidere_from_payload  # noqa: E402
from models.lidere_exact_readout import (  # noqa: E402
    LiDeReCenterOffsetReadout,
    LiDeReExactCenterReadout,
    make_lidere_center_offset_from_payload,
    make_lidere_exact_from_payload,
)
from models.lidere_local_residual_readout import (  # noqa: E402
    LiDeReLocalResidualReadout,
    make_lidere_local_residual_from_payload,
)
from models.support_memory_dense_residual import (  # noqa: E402
    SupportMemoryDenseResidualReadout,
    make_support_memory_dense_residual_from_payload,
)
from models.support_conditioned_pac_readout import make_lidere_pac_from_payload  # noqa: E402
from models.tmr_spatial_readout import (  # noqa: E402
    V38TMRChannelwiseAuxReadout,
    V38TMRSpatialAuxReadout,
    make_v38_tmr_channelwise_from_payload,
    make_v38_tmr_spatial_from_payload,
)
from repro.cryomae.reproduce import (  # noqa: E402
    CryoPPP,
    PAPER_DIAMETERS,
    center_box_iou,
    distance_nms,
    exemplar_features,
    load_gray,
    load_model_from_checkpoint,
)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def display_image(arr: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    return np.clip((arr - lo) / (hi - lo + 1e-6) * 255.0, 0, 255).astype(np.uint8)


def parse_optional_floats(text: str) -> list[float | None]:
    values: list[float | None] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(None if item.lower() == "none" else float(item))
    return values


def crop_center_np(image: np.ndarray, x: float, y: float, size: int) -> np.ndarray:
    h, w = image.shape
    half = size // 2
    x0 = int(round(float(x))) - half
    y0 = int(round(float(y))) - half
    out = np.zeros((size, size), dtype=np.float32)
    sx0 = max(0, x0)
    sy0 = max(0, y0)
    sx1 = min(w, x0 + size)
    sy1 = min(h, y0 + size)
    dx0 = sx0 - x0
    dy0 = sy0 - y0
    out[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = image[sy0:sy1, sx0:sx1]
    return out


def normalize01(patch: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(patch, [1, 99])
    if hi <= lo:
        lo, hi = float(patch.min()), float(patch.max())
    return np.clip((patch - lo) / (hi - lo + 1e-6), 0.0, 1.0).astype(np.float32)


def circular_masks(size: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    cx = cy = (size - 1) / 2.0
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, size / 2.0)
    center = rr <= 0.25
    annulus = (rr >= 0.35) & (rr <= 0.55)
    return center, annulus


def image_features(image: np.ndarray, x: float, y: float, crop_size: int) -> dict[str, float]:
    raw = crop_center_np(image, x, y, crop_size)
    patch = cv2.resize(raw, (224, 224), interpolation=cv2.INTER_AREA)
    norm = normalize01(patch)
    dark = norm <= 0.15
    white = norm >= 0.95
    labeled, count = ndimage.label(dark)
    if count:
        areas = np.bincount(labeled.ravel())[1:]
        largest_dark = float(areas.max()) if len(areas) else 0.0
        dark_area = float(areas.sum()) if len(areas) else 0.0
    else:
        largest_dark = 0.0
        dark_area = 0.0
    center, annulus = circular_masks(norm.shape[0])
    center_mean = float(norm[center].mean())
    annulus_mean = float(norm[annulus].mean())
    edges = sobel(norm)
    lap = cv2.Laplacian(norm, cv2.CV_32F)
    blobness = float(np.percentile(np.abs(lap), 95))
    edge_mean = float(edges.mean())
    edge_max = float(edges.max())
    local_contrast = float(np.percentile(norm, 99) - np.percentile(norm, 1))
    black_ratio = float(dark.mean())
    largest_ratio = largest_dark / float(norm.size)
    return {
        "patch_mean": float(norm.mean()),
        "patch_std": float(norm.std()),
        "patch_min": float(norm.min()),
        "patch_max": float(norm.max()),
        "percentile_1": float(np.percentile(norm, 1)),
        "percentile_99": float(np.percentile(norm, 99)),
        "black_pixel_ratio": black_ratio,
        "white_pixel_ratio": float(white.mean()),
        "dark_connected_component_area": dark_area,
        "largest_dark_blob_area": largest_dark,
        "center_darkness": float(1.0 - center_mean),
        "annulus_darkness": float(1.0 - annulus_mean),
        "center_minus_annulus_mean": float(center_mean - annulus_mean),
        "local_contrast": local_contrast,
        "edge_strength_mean": edge_mean,
        "edge_strength_max": edge_max,
        "blobness_score": blobness,
        "is_large_black_blob_candidate": float(largest_dark >= 1200 or black_ratio >= 0.40),
        "is_carbon_edge_candidate": float(edge_mean >= 0.08 and largest_ratio >= 0.03),
    }


def neighbor_heatmap_features(coords: np.ndarray, scores: np.ndarray, indices: np.ndarray, diameter: float) -> dict[str, np.ndarray]:
    selected_coords = coords[indices]
    selected_scores = scores[indices]
    out = {
        "local_heatmap_mean": np.zeros(len(indices), dtype=np.float32),
        "local_heatmap_max": np.zeros(len(indices), dtype=np.float32),
        "local_heatmap_std": np.zeros(len(indices), dtype=np.float32),
        "peak_sharpness": np.zeros(len(indices), dtype=np.float32),
        "peak_isolation": np.zeros(len(indices), dtype=np.float32),
        "distance_to_nearest_higher_peak": np.full(len(indices), np.inf, dtype=np.float32),
    }
    if len(coords) == 0:
        return out
    for out_i, idx in enumerate(indices):
        coord = coords[idx]
        dist = np.sqrt(((coords - coord[None, :]) ** 2).sum(axis=1))
        local = (dist > 1e-6) & (dist <= diameter)
        ring = (dist > diameter * 0.5) & (dist <= diameter * 1.5)
        local_scores = scores[local]
        ring_scores = scores[ring]
        if len(local_scores):
            out["local_heatmap_mean"][out_i] = float(local_scores.mean())
            out["local_heatmap_max"][out_i] = float(local_scores.max())
            out["local_heatmap_std"][out_i] = float(local_scores.std())
        else:
            out["local_heatmap_mean"][out_i] = float(selected_scores[out_i])
            out["local_heatmap_max"][out_i] = float(selected_scores[out_i])
            out["local_heatmap_std"][out_i] = 0.0
        ring_mean = float(ring_scores.mean()) if len(ring_scores) else float(out["local_heatmap_mean"][out_i])
        out["peak_sharpness"][out_i] = float(scores[idx] - ring_mean)
        lower_local = scores[local]
        second = float(lower_local.max()) if len(lower_local) else 0.0
        out["peak_isolation"][out_i] = float(scores[idx] - second)
        higher = dist[scores > scores[idx]]
        out["distance_to_nearest_higher_peak"][out_i] = float(higher.min()) if len(higher) else float("inf")
    return out


def source_row_for_topk(sweep: pd.DataFrame, stage_topk: int) -> dict[str, Any]:
    sub = sweep[sweep["stage1_topk"].astype(int) == int(stage_topk)].copy()
    if sub.empty:
        raise ValueError(f"No heatmap candidate sweep rows for stage1_topk={stage_topk}")
    sub["_final80"] = (sub["final_nms_radius"].astype(float) == 80.0).astype(int)
    ordered = sub.sort_values(
        by=["f1", "recall", "num_predictions", "pre_nms_topk", "topk_per_tile", "_final80"],
        ascending=[False, False, True, True, True, False],
        kind="mergesort",
    )
    return ordered.iloc[0].drop(labels=["_final80"], errors="ignore").to_dict()


def load_heatmap_model(
    heatmap_checkpoint: Path,
    device: torch.device,
) -> tuple[
    LightweightHeatmapHead
    | LiDeReCenterReadout
    | LiDeReExactCenterReadout
    | LiDeReCenterOffsetReadout
    | LiDeReLocalResidualReadout
    | SupportMemoryDenseResidualReadout
    | V38TMRSpatialAuxReadout
    | V38TMRChannelwiseAuxReadout
    | DinoRawDetailFPN,
    dict[str, Any],
]:
    heatmap_checkpoint = require_path(heatmap_checkpoint, "heatmap checkpoint")
    # A JSON manifest is used only by cross-fitted readout ensembles.  It keeps
    # the normal one-checkpoint API intact for every existing experiment.
    if heatmap_checkpoint.suffix.lower() == ".json":
        manifest = json.loads(heatmap_checkpoint.read_text())
        members = manifest.get("checkpoints")
        if not isinstance(members, list) or not members:
            raise ValueError(f"Heatmap ensemble manifest has no checkpoints: {heatmap_checkpoint}")
        loaded: list[torch.nn.Module] = []
        payloads: list[dict[str, Any]] = []
        for member in members:
            path = Path(str(member))
            if not path.is_absolute():
                path = heatmap_checkpoint.parent / path
            head, payload = load_heatmap_model(path, device)
            loaded.append(head)
            payloads.append(payload)
        first_cfg = dict(payloads[0].get("head_config", {}))
        for payload in payloads[1:]:
            cfg = dict(payload.get("head_config", {}))
            for key in ("num_register_tokens", "feature_concat_layers", "concat_layers"):
                if cfg.get(key) != first_cfg.get(key):
                    raise ValueError(f"Ensemble members disagree on {key}")
        merged_payload = {
            "head_type": "dense_logit_ensemble",
            "head_config": first_cfg,
            "ensemble_manifest": str(heatmap_checkpoint),
            "ensemble_members": [str(member) for member in members],
        }
        return DenseLogitEnsemble(loaded).to(device).eval(), merged_payload

    payload = torch.load(heatmap_checkpoint, map_location="cpu", weights_only=False)
    head_cfg = dict(payload.get("head_config", {}))
    head_type = str(payload.get("head_type", head_cfg.get("head_type", "lightweight_heatmap")))
    if head_type == "reviewer_ag_readout":
        from models.reviewer_ablation_readout import make_reviewer_head_from_payload
        return make_reviewer_head_from_payload(payload, device), payload
    if head_type in {"dino_raw_detail_fpn", "DinoRawDetailFPN"}:
        return make_dino_raw_detail_fpn_from_payload(payload, device), payload
    if head_type in {"lidere_center_readout", "lidere_readout", "LiDeReCenterReadout"}:
        return make_lidere_from_payload(payload, device), payload
    if head_type in {"lidere_exact_center_readout", "lidere_exact_readout", "LiDeReExactCenterReadout"}:
        return make_lidere_exact_from_payload(payload, device), payload
    if head_type in {"lidere_center_offset_readout", "LiDeReCenterOffsetReadout"}:
        return make_lidere_center_offset_from_payload(payload, device), payload
    if head_type in {"lidere_local_residual_readout", "LiDeReLocalResidualReadout"}:
        return make_lidere_local_residual_from_payload(payload, device), payload
    if head_type in {"support_memory_dense_residual_readout", "SupportMemoryDenseResidualReadout"}:
        return make_support_memory_dense_residual_from_payload(payload, device), payload
    if head_type in {
        "support_conditioned_context_readout",
        "SupportConditionedContextReadout",
        "support_conditioned_multitask_readout",
        "SupportConditionedMultiTaskReadout",
    }:
        raise ValueError(
            "Legacy semantic-reader checkpoint requested. The active New-PRF-IoU-4 "
            "pipeline accepts a frozen LiDeRe center readout or 'lidere_pac_readout' only."
        )
    if head_type in {"lidere_pac_readout", "LiDeRePACReadout"}:
        return make_lidere_pac_from_payload(payload, device), payload
    if head_type in {
        "support_conditioned_pac_readout",
        "SupportConditionedPACReadout",
    }:
        raise ValueError(
            "Legacy semantic-reader PAC checkpoint requested. The active New-PRF-IoU-4 "
            "pipeline uses 'lidere_pac_readout'; retrain PAC from a frozen LiDeRe base readout."
        )
    if head_type in {"v38_tmr_spatial_aux_readout", "V38TMRSpatialAuxReadout"}:
        return make_v38_tmr_spatial_from_payload(payload, device), payload
    if head_type in {"v38_tmr_channelwise_spatial_aux_readout", "V38TMRChannelwiseAuxReadout"}:
        return make_v38_tmr_channelwise_from_payload(payload, device), payload
    head = LightweightHeatmapHead(
        token_dim=int(head_cfg["token_dim"]),
        hidden_dim=int(head_cfg.get("hidden_dim", 256)),
        dropout=float(head_cfg.get("dropout", 0.0)),
    ).to(device)
    head.load_state_dict(payload["head"])
    head.eval()
    return head, payload


def generate_or_load_candidates(
    model,
    heat_head,
    head_cfg: dict[str, Any],
    image: np.ndarray,
    cfg,
    row: dict[str, Any],
    batch_size: int,
    cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]],
    candidate_extraction: str = "tile_local",
    subpixel_refine: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract dense heatmap candidates with an explicitly selected geometry.

    ``tile_local`` preserves the historical implementation.  The opt-in
    ``global_logit_stitch`` mode fuses overlapping tile logits with Hann
    weights, then finds maxima once in the whole micrograph.  It deliberately
    keeps the same frozen backbone/readout and operating-point parameters.
    """
    candidate_extraction = str(candidate_extraction)
    if candidate_extraction not in {"tile_local", "global_logit_stitch"}:
        raise ValueError(
            "candidate_extraction must be 'tile_local' or 'global_logit_stitch', "
            f"got {candidate_extraction!r}"
        )
    key = (
        candidate_extraction,
        bool(subpixel_refine),
        int(row["heatmap_window_size"]),
        int(row["heatmap_stride"]),
        int(row["topk_per_tile"]),
        int(row["pre_nms_topk"]),
        float(row["heatmap_nms_radius"]),
        float(row["heatmap_threshold"]),
    )
    if key not in cache:
        common = {
            "heatmap_window": int(row["heatmap_window_size"]),
            "heatmap_stride": int(row["heatmap_stride"]),
            "batch_size": max(1, int(batch_size)),
            "score_threshold": float(row["heatmap_threshold"]),
            "pre_nms_topk": int(row["pre_nms_topk"]),
            "nms_radius": float(row["heatmap_nms_radius"]),
            "num_register_tokens": int(head_cfg.get("num_register_tokens", 4)),
            "feature_concat_layers": head_cfg.get("feature_concat_layers", head_cfg.get("concat_layers")),
        }
        if candidate_extraction == "tile_local":
            coords, scores = heatmap_candidates(
                model,
                heat_head,
                image,
                cfg,
                topk_per_tile=int(row["topk_per_tile"]),
                **common,
            )
        else:
            coords, scores = stitched_heatmap_candidates(
                model,
                heat_head,
                image,
                cfg,
                subpixel_refine=bool(subpixel_refine),
                **common,
            )
        cache[key] = (coords, scores)
    return cache[key]


def topk_indices(scores: np.ndarray, topk: int) -> np.ndarray:
    if len(scores) == 0:
        return np.empty((0,), dtype=np.int64)
    return np.argsort(-scores)[: max(1, min(int(topk), len(scores)))].astype(np.int64)


def score_distribution_features(scores: np.ndarray) -> dict[str, np.ndarray]:
    """Return deterministic, per-micrograph score calibration features.

    The two-component estimate is deliberately lightweight: a deterministic
    one-dimensional k-means fit followed by Gaussian posterior evaluation. It
    has no learned/query-GT parameters and is stable for shard-parallel
    inference.
    """
    values = np.asarray(scores, dtype=np.float64)
    count = len(values)
    if count == 0:
        empty = np.empty((0,), dtype=np.float32)
        return {
            "score_robust_z": empty,
            "score_high_component_prob": empty,
            "score_component_separation": empty,
            "score_tail_separation": empty,
        }

    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    robust_scale = max(1e-6, 1.4826 * mad, float(values.std()) * 0.10)
    robust_z = (values - median) / robust_scale
    tail_separation = float((np.percentile(values, 90) - median) / robust_scale)

    if count < 4 or float(values.max() - values.min()) <= 1e-8:
        posterior = np.full(count, 0.5, dtype=np.float64)
        component_separation = 0.0
    else:
        centers = np.asarray(np.percentile(values, [25, 75]), dtype=np.float64)
        labels = np.zeros(count, dtype=np.int64)
        for _ in range(32):
            distances = np.abs(values[:, None] - centers[None, :])
            new_labels = np.argmin(distances, axis=1)
            new_centers = centers.copy()
            for component in (0, 1):
                selected = values[new_labels == component]
                if len(selected):
                    new_centers[component] = float(selected.mean())
            if np.array_equal(new_labels, labels) and np.allclose(new_centers, centers):
                labels = new_labels
                centers = new_centers
                break
            labels = new_labels
            centers = new_centers

        order = np.argsort(centers)
        low_component, high_component = int(order[0]), int(order[1])
        variances = np.empty(2, dtype=np.float64)
        priors = np.empty(2, dtype=np.float64)
        variance_floor = max(1e-8, float(values.var()) * 1e-4)
        for component in (0, 1):
            selected = values[labels == component]
            variances[component] = max(
                variance_floor,
                float(selected.var()) if len(selected) > 1 else variance_floor,
            )
            priors[component] = max(1.0 / count, float(len(selected)) / count)

        log_likelihoods = []
        for component in (low_component, high_component):
            log_likelihoods.append(
                np.log(priors[component])
                - 0.5 * np.log(2.0 * np.pi * variances[component])
                - 0.5 * (values - centers[component]) ** 2 / variances[component]
            )
        stacked = np.stack(log_likelihoods, axis=1)
        stacked -= stacked.max(axis=1, keepdims=True)
        probabilities = np.exp(stacked)
        posterior = probabilities[:, 1] / np.maximum(probabilities.sum(axis=1), 1e-12)
        pooled_std = np.sqrt(0.5 * (variances[low_component] + variances[high_component]))
        component_separation = float(
            (centers[high_component] - centers[low_component]) / max(pooled_std, 1e-6)
        )

    return {
        "score_robust_z": robust_z.astype(np.float32),
        "score_high_component_prob": posterior.astype(np.float32),
        "score_component_separation": np.full(count, component_separation, dtype=np.float32),
        "score_tail_separation": np.full(count, tail_separation, dtype=np.float32),
    }


def apply_candidate_cap(
    df: pd.DataFrame,
    keep: np.ndarray,
    params: dict[str, Any],
) -> np.ndarray:
    """Apply a support-derived safety ceiling after score-distribution gating."""
    cap_value = params.get("adaptive_candidate_cap")
    if cap_value is None or str(cap_value).lower() in {"none", "null", ""}:
        return keep
    cap = int(float(cap_value))
    indices = np.flatnonzero(keep)
    if cap <= 0 or len(indices) <= cap:
        return keep
    scores = df.iloc[indices]["heatmap_score"].to_numpy(dtype=np.float32)
    retained = indices[np.argsort(-scores, kind="mergesort")[:cap]]
    capped = np.zeros(len(df), dtype=bool)
    capped[retained] = True
    return capped


def label_candidates(coords: np.ndarray, gt: np.ndarray, diameter: float) -> tuple[np.ndarray, np.ndarray]:
    if len(coords) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)
    if gt is None or len(gt) == 0:
        return np.zeros(len(coords), dtype=np.int64), np.full(len(coords), np.inf, dtype=np.float32)
    diff = coords[:, None, :] - gt[None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=2))
    nearest = dist.min(axis=1).astype(np.float32)
    iou = center_box_iou(coords.astype(np.float32), gt.astype(np.float32), diameter)
    labels = (iou.max(axis=1) >= 0.5).astype(np.int64)
    return labels, nearest


def apply_filters(df: pd.DataFrame, params: dict[str, float | None]) -> np.ndarray:
    keep = np.ones(len(df), dtype=bool)
    heatmap_score_min = params.get("heatmap_score_min")
    if heatmap_score_min is not None and str(heatmap_score_min).lower() not in {"none", "null", ""}:
        keep &= df["heatmap_score"].to_numpy(dtype=np.float32) >= float(heatmap_score_min)
    if params["black_pixel_ratio_max"] is not None:
        keep &= df["black_pixel_ratio"].to_numpy() <= float(params["black_pixel_ratio_max"])
    if params["largest_dark_blob_area_max"] is not None:
        keep &= df["largest_dark_blob_area"].to_numpy() <= float(params["largest_dark_blob_area_max"])
    if params["peak_sharpness_min"] is not None:
        keep &= df["peak_sharpness"].to_numpy() >= float(params["peak_sharpness_min"])
    if params["peak_isolation_min"] is not None:
        keep &= df["peak_isolation"].to_numpy() >= float(params["peak_isolation_min"])
    if params["sim_particle_max_min"] is not None:
        keep &= df["sim_particle_max"].to_numpy() >= float(params["sim_particle_max_min"])
    selection = str(params.get("candidate_selection", "fixed_topk"))
    threshold = float(params.get("adaptive_score_threshold", 0.0) or 0.0)
    separation_min = float(params.get("adaptive_separation_min", 0.0) or 0.0)
    if selection == "robust_z":
        keep &= df["score_robust_z"].to_numpy(dtype=np.float32) >= threshold
        keep &= df["score_tail_separation"].to_numpy(dtype=np.float32) >= separation_min
    elif selection == "two_component":
        keep &= df["score_high_component_prob"].to_numpy(dtype=np.float32) >= threshold
        keep &= df["score_component_separation"].to_numpy(dtype=np.float32) >= separation_min
    elif selection not in {"fixed_topk", "support_density_topn"}:
        raise ValueError(f"Unsupported candidate_selection={selection!r}")
    return keep


def select_predictions(df: pd.DataFrame, keep: np.ndarray, final_nms_radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sub = df.loc[keep].copy()
    if sub.empty:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)
    coords = sub[["x", "y"]].to_numpy(dtype=np.float32)
    scores = sub["heatmap_score"].to_numpy(dtype=np.float32)
    keep_local = distance_nms(coords, scores, float(final_nms_radius))
    selected_index = sub.index.to_numpy(dtype=np.int64)[keep_local]
    return coords[keep_local], scores[keep_local], selected_index


def save_patch_grid(image: np.ndarray, coords: np.ndarray, out_path: Path, max_patches: int = 100, crop_size: int = 224) -> None:
    if len(coords) == 0:
        return
    coords = coords[:max_patches]
    cols = int(math.ceil(math.sqrt(len(coords))))
    rows = int(math.ceil(len(coords) / cols))
    cell = 112
    canvas = Image.new("RGB", (cols * cell, rows * cell), "white")
    font = ImageFont.load_default()
    for idx, (x, y) in enumerate(coords):
        patch = crop_center_np(image, float(x), float(y), crop_size)
        tile = Image.fromarray(display_image(patch), mode="L").resize((cell, cell), Image.Resampling.BILINEAR).convert("RGB")
        draw = ImageDraw.Draw(tile)
        c = cell // 2
        s = cell // 14
        draw.line((c - s, c, c + s, c), fill=(255, 0, 0), width=2)
        draw.line((c, c - s, c, c + s), fill=(255, 0, 0), width=2)
        draw.text((3, 3), str(idx), fill=(255, 255, 0), font=font)
        canvas.paste(tile, ((idx % cols) * cell, (idx // cols) * cell))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def source_features(
    source_name: str,
    coords: np.ndarray,
    scores: np.ndarray,
    source_indices: np.ndarray,
    image: np.ndarray,
    gt: np.ndarray,
    diameter: float,
    crop_size: int,
    sim_max: np.ndarray,
    sim_mean: np.ndarray,
) -> pd.DataFrame:
    selected_coords = coords[source_indices]
    selected_scores = scores[source_indices]
    order_rank = np.empty(len(source_indices), dtype=np.int64)
    order_rank[:] = np.arange(1, len(source_indices) + 1)
    heat_feats = neighbor_heatmap_features(coords, scores, source_indices, diameter)
    distribution_feats = score_distribution_features(selected_scores)
    labels, nearest = label_candidates(selected_coords, gt, diameter)
    rows: list[dict[str, Any]] = []
    for i, ((x, y), score) in enumerate(zip(selected_coords, selected_scores)):
        row: dict[str, Any] = {
            "candidate_source": source_name,
            "x": float(x),
            "y": float(y),
            "candidate_rank": int(order_rank[i]),
            "heatmap_score": float(score),
            "label_tp_fp_if_gt_available": int(labels[i]),
            "nearest_gt_distance": float(nearest[i]),
            "sim_particle_max": float(sim_max[i]) if len(sim_max) else 0.0,
            "sim_particle_mean": float(sim_mean[i]) if len(sim_mean) else 0.0,
        }
        for key, values in heat_feats.items():
            row[key] = float(values[i])
        for key, values in distribution_feats.items():
            row[key] = float(values[i])
        row.update(image_features(image, float(x), float(y), crop_size))
        rows.append(row)
    return pd.DataFrame(rows)


def matched_gt_mask(pred: np.ndarray, gt: np.ndarray, diameter: float) -> np.ndarray:
    mask = np.zeros(len(gt), dtype=bool)
    if len(pred) == 0 or len(gt) == 0:
        return mask
    ious = center_box_iou(pred.astype(np.float32), gt.astype(np.float32), diameter)
    for i in range(len(pred)):
        best = int(np.argmax(np.where(mask, -1.0, ious[i])))
        if not mask[best] and ious[i, best] >= 0.5:
            mask[best] = True
    return mask


def main() -> int:
    parser = argparse.ArgumentParser(description="Rule-based post-filter sweep for heatmap-only candidates.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--heatmap_candidates", type=Path, default=Path("outputs/heatmap_candidate_sweep/heatmap_candidates.csv"))
    parser.add_argument("--candidate_sweep_results", type=Path, default=Path("outputs/heatmap_candidate_sweep/heatmap_candidate_sweep_results.csv"))
    parser.add_argument("--baseline_checkpoint", type=Path, default=Path("repro/runs/table1_10345_dinov3b_topazdenoised_u360_masked_20260628T141403Z/model.pt"))
    parser.add_argument("--heatmap_checkpoint", type=Path, default=Path("outputs/final_current_best_heatmap/best_heatmap_head.pt"))
    parser.add_argument("--micrograph", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/heatmap_postfilter_sweep"))
    parser.add_argument("--candidate-sources", default="50,100,150,200")
    parser.add_argument("--black-pixel-ratio-max", default="0.20,0.25,0.30,0.35,0.40,None")
    parser.add_argument("--largest-dark-blob-area-max", default="100,200,400,800,1200,None")
    parser.add_argument("--peak-sharpness-min", default="0.0,0.02,0.05,0.1,None")
    parser.add_argument("--peak-isolation-min", default="0.0,0.02,0.05,0.1,None")
    parser.add_argument("--sim-particle-max-min", default="None,-0.5,-0.3,-0.1,0.0")
    parser.add_argument("--final-nms-radius", default="60,80,100")
    parser.add_argument("--inference-batch", type=int, default=256)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    checkpoint = resolve_checkpoint(args.baseline_checkpoint)
    cfg = runtime_config(config, checkpoint, args.output_dir)
    cfg.use_hard_negative_penalty = False
    cfg.use_hard_negatives = False
    cfg.inference_batch = int(args.inference_batch)
    dataset = CryoPPP(Path(cfg.data_root), cfg.empiar)
    model, cfg, ref, exemplar_coords = load_model_from_checkpoint(checkpoint, cfg)
    model.eval()
    device = next(model.parameters()).device
    heat_head, heat_payload = load_heatmap_model(args.heatmap_checkpoint, device)
    from models.reviewer_ablation_readout import restore_lora_from_payload
    restore_lora_from_payload(model, heat_payload)
    head_cfg = dict(heat_payload.get("head_config", {}))
    image_path = require_path(args.micrograph, "micrograph")
    image = load_gray(image_path)
    gt = load_gt(args.gt, dataset, image_path.stem)
    if gt is None or len(gt) == 0:
        raise ValueError(f"No GT coordinates found for {image_path.stem}")
    diameter = float(PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size))
    crop_size = int(max(cfg.crop_size, round(diameter * 1.5)))
    sweep = pd.read_csv(require_path(args.candidate_sweep_results, "candidate_sweep_results"))
    source_topks = [int(v.strip()) for v in args.candidate_sources.split(",") if v.strip()]
    source_rows = {topk: source_row_for_topk(sweep, topk) for topk in source_topks}
    ex_feat = exemplar_features(model, dataset, ref, exemplar_coords, cfg)

    candidate_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
    feature_frames: list[pd.DataFrame] = []
    all_source_payloads: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for topk in source_topks:
        row = source_rows[topk]
        coords, scores = generate_or_load_candidates(
            model,
            heat_head,
            head_cfg,
            image,
            cfg,
            row,
            args.inference_batch,
            candidate_cache,
        )
        selected = topk_indices(scores, topk)
        source_name = f"heatmap_top{topk}"
        stage_scores = scores[selected].astype(np.float32)
        cand = candidate_features(model, image, coords[selected], stage_scores, ex_feat, cfg, max(1, cfg.inference_batch))
        frame = source_features(
            source_name,
            coords,
            scores,
            selected,
            image,
            gt,
            diameter,
            crop_size,
            cand["sim_particle_max"],
            cand["sim_particle_mean"],
        )
        for key, value in row.items():
            if key in {
                "heatmap_window_size",
                "heatmap_stride",
                "topk_per_tile",
                "pre_nms_topk",
                "heatmap_nms_radius",
                "heatmap_threshold",
            }:
                frame[key] = value
        feature_frames.append(frame)
        all_source_payloads[source_name] = (coords, scores, selected)

    features = pd.concat(feature_frames, ignore_index=True)
    features.to_csv(args.output_dir / "heatmap_candidate_features.csv", index=False)
    # If the requested candidate CSV did not exist, materialize the max-F1 source candidates there.
    if not args.heatmap_candidates.exists() and "heatmap_top50" in all_source_payloads:
        coords, scores, selected = all_source_payloads["heatmap_top50"]
        write_particles(
            image_path.stem,
            coords[selected],
            scores[selected],
            float(source_rows[50]["heatmap_threshold"]) if 50 in source_rows else 0.0,
            args.heatmap_candidates,
            args.heatmap_candidates.with_suffix(".star"),
        )

    rows: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    filter_grid = itertools.product(
        parse_optional_floats(args.black_pixel_ratio_max),
        parse_optional_floats(args.largest_dark_blob_area_max),
        parse_optional_floats(args.peak_sharpness_min),
        parse_optional_floats(args.peak_isolation_min),
        parse_optional_floats(args.sim_particle_max_min),
        [float(v.strip()) for v in args.final_nms_radius.split(",") if v.strip()],
    )
    filter_grid = list(filter_grid)
    for source_name in sorted(features["candidate_source"].unique()):
        sub = features[features["candidate_source"] == source_name].reset_index(drop=True)
        for black_max, blob_max, sharp_min, isolation_min, sim_min, nms_radius in filter_grid:
            params = {
                "black_pixel_ratio_max": black_max,
                "largest_dark_blob_area_max": blob_max,
                "peak_sharpness_min": sharp_min,
                "peak_isolation_min": isolation_min,
                "sim_particle_max_min": sim_min,
            }
            keep = apply_filters(sub, params)
            pred, pred_scores, selected_index = select_predictions(sub, keep, nms_radius)
            metrics = evaluate_predictions(pred, gt, diameter)
            row = {
                "candidate_source": source_name,
                "black_pixel_ratio_max": "None" if black_max is None else black_max,
                "largest_dark_blob_area_max": "None" if blob_max is None else blob_max,
                "peak_sharpness_min": "None" if sharp_min is None else sharp_min,
                "peak_isolation_min": "None" if isolation_min is None else isolation_min,
                "sim_particle_max_min": "None" if sim_min is None else sim_min,
                "final_nms_radius": nms_radius,
                "num_predictions": int(len(pred)),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "selection_tag": "",
            }
            rows.append(row)
            artifacts.append(
                {
                    "source": source_name,
                    "pred": pred.copy(),
                    "scores": pred_scores.copy(),
                    "selected_index": selected_index.copy(),
                    "params": params,
                    "nms_radius": nms_radius,
                }
            )

    if not rows:
        raise RuntimeError("No rule-filter sweep rows produced")
    eligible = [
        i for i, row in enumerate(rows)
        if float(row["f1"]) > 0.625 and float(row["recall"]) >= 0.77
    ]
    if eligible:
        best_idx = max(eligible, key=lambda i: (float(rows[i]["f1"]), float(rows[i]["recall"]), float(rows[i]["precision"]), -int(rows[i]["num_predictions"])))
    else:
        best_idx = max(range(len(rows)), key=lambda i: (float(rows[i]["f1"]), float(rows[i]["recall"]), float(rows[i]["precision"]), -int(rows[i]["num_predictions"])))
    high_recall_candidates = [
        i for i, row in enumerate(rows)
        if float(row["recall"]) >= 0.85 and float(row["f1"]) >= 0.62
    ]
    high_recall_idx = (
        max(high_recall_candidates, key=lambda i: (float(rows[i]["f1"]), float(rows[i]["precision"]), -int(rows[i]["num_predictions"])))
        if high_recall_candidates
        else None
    )
    rows[best_idx]["selection_tag"] = "best_postfilter"
    if high_recall_idx is not None:
        rows[high_recall_idx]["selection_tag"] = (
            rows[high_recall_idx]["selection_tag"] + ";high_recall" if rows[high_recall_idx]["selection_tag"] else "high_recall"
        )
    write_rows(args.output_dir / "rule_filter_sweep_results.csv", rows)

    best = rows[best_idx]
    best_art = artifacts[best_idx]
    save_overlay(image, best_art["pred"], gt, args.output_dir / "best_postfilter_overlay.png")
    write_particles(
        image_path.stem,
        best_art["pred"],
        best_art["scores"],
        0.0,
        args.output_dir / "best_postfilter_particles.csv",
        args.output_dir / "best_postfilter_particles.star",
    )
    (args.output_dir / "best_postfilter_config.yaml").write_text(yaml.safe_dump(best, sort_keys=False))
    if high_recall_idx is not None:
        high = rows[high_recall_idx]
        high_art = artifacts[high_recall_idx]
        save_overlay(image, high_art["pred"], gt, args.output_dir / "high_recall_postfilter_overlay.png")
        (args.output_dir / "high_recall_postfilter_config.yaml").write_text(yaml.safe_dump(high, sort_keys=False))

    # FP/TP diagnosis grids for the best row.
    if len(best_art["pred"]):
        iou = center_box_iou(best_art["pred"].astype(np.float32), gt.astype(np.float32), diameter)
        fp_mask = iou.max(axis=1) < 0.5
        tp_mask = ~fp_mask
        save_patch_grid(image, best_art["pred"][fp_mask], args.output_dir / "false_positive_kept_grid.png", crop_size=crop_size)
        save_patch_grid(image, best_art["pred"][tp_mask], args.output_dir / "true_positive_kept_grid.png", crop_size=crop_size)

    missed_path = REPO_ROOT / "outputs/heatmap_diagnosis/missed_gt_metadata.csv"
    missed_rows: list[dict[str, Any]] = []
    recovered_coords: list[list[float]] = []
    if missed_path.exists():
        missed = pd.read_csv(missed_path)
        best_matched = matched_gt_mask(best_art["pred"], gt, diameter)
        for _, item in missed.iterrows():
            gx = float(item["gt_x"])
            gy = float(item["gt_y"])
            gt_idx = int(np.argmin(np.sqrt(((gt - np.asarray([[gx, gy]], dtype=np.float32)) ** 2).sum(axis=1))))
            rec: dict[str, Any] = {
                "gt_x": gx,
                "gt_y": gy,
                "heatmap_score_at_gt": float(item.get("heatmap_score_at_gt", np.nan)),
                "nearest_heatmap_candidate_rank": int(item.get("nearest_heatmap_candidate_rank", -1)),
                "nearest_heatmap_candidate_distance": float(item.get("nearest_heatmap_candidate_distance", np.nan)),
            }
            for topk in (50, 100, 150, 200):
                source = f"heatmap_top{topk}"
                source_df = features[features["candidate_source"] == source]
                if source_df.empty:
                    rec[f"whether_in_top{topk}"] = False
                    continue
                dist = np.sqrt(((source_df[["x", "y"]].to_numpy(dtype=np.float32) - np.asarray([[gx, gy]], dtype=np.float32)) ** 2).sum(axis=1))
                rec[f"whether_in_top{topk}"] = bool(len(dist) and float(dist.min()) <= diameter * 0.5)
            rec["whether_removed_by_postfilter"] = bool(not best_matched[gt_idx])
            rec["whether_removed_by_nms"] = bool(not best_matched[gt_idx])
            if best_matched[gt_idx]:
                recovered_coords.append([gx, gy])
            missed_rows.append(rec)
    write_rows(args.output_dir / "missed_gt_rank_analysis.csv", missed_rows)
    if recovered_coords:
        save_patch_grid(image, np.asarray(recovered_coords, dtype=np.float32), args.output_dir / "missed_gt_recovered_grid.png", crop_size=crop_size)
    else:
        # Still create a useful grid: missed GT not recovered by the selected postfilter.
        if missed_rows:
            save_patch_grid(
                image,
                np.asarray([[r["gt_x"], r["gt_y"]] for r in missed_rows], dtype=np.float32),
                args.output_dir / "missed_gt_recovered_grid.png",
                crop_size=crop_size,
            )

    final_comparison = [
        {
            "method": "old_similarity_feature_reranker",
            "precision": 0.41509433961480957,
            "recall": 0.8461538461213017,
            "f1": 0.5569620248607595,
            "tp": 22.0,
            "fp": 31.0,
            "fn": 4.0,
            "num_predictions": 53,
            "config_path": "outputs/final_current_best_similarity/best_config.yaml",
            "replace_current_best": False,
        },
        {
            "method": "heatmap_reranker",
            "precision": 0.49999999998750005,
            "recall": 0.7692307692011834,
            "f1": 0.6060606055647382,
            "tp": 20.0,
            "fp": 20.0,
            "fn": 6.0,
            "num_predictions": 40,
            "config_path": "outputs/final_current_best_heatmap/best_config.yaml",
            "replace_current_best": False,
        },
        {
            "method": "heatmap_only_current_best",
            "precision": 0.5263157894598338,
            "recall": 0.7692307692011834,
            "f1": 0.6249999994980467,
            "tp": 20.0,
            "fp": 18.0,
            "fn": 6.0,
            "num_predictions": 38,
            "config_path": "outputs/final_current_best_heatmap_only/best_config.yaml",
            "replace_current_best": False,
        },
        {
            "method": "heatmap_top150_high_recall",
            "precision": 0.479166666656684,
            "recall": 0.8846153845813609,
            "f1": 0.6216216211395179,
            "tp": 23.0,
            "fp": 25.0,
            "fn": 3.0,
            "num_predictions": 48,
            "config_path": "outputs/heatmap_candidate_sweep/heatmap_candidate_sweep_results.csv",
            "replace_current_best": False,
        },
        {
            "method": "heatmap_postfilter_best",
            "precision": best["precision"],
            "recall": best["recall"],
            "f1": best["f1"],
            "tp": best["tp"],
            "fp": best["fp"],
            "fn": best["fn"],
            "num_predictions": best["num_predictions"],
            "config_path": "outputs/heatmap_postfilter_sweep/best_postfilter_config.yaml",
            "replace_current_best": bool(float(best["f1"]) > 0.625 and float(best["recall"]) >= 0.77),
        },
    ]
    refined_dir = REPO_ROOT / "outputs/heatmap_refined_final"
    refined_dir.mkdir(parents=True, exist_ok=True)
    write_rows(refined_dir / "comparison_summary.csv", final_comparison)
    decision = {
        "current_heatmap_only_f1": 0.6249999994980467,
        "best_postfilter_f1": best["f1"],
        "best_postfilter_recall": best["recall"],
        "best_ranker_f1": None,
        "replace_current_best": bool(float(best["f1"]) > 0.625 and float(best["recall"]) >= 0.77),
        "reason": "replace_with_postfilter" if float(best["f1"]) > 0.625 and float(best["recall"]) >= 0.77 else "keep_heatmap_only_best",
    }
    (refined_dir / "final_decision.json").write_text(json.dumps(decision, indent=2) + "\n")

    print("Heatmap post-filter summary")
    print(f"- best: P={float(best['precision']):.4f} R={float(best['recall']):.4f} F1={float(best['f1']):.4f} pred={best['num_predictions']}")
    if high_recall_idx is not None:
        high = rows[high_recall_idx]
        print(f"- high recall: P={float(high['precision']):.4f} R={float(high['recall']):.4f} F1={float(high['f1']):.4f} pred={high['num_predictions']}")
    print(f"- replace current best: {decision['replace_current_best']}")
    print(f"- outputs: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
