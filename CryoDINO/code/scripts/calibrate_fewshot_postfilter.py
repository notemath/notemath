#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from hard_negative_utils import load_config, require_path, resolve_checkpoint, runtime_config, save_overlay  # noqa: E402
from evaluate_coordinate_gated_hungarian_predictions import gated_hungarian_match  # noqa: E402
from models.cryomae_selfsupervised_adapter import attach_adapter  # noqa: E402
from heatmap_candidate_postfilter_sweep import (  # noqa: E402
    apply_candidate_cap,
    apply_filters,
    generate_or_load_candidates,
    load_heatmap_model,
    source_features,
    source_row_for_topk,
    topk_indices,
)
from infer_heatmap_with_reranker import candidate_features  # noqa: E402
from repro.cryomae.reproduce import (  # noqa: E402
    CryoPPP,
    PAPER_DIAMETERS,
    distance_nms,
    load_gray,
    load_model_from_checkpoint,
    normalize_patch,
)
from run_final_method_on_dataset import distance_match_metrics, match_radius_from_config, resolve_gt_path  # noqa: E402
from mine_hard_negatives import image_paths, load_gt_groups  # noqa: E402


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_stems(path: Path) -> list[str]:
    image_suffixes = {".mrc", ".mrcs", ".map", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    stems: list[str] = []
    for line in require_path(path, path.name).read_text().splitlines():
        value = line.strip()
        if not value:
            continue
        candidate = Path(value)
        stems.append(candidate.stem if candidate.suffix.lower() in image_suffixes else value)
    return stems


def source_topk(name: str) -> int:
    text = str(name)
    if not text.startswith("heatmap_top"):
        raise ValueError(f"Unsupported source: {name}")
    return int(text.replace("heatmap_top", ""))


def optional_values(values: str) -> list[float | None]:
    out: list[float | None] = []
    for value in values.split(","):
        value = value.strip()
        if not value:
            continue
        out.append(None if value.lower() in {"none", "null"} else float(value))
    return out


def parse_selection_specs(value: str) -> list[tuple[str, float]]:
    specs: list[tuple[str, float]] = []
    for item in value.replace(",", ";").split(";"):
        item = item.strip()
        if not item:
            continue
        method, separator, threshold = item.partition(":")
        method = method.strip()
        if method not in {"fixed_topk", "support_density_topn", "robust_z", "two_component"}:
            raise ValueError(f"Unsupported candidate selection spec: {item}")
        specs.append((method, float(threshold) if separator else 0.0))
    if not specs:
        raise ValueError("At least one candidate selection spec is required")
    return specs


@torch.no_grad()
def exemplar_features_from_split(model: torch.nn.Module, split_dir: Path, cfg, batch_size: int = 64) -> torch.Tensor:
    table = pd.read_csv(require_path(split_dir / "positive_exemplars.csv", "positive_exemplars.csv"))
    patches = []
    for path in table["patch_path"]:
        patches.append(normalize_patch(np.load(path).astype(np.float32), cfg.normalize_mode))
    feats: list[torch.Tensor] = []
    device = next(model.parameters()).device
    for start in range(0, len(patches), batch_size):
        batch = torch.stack(patches[start : start + batch_size]).to(device)
        feats.append(model.features(batch).detach())
    return torch.cat(feats, dim=0)


def select_predictions(
    df: pd.DataFrame,
    params: dict[str, Any],
    *,
    cache: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] | None = None,
    cache_size: int = 0,
    cache_stats: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    keep = apply_filters(df, params)
    keep = apply_candidate_cap(df, keep, params)
    cache_key: tuple[Any, ...] | None = None
    if cache is not None and cache_size > 0:
        cache_key = (
            id(df),
            len(keep),
            round(float(params["final_nms_radius"]), 6),
            np.packbits(keep, bitorder="little").tobytes(),
        )
        cached = cache.get(cache_key)
        if cached is not None:
            cache.move_to_end(cache_key)
            if cache_stats is not None:
                cache_stats["hits"] = cache_stats.get("hits", 0) + 1
            return cached
        if cache_stats is not None:
            cache_stats["misses"] = cache_stats.get("misses", 0) + 1
    sub = df.loc[keep].copy()
    if sub.empty:
        result = (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    else:
        coords = sub[["x", "y"]].to_numpy(dtype=np.float32)
        scores = sub["heatmap_score"].to_numpy(dtype=np.float32)
        keep_nms = distance_nms(
            coords, scores, float(params["final_nms_radius"])
        )
        result = (coords[keep_nms], scores[keep_nms])
    if cache is not None and cache_key is not None and cache_size > 0:
        cache[cache_key] = result
        cache.move_to_end(cache_key)
        while len(cache) > cache_size:
            cache.popitem(last=False)
    return result


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    tp = float(sum(r["tp"] for r in rows))
    fp = float(sum(r["fp"] for r in rows))
    fn = float(sum(r["fn"] for r in rows))
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-9)
    f1_values = np.asarray([float(row["f1"]) for row in rows], dtype=np.float32)
    precision_values = np.asarray([float(row["precision"]) for row in rows], dtype=np.float32)
    recall_values = np.asarray([float(row["recall"]) for row in rows], dtype=np.float32)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_f1": float(f1_values.mean()) if len(f1_values) else 0.0,
        "macro_precision": float(precision_values.mean()) if len(precision_values) else 0.0,
        "macro_recall": float(recall_values.mean()) if len(recall_values) else 0.0,
        "macro_f1": float(f1_values.mean()) if len(f1_values) else 0.0,
        "std_f1": float(f1_values.std()) if len(f1_values) else 0.0,
        "min_recall": float(recall_values.min()) if len(recall_values) else 0.0,
    }


def support_match_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    radius: float,
    algorithm: str,
) -> dict[str, float]:
    if algorithm == "gated_hungarian":
        tp, fp, fn = gated_hungarian_match(pred, gt, radius)
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        return {
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
            "precision": precision,
            "recall": recall,
            "f1": 2.0 * precision * recall / (precision + recall + 1e-9),
        }
    if algorithm == "greedy":
        return distance_match_metrics(pred, gt, radius)
    raise ValueError(f"Unsupported support match algorithm: {algorithm}")


def better_eligible(candidate: dict[str, Any], current: dict[str, Any] | None) -> bool:
    if current is None:
        return True
    return (
        float(candidate["f1"]),
        float(candidate["precision"]),
        -int(candidate["num_predictions"]),
    ) > (
        float(current["f1"]),
        float(current["precision"]),
        -int(current["num_predictions"]),
    )


def better_any(candidate: dict[str, Any], current: dict[str, Any] | None) -> bool:
    if current is None:
        return True
    return (
        float(candidate["f1"]),
        float(candidate["recall"]),
        float(candidate["precision"]),
    ) > (
        float(current["f1"]),
        float(current["recall"]),
        float(current["precision"]),
    )


def write_progress(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def choose_crossfit_config(
    rows: list[dict[str, Any]],
    per_config: list[list[dict[str, Any]]],
    *,
    minimum_recall: float,
) -> tuple[int, dict[str, Any]]:
    """Select one post-filter setting by leave-one-support-micrograph-out CV.

    A fold chooses its setting only from the other support micrographs.  The
    final query setting is the modal fold choice, with held-out F1 and full
    support macro-F1 used solely as deterministic tie breakers.  Query data is
    never read by this function.
    """
    if not rows or len(rows) != len(per_config):
        raise ValueError("Cross-fit inputs must contain one metric list per configuration")
    n_folds = len(per_config[0]) if per_config else 0
    if n_folds < 2:
        raise ValueError("Support cross-fit selection requires at least two support micrographs")
    if any(len(values) != n_folds for values in per_config):
        raise ValueError("Inconsistent per-support metric lengths during cross-fit selection")

    fold_choices: list[dict[str, Any]] = []
    for heldout in range(n_folds):
        candidates: list[tuple[tuple[float, float, float, float, int], int]] = []
        for index, metric_rows in enumerate(per_config):
            train_rows = [row for row_index, row in enumerate(metric_rows) if row_index != heldout]
            mean_recall = float(np.mean([float(row["recall"]) for row in train_rows]))
            mean_precision = float(np.mean([float(row["precision"]) for row in train_rows]))
            mean_f1 = float(np.mean([float(row["f1"]) for row in train_rows]))
            std_f1 = float(np.std([float(row["f1"]) for row in train_rows]))
            if mean_recall + 1e-12 < float(minimum_recall):
                continue
            candidates.append(
                ((mean_f1, mean_precision, mean_recall, -std_f1, -int(rows[index]["num_predictions"])), index)
            )
        if not candidates:
            for index, metric_rows in enumerate(per_config):
                train_rows = [row for row_index, row in enumerate(metric_rows) if row_index != heldout]
                mean_recall = float(np.mean([float(row["recall"]) for row in train_rows]))
                mean_precision = float(np.mean([float(row["precision"]) for row in train_rows]))
                mean_f1 = float(np.mean([float(row["f1"]) for row in train_rows]))
                std_f1 = float(np.std([float(row["f1"]) for row in train_rows]))
                candidates.append(
                    ((mean_f1, mean_precision, mean_recall, -std_f1, -int(rows[index]["num_predictions"])), index)
                )
        _, choice = max(candidates, key=lambda item: item[0])
        held = per_config[choice][heldout]
        fold_choices.append(
            {
                "heldout_support_micrograph_index": heldout,
                "selected_config_index": choice,
                "heldout_precision": float(held["precision"]),
                "heldout_recall": float(held["recall"]),
                "heldout_f1": float(held["f1"]),
            }
        )

    selections = Counter(int(row["selected_config_index"]) for row in fold_choices)
    chosen_index = max(
        selections,
        key=lambda index: (
            int(selections[index]),
            float(np.mean([row["heldout_f1"] for row in fold_choices if int(row["selected_config_index"]) == index])),
            float(rows[index]["macro_f1"]),
            float(rows[index]["macro_precision"]),
            -int(rows[index]["num_predictions"]),
        ),
    )
    payload = {
        "selection_mode": "support_leave_one_micrograph_out_modal_config",
        "minimum_train_fold_recall": float(minimum_recall),
        "num_support_micrographs": n_folds,
        "fold_choices": fold_choices,
        "selected_config_index": int(chosen_index),
        "selected_config_frequency": int(selections[chosen_index]),
        "all_config_frequencies": {str(index): int(count) for index, count in sorted(selections.items())},
        "query_gt_used_for_selection": False,
    }
    return int(chosen_index), payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate few-shot heatmap post-filter using support micrographs only.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline_checkpoint", type=Path, default=None)
    parser.add_argument("--heatmap_checkpoint", type=Path, required=True)
    parser.add_argument("--token-adapter-checkpoint", type=Path, default=None, help="Optional v67 CryoMAE-inspired token adapter.")
    parser.add_argument("--split_dir", type=Path, required=True)
    parser.add_argument("--micrograph_dir", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--dataset_empiar", default=None)
    parser.add_argument("--candidate_sweep_results", type=Path, default=Path("outputs/heatmap_candidate_sweep/heatmap_candidate_sweep_results.csv"))
    parser.add_argument("--candidate-sources", default="heatmap_top100,heatmap_top150,heatmap_top200")
    parser.add_argument(
        "--heatmap-score-min",
        default="None",
        help="Optional absolute heatmap-score thresholds. This is independent of per-image score normalization.",
    )
    parser.add_argument("--black-pixel-ratio-max", default="0.2,0.25,0.3,0.35,None")
    parser.add_argument("--largest-dark-blob-area-max", default="800,1000,1200,1500,None")
    parser.add_argument("--peak-sharpness-min", default="0.02,0.05,0.1,0.15,None")
    parser.add_argument("--sim-particle-max-min", default="None,-0.5,-0.3,-0.1,0.0")
    parser.add_argument("--final-nms-radius", default="60,80,100")
    parser.add_argument(
        "--final-nms-radius-factors",
        default="",
        help="Optional particle-diameter fractions. When set, these replace absolute NMS radii.",
    )
    parser.add_argument(
        "--candidate-selection-specs",
        default="fixed_topk:0",
        help=(
            "Semicolon-separated method:threshold pairs "
            "(fixed_topk, support_density_topn, robust_z, two_component). "
            "support_density_topn uses the support particle-count reference and "
            "--adaptive-max-factors to set a query-safe per-micrograph cap."
        ),
    )
    parser.add_argument("--adaptive-separation-min", default="0.0")
    parser.add_argument(
        "--adaptive-max-factors",
        default="0.0",
        help="Safety-cap factors multiplied by the support 80th-percentile particle count; 0 disables the cap.",
    )
    parser.add_argument("--robust-selection", action="store_true")
    parser.add_argument("--recall-retention", type=float, default=0.90)
    parser.add_argument("--stability-weight", type=float, default=0.10)
    parser.add_argument(
        "--minimum-recall-floor",
        type=float,
        default=0.70,
        help=(
            "Minimum support recall allowed while selecting a calibration. "
            "The default preserves the historical protocol; lower values are "
            "useful for a deliberately precision-oriented support-only calibration."
        ),
    )
    parser.add_argument(
        "--support-match-radius-factor",
        type=float,
        default=None,
        help="Optional support matching radius as a fraction of particle diameter.",
    )
    parser.add_argument(
        "--support-match-algorithm",
        choices=("greedy", "gated_hungarian"),
        default="greedy",
        help="Support-only operating-point evaluator. Historical runs used greedy matching.",
    )
    parser.add_argument(
        "--support-selection-aggregation",
        choices=("micro", "macro"),
        default="micro",
        help="Metric aggregation used only to choose the support operating point.",
    )
    parser.add_argument(
        "--support-crossfit-select",
        action="store_true",
        help=(
            "Choose one configuration by leave-one-support-micrograph-out cross-fitting. "
            "Each fold selects on the other support micrographs; query GT is never used."
        ),
    )
    parser.add_argument(
        "--selection-cache-size",
        type=int,
        default=4096,
        help=(
            "Bounded cache for identical candidate-mask/NMS evaluations. "
            "This changes runtime only; set to 0 to disable."
        ),
    )
    parser.add_argument("--inference-batch", type=int, default=256)
    parser.add_argument(
        "--candidate-extraction",
        choices=("tile_local", "global_logit_stitch"),
        default="tile_local",
        help="Geometry used to turn overlapping heatmap tiles into candidates.",
    )
    parser.add_argument(
        "--subpixel-refine",
        action="store_true",
        help="Apply bounded quadratic peak refinement after global-logit stitching.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    empiar = str(args.dataset_empiar or config.get("empiar", "10093"))
    checkpoint = resolve_checkpoint(args.baseline_checkpoint or config.get("checkpoint"))
    cfg = runtime_config(config, checkpoint, args.output_dir)
    cfg.use_hard_negative_penalty = False
    cfg.use_hard_negatives = False
    cfg.inference_batch = int(args.inference_batch)
    dataset = CryoPPP(Path(cfg.data_root), cfg.empiar)
    model, cfg, _ref, _coords = load_model_from_checkpoint(checkpoint, cfg)
    if args.token_adapter_checkpoint is not None:
        attach_adapter(model, require_path(args.token_adapter_checkpoint, "token adapter checkpoint"), next(model.parameters()).device)
    model.eval()
    device = next(model.parameters()).device
    heat_head, heat_payload = load_heatmap_model(args.heatmap_checkpoint, device)
    from models.reviewer_ablation_readout import restore_lora_from_payload
    restore_lora_from_payload(model, heat_payload)
    head_cfg = dict(heat_payload.get("head_config", {}))
    sim_filter_values = optional_values(args.sim_particle_max_min)
    needs_particle_similarity = any(value is not None for value in sim_filter_values)
    ex_feat = exemplar_features_from_split(model, args.split_dir, cfg) if needs_particle_similarity else None
    diameter = float(PAPER_DIAMETERS.get(empiar, PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size)))
    crop_size = int(max(cfg.crop_size, round(diameter * 1.5)))
    match_radius = (
        diameter * float(args.support_match_radius_factor)
        if args.support_match_radius_factor is not None
        else match_radius_from_config(config, empiar, None)
    )
    gt_path = resolve_gt_path(args.gt_dir, empiar) if args.gt_dir is not None else None
    gt_groups = load_gt_groups(args.gt_dir, empiar) if args.gt_dir is not None else {}
    support_stems = read_stems(args.split_dir / "support_micrographs.txt")
    path_by_stem = {path.stem: path for path in image_paths(args.micrograph_dir)}
    sweep = pd.read_csv(require_path(args.candidate_sweep_results, "candidate_sweep_results"))
    sources = [s.strip() for s in args.candidate_sources.split(",") if s.strip()]
    source_rows = {source: source_row_for_topk(sweep, source_topk(source)) for source in sources}
    support_gt_counts = [len(gt_groups.get(stem, [])) for stem in support_stems]
    support_count_reference = float(np.percentile(support_gt_counts, 80)) if support_gt_counts else 0.0

    features_by_source: dict[str, list[pd.DataFrame]] = {source: [] for source in sources}
    first_image = None
    first_gt = None
    for stem in support_stems:
        image_path = path_by_stem.get(stem)
        if image_path is None:
            raise FileNotFoundError(f"Support micrograph missing under {args.micrograph_dir}: {stem}")
        image = load_gray(image_path)
        image_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
        if first_image is None:
            first_image = image
            first_gt = gt_groups.get(stem)
        gt = gt_groups.get(stem)
        if gt is None or len(gt) == 0:
            continue
        for source in sources:
            row = source_rows[source]
            coords, scores = generate_or_load_candidates(
                model,
                heat_head,
                head_cfg,
                image,
                cfg,
                row,
                args.inference_batch,
                cache=image_cache,
                candidate_extraction=args.candidate_extraction,
                subpixel_refine=args.subpixel_refine,
            )
            selected = topk_indices(scores, source_topk(source))
            if needs_particle_similarity:
                cand = candidate_features(
                    model,
                    image,
                    coords[selected],
                    scores[selected].astype(np.float32),
                    ex_feat,
                    cfg,
                    max(1, cfg.inference_batch),
                )
                sim_max = cand["sim_particle_max"]
                sim_mean = cand["sim_particle_mean"]
            else:
                sim_max = np.zeros(len(selected), dtype=np.float32)
                sim_mean = np.zeros(len(selected), dtype=np.float32)
            frame = source_features(
                source,
                coords,
                scores,
                selected,
                image,
                gt,
                diameter,
                crop_size,
                sim_max,
                sim_mean,
            )
            frame["micrograph_name"] = stem
            features_by_source[source].append(frame)

    rows: list[dict[str, Any]] = []
    row_params: list[dict[str, Any]] = []
    best_any_idx: int | None = None
    best_any_row: dict[str, Any] | None = None
    best_any_artifact: tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]]] | None = None
    best_eligible_idx: int | None = None
    best_eligible_row: dict[str, Any] | None = None
    best_eligible_artifact: tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]]] | None = None
    per_config_metrics: list[list[dict[str, Any]]] = []
    if args.final_nms_radius_factors.strip():
        nms_values = [
            (float(value) * diameter, float(value))
            for value in args.final_nms_radius_factors.split(",")
            if value.strip()
        ]
    else:
        nms_values = [
            (float(value), float(value) / max(diameter, 1e-6))
            for value in args.final_nms_radius.split(",")
            if value.strip()
        ]
    base_combos = list(
        itertools.product(
            optional_values(args.heatmap_score_min),
            optional_values(args.black_pixel_ratio_max),
            optional_values(args.largest_dark_blob_area_max),
            optional_values(args.peak_sharpness_min),
            sim_filter_values,
            nms_values,
        )
    )
    selection_specs = parse_selection_specs(args.candidate_selection_specs)
    separation_values = [float(value) for value in args.adaptive_separation_min.split(",") if value.strip()]
    cap_factors = [float(value) for value in args.adaptive_max_factors.split(",") if value.strip()]
    combos_by_source: dict[str, list[tuple[Any, ...]]] = {}
    for source in sources:
        source_limit = source_topk(source)
        adaptive_settings = []
        for method, threshold in selection_specs:
            if method == "fixed_topk":
                adaptive_settings.append((method, threshold, 0.0, source_limit, 0.0))
                continue
            if method == "support_density_topn":
                for cap_factor in cap_factors:
                    if cap_factor <= 0 or support_count_reference <= 0:
                        raise ValueError(
                            "support_density_topn requires a positive "
                            "--adaptive-max-factors value and non-empty support GT"
                        )
                    cap = min(
                        source_limit,
                        max(1, int(np.ceil(support_count_reference * cap_factor))),
                    )
                    adaptive_settings.append((method, threshold, 0.0, cap, cap_factor))
                continue
            for separation_min, cap_factor in itertools.product(separation_values, cap_factors):
                if cap_factor <= 0 or support_count_reference <= 0:
                    cap = source_limit
                else:
                    cap = min(source_limit, max(1, int(np.ceil(support_count_reference * cap_factor))))
                adaptive_settings.append((method, threshold, separation_min, cap, cap_factor))
        combos_by_source[source] = [
            (*base, *adaptive)
            for base, adaptive in itertools.product(base_combos, adaptive_settings)
        ]
    total_work = sum(len(values) for values in combos_by_source.values())
    completed_work = 0
    last_progress = 0.0
    start_time = time.time()
    progress_path = args.output_dir / "calibration_progress.json"
    for source, frames in features_by_source.items():
        if not frames:
            continue
        all_features = pd.concat(frames, ignore_index=True)
        grouped_features = [(str(stem), sub.reset_index(drop=True)) for stem, sub in all_features.groupby("micrograph_name")]
        selection_cache: OrderedDict[
            tuple[Any, ...], tuple[np.ndarray, np.ndarray]
        ] = OrderedDict()
        cache_stats = {"hits": 0, "misses": 0}
        match_cache: OrderedDict[tuple[Any, ...], dict[str, float]] = (
            OrderedDict()
        )
        match_cache_stats = {"hits": 0, "misses": 0}
        for (
            heatmap_score_min,
            black_max,
            blob_max,
            sharp_min,
            sim_min,
            nms_spec,
            candidate_selection,
            adaptive_score_threshold,
            adaptive_separation_min,
            adaptive_candidate_cap,
            adaptive_max_factor,
        ) in combos_by_source[source]:
            nms_radius, nms_radius_factor = nms_spec
            params = {
                "candidate_source": source,
                "candidate_extraction": args.candidate_extraction,
                "subpixel_refine": bool(args.subpixel_refine),
                "heatmap_score_min": heatmap_score_min,
                "black_pixel_ratio_max": black_max,
                "largest_dark_blob_area_max": blob_max,
                "peak_sharpness_min": sharp_min,
                "peak_isolation_min": None,
                "sim_particle_max_min": sim_min,
                "final_nms_radius": nms_radius,
                "final_nms_radius_factor": nms_radius_factor,
                "candidate_selection": candidate_selection,
                "adaptive_score_threshold": adaptive_score_threshold,
                "adaptive_separation_min": adaptive_separation_min,
                "adaptive_candidate_cap": adaptive_candidate_cap,
                "adaptive_max_factor": adaptive_max_factor,
            }
            per: list[dict[str, Any]] = []
            pred_by_stem: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for stem, sub in grouped_features:
                pred, scores = select_predictions(
                    sub,
                    params,
                    cache=selection_cache,
                    cache_size=max(0, int(args.selection_cache_size)),
                    cache_stats=cache_stats,
                )
                pred_by_stem[stem] = (pred, scores)
                gt = gt_groups.get(stem)
                match_key = (
                    stem,
                    round(float(match_radius), 6),
                    args.support_match_algorithm,
                    len(pred),
                    np.ascontiguousarray(pred, dtype=np.float32).tobytes(),
                )
                metrics = match_cache.get(match_key)
                if metrics is None:
                    match_cache_stats["misses"] += 1
                    metrics = support_match_metrics(
                        pred,
                        gt,
                        match_radius,
                        args.support_match_algorithm,
                    )
                    if args.selection_cache_size > 0:
                        match_cache[match_key] = metrics
                        match_cache.move_to_end(match_key)
                        while len(match_cache) > args.selection_cache_size:
                            match_cache.popitem(last=False)
                else:
                    match_cache_stats["hits"] += 1
                    match_cache.move_to_end(match_key)
                per.append(metrics)
            summary = summarize(per)
            row = {
                **{k: ("None" if v is None else v) for k, v in params.items()},
                "num_predictions": int(sum(len(v[0]) for v in pred_by_stem.values())),
                "precision": summary["precision"],
                "recall": summary["recall"],
                "f1": summary["f1"],
                "mean_f1": summary["mean_f1"],
                "macro_precision": summary["macro_precision"],
                "macro_recall": summary["macro_recall"],
                "macro_f1": summary["macro_f1"],
                "std_f1": summary["std_f1"],
                "min_recall": summary["min_recall"],
                "tp": summary["tp"],
                "fp": summary["fp"],
                "fn": summary["fn"],
                "selection_tag": "",
            }
            rows.append(row)
            row_params.append(dict(params))
            per_config_metrics.append([dict(metric) for metric in per])
            row_idx = len(rows) - 1
            if better_any(row, best_any_row):
                best_any_idx = row_idx
                best_any_row = row
                best_any_artifact = (dict(params), dict(pred_by_stem))
            if float(row["recall"]) >= float(args.minimum_recall_floor) and better_eligible(row, best_eligible_row):
                best_eligible_idx = row_idx
                best_eligible_row = row
                best_eligible_artifact = (dict(params), dict(pred_by_stem))
            completed_work += 1
            now = time.time()
            if completed_work == total_work or completed_work % 1000 == 0 or now - last_progress >= 30.0:
                last_progress = now
                elapsed = max(1e-6, now - start_time)
                rate = completed_work / elapsed
                eta = (total_work - completed_work) / max(rate, 1e-9)
                write_progress(
                    progress_path,
                    {
                        "stage": "support_postfilter_grid",
                        "current_source": source,
                        "completed": completed_work,
                        "total": total_work,
                        "percent": 100.0 * completed_work / max(total_work, 1),
                        "elapsed_seconds": elapsed,
                        "eta_seconds": eta,
                        "rate_configs_per_second": rate,
                        "selection_cache_entries": len(selection_cache),
                        "selection_cache_hits": cache_stats["hits"],
                        "selection_cache_misses": cache_stats["misses"],
                        "match_cache_entries": len(match_cache),
                        "match_cache_hits": match_cache_stats["hits"],
                        "match_cache_misses": match_cache_stats["misses"],
                        "best_any": best_any_row,
                        "best_recall_floor": best_eligible_row,
                    },
                )

    if not rows:
        raise RuntimeError("No support calibration rows produced")
    selected_recall_floor = float(args.minimum_recall_floor)
    crossfit_payload: dict[str, Any] | None = None
    if args.support_crossfit_select:
        best_idx, crossfit_payload = choose_crossfit_config(
            rows,
            per_config_metrics,
            minimum_recall=float(args.minimum_recall_floor),
        )
        best_params = row_params[best_idx]
        grouped = [
            (str(stem), sub.reset_index(drop=True))
            for stem, sub in pd.concat(features_by_source[str(best_params["candidate_source"])], ignore_index=True).groupby("micrograph_name")
        ]
        best_artifact = (
            best_params,
            {stem: select_predictions(frame, best_params) for stem, frame in grouped},
        )
        rows[best_idx]["selection_tag"] = "support_leave_one_micrograph_out_modal_config"
    elif args.robust_selection:
        recall_key = "macro_recall" if args.support_selection_aggregation == "macro" else "recall"
        precision_key = "macro_precision" if args.support_selection_aggregation == "macro" else "precision"
        f1_key = "macro_f1" if args.support_selection_aggregation == "macro" else "f1"
        max_recall = max(float(row[recall_key]) for row in rows)
        selected_recall_floor = min(
            max_recall,
            max(float(args.minimum_recall_floor), float(args.recall_retention) * max_recall),
        )
        eligible_indices = [
            index for index, row in enumerate(rows)
            if float(row[recall_key]) + 1e-12 >= selected_recall_floor
        ]
        best_idx = max(
            eligible_indices,
            key=lambda index: (
                float(rows[index][f1_key]) - float(args.stability_weight) * float(rows[index]["std_f1"]),
                float(rows[index][f1_key]),
                float(rows[index][recall_key]),
                float(rows[index][precision_key]),
                -int(rows[index]["num_predictions"]),
            ),
        )
        best_params = row_params[best_idx]
        grouped = [
            (str(stem), sub.reset_index(drop=True))
            for stem, sub in pd.concat(features_by_source[str(best_params["candidate_source"])], ignore_index=True).groupby("micrograph_name")
        ]
        pred_by_stem = {
            stem: select_predictions(frame, best_params)
            for stem, frame in grouped
        }
        best_artifact = (best_params, pred_by_stem)
        rows[best_idx]["selection_tag"] = "support_stable_f1_relative_recall"
    elif best_eligible_idx is not None and best_eligible_artifact is not None:
        best_idx = best_eligible_idx
        best_artifact = best_eligible_artifact
    else:
        if best_any_idx is None or best_any_artifact is None:
            raise RuntimeError("No best support calibration artifact produced")
        best_idx = best_any_idx
        best_artifact = best_any_artifact
    if not rows[best_idx]["selection_tag"]:
        rows[best_idx]["selection_tag"] = "support_f1_recall_floor" if best_eligible_idx is not None else "support_best_f1_no_recall_floor"
    write_rows(args.output_dir / "calibration_sweep_results.csv", rows)
    best_params, pred_by_stem = best_artifact
    config_payload = {k: ("None" if v is None else v) for k, v in best_params.items()}
    (args.output_dir / "calibrated_postfilter_config.yaml").write_text(yaml.safe_dump(config_payload, sort_keys=False))
    first_stem = support_stems[0]
    if first_image is not None and first_stem in pred_by_stem:
        save_overlay(first_image, pred_by_stem[first_stem][0], first_gt, args.output_dir / "support_predictions_overlay.png")
    summary = {
        "calibration_used_only_support_gt": True,
        "query_gt_used_for_calibration": False,
        "num_support_micrographs": len(support_stems),
        "support_recall_floor": selected_recall_floor,
        "support_count_reference_p80": support_count_reference,
        "candidate_budget_is_per_micrograph_adaptive": str(best_params.get("candidate_selection")) != "fixed_topk",
        "nms_is_particle_diameter_normalized": bool(args.final_nms_radius_factors.strip()),
        "selected": rows[best_idx],
        "match_radius": match_radius,
        "support_match_radius_factor": args.support_match_radius_factor,
        "support_match_algorithm": args.support_match_algorithm,
        "support_selection_aggregation": args.support_selection_aggregation,
        "support_crossfit_selection": crossfit_payload,
    }
    (args.output_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
