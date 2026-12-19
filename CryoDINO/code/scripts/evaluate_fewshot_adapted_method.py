#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from calibrate_fewshot_postfilter import exemplar_features_from_split  # noqa: E402
from hard_negative_utils import load_config, require_path, resolve_checkpoint, runtime_config, save_overlay  # noqa: E402
from models.cryomae_selfsupervised_adapter import attach_adapter  # noqa: E402
from heatmap_candidate_postfilter_sweep import (  # noqa: E402
    generate_or_load_candidates,
    load_heatmap_model,
    source_features,
    source_row_for_topk,
    topk_indices,
)
from infer_heatmap_with_reranker import candidate_features  # noqa: E402
from repro.cryomae.reproduce import CryoPPP, PAPER_DIAMETERS, load_gray, load_model_from_checkpoint  # noqa: E402
from run_final_method_on_dataset import (  # noqa: E402
    distance_match_metrics,
    match_radius_from_config,
    resolve_gt_path,
    summarize_distance,
)
from evaluate_heatmap_postfilter_multigraph import select_predictions, source_topk, write_all_star  # noqa: E402
from mine_hard_negatives import image_paths, load_gt_groups  # noqa: E402


def write_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            return
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_prediction_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_rows(path, rows, ["micrograph_name", "x", "y", "score"])


def read_prediction_csv(path: Path) -> list[dict[str, Any]]:
    """Read a completed per-micrograph prediction file for safe shard resume."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"micrograph_name", "x", "y", "score"}
    if rows and not required.issubset(rows[0]):
        raise ValueError(f"Invalid resumable prediction CSV: {path}")
    return [
        {
            "micrograph_name": str(row["micrograph_name"]),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "score": float(row["score"]),
        }
        for row in rows
    ]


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


def infer_empiar(text: str, fallback: str) -> str:
    match = re.search(r"(\d{5})", text)
    return match.group(1) if match else fallback


def require_exclusive_gpu(device: torch.device) -> None:
    if device.type != "cuda":
        raise RuntimeError("Exclusive GPU profiling requires a CUDA device")
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    other_pids = {int(line.strip()) for line in result.stdout.splitlines()
                  if line.strip().isdigit()} - {os.getpid()}
    if other_pids:
        raise RuntimeError(f"Exclusive GPU profiling found other GPU processes: {sorted(other_pids)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate few-shot adapted heatmap method on query micrographs only.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline_checkpoint", type=Path, default=None)
    parser.add_argument("--heatmap_checkpoint", type=Path, required=True)
    parser.add_argument("--token-adapter-checkpoint", type=Path, default=None, help="Optional v67 CryoMAE-inspired token adapter.")
    parser.add_argument("--postfilter_config", type=Path, required=True)
    parser.add_argument("--split_dir", type=Path, required=True)
    parser.add_argument("--micrograph_dir", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, default=None)
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--dataset_empiar", default=None)
    parser.add_argument("--candidate_sweep_results", type=Path, default=Path("outputs/heatmap_candidate_sweep/heatmap_candidate_sweep_results.csv"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--inference-batch", type=int, default=256)
    parser.add_argument("--no-overlays", action="store_true",
                        help="Skip diagnostic PNG overlays; predictions and metrics are unchanged.")
    parser.add_argument("--require-exclusive-gpu", action="store_true",
                        help="For a dedicated runtime run, reject other GPU processes at start and end.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions").mkdir(exist_ok=True)
    (args.output_dir / "overlays").mkdir(exist_ok=True)
    config = load_config(args.config)
    empiar = str(args.dataset_empiar or infer_empiar(args.dataset_name, str(config.get("empiar", "10093"))))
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
    if args.require_exclusive_gpu:
        require_exclusive_gpu(device)
    from models.reviewer_ablation_readout import restore_lora_from_payload
    restore_lora_from_payload(model, heat_payload)
    head_cfg = dict(heat_payload.get("head_config", {}))
    op = yaml.safe_load(require_path(args.postfilter_config, "postfilter_config").read_text()) or {}
    sim_threshold = op.get("sim_particle_max_min")
    needs_particle_similarity = not (
        sim_threshold is None or str(sim_threshold).lower() in {"none", "null", ""}
    )
    ex_feat = exemplar_features_from_split(model, args.split_dir, cfg) if needs_particle_similarity else None
    (args.output_dir / "method_config_used.yaml").write_text(yaml.safe_dump(op, sort_keys=False))
    diameter = float(PAPER_DIAMETERS.get(empiar, PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size)))
    crop_size = int(max(cfg.crop_size, round(diameter * 1.5)))
    match_radius = match_radius_from_config(config, empiar, None)
    gt_path = resolve_gt_path(args.gt_dir, empiar) if args.gt_dir is not None else None
    gt_groups = load_gt_groups(args.gt_dir, empiar) if args.gt_dir is not None else {}
    query_stems = read_stems(args.split_dir / "query_micrographs.txt")
    path_by_stem = {path.stem: path for path in image_paths(args.micrograph_dir)}
    missing = [stem for stem in query_stems if stem not in path_by_stem]
    if missing:
        raise FileNotFoundError(f"Query split references missing micrographs: {missing[:10]}")
    sweep = pd.read_csv(require_path(args.candidate_sweep_results, "candidate_sweep_results"))
    source_row = source_row_for_topk(sweep, source_topk(op["candidate_source"]))

    per_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    runtime_path = args.output_dir / "per_micrograph_runtime.csv"
    runtime_fields = (
        "micrograph_name", "elapsed_seconds", "peak_gpu_allocated_mib",
        "peak_gpu_reserved_mib", "input_height", "input_width",
    )
    completed_runtime = set()
    if runtime_path.is_file():
        with runtime_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            runtime_fields = tuple(reader.fieldnames or runtime_fields)
            completed_runtime = {row["micrograph_name"] for row in reader}
    runtime_rows: list[dict[str, Any]] = []
    input_shape_counts: dict[str, int] = {}
    for stem in query_stems:
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        image_started = time.perf_counter()
        image_path = path_by_stem[stem]
        image = load_gray(image_path)
        shape = "x".join(str(value) for value in image.shape)
        input_shape_counts[shape] = input_shape_counts.get(shape, 0) + 1
        gt = gt_groups.get(stem)
        prediction_path = args.output_dir / "predictions" / f"{stem}.csv"
        if prediction_path.is_file() and not (
                args.require_exclusive_gpu and stem not in completed_runtime):
            # Per-micrograph CSVs are written only after inference and selection
            # finish.  Reusing them makes interrupted GPU runs resumable without
            # changing predictions or consulting query GT for selection.
            image_rows = read_prediction_csv(prediction_path)
            pred = np.asarray(
                [[row["x"], row["y"]] for row in image_rows], dtype=np.float32
            ).reshape(-1, 2)
            pred_scores = np.asarray(
                [row["score"] for row in image_rows], dtype=np.float32
            )
            print(f"{stem}: resumed existing predictions ({len(pred)})", flush=True)
        else:
            coords, scores = generate_or_load_candidates(
                model,
                heat_head,
                head_cfg,
                image,
                cfg,
                source_row,
                args.inference_batch,
                cache={},
                candidate_extraction=str(op.get("candidate_extraction", "tile_local")),
                subpixel_refine=bool(op.get("subpixel_refine", False)),
            )
            selected = topk_indices(scores, source_topk(op["candidate_source"]))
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
            features = source_features(
                str(op["candidate_source"]),
                coords,
                scores,
                selected,
                image,
                # Query labels are evaluation-only. Candidate scoring and selection
                # must not receive them, even as diagnostic feature columns.
                np.empty((0, 2), dtype=np.float32),
                diameter,
                crop_size,
                sim_max,
                sim_mean,
            )
            pred, pred_scores, _selected = select_predictions(features, op)
            image_rows = [
                {"micrograph_name": stem, "x": float(x), "y": float(y), "score": float(score)}
                for (x, y), score in zip(pred, pred_scores)
            ]
            write_all_star(args.output_dir / "predictions" / f"{stem}.star", image_rows)
            write_prediction_csv(prediction_path, image_rows)
            if not args.no_overlays:
                save_overlay(image, pred, gt, args.output_dir / "overlays" / f"{stem}.png")
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            if stem not in completed_runtime:
                runtime_row = {
                    "micrograph_name": stem,
                    "elapsed_seconds": time.perf_counter() - image_started,
                    "peak_gpu_allocated_mib": (
                        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                        if torch.cuda.is_available() else 0.0
                    ),
                    "peak_gpu_reserved_mib": (
                        torch.cuda.max_memory_reserved(device) / (1024 ** 2)
                        if torch.cuda.is_available() else 0.0
                    ),
                    "input_height": int(image.shape[0]),
                    "input_width": int(image.shape[1]),
                }
                runtime_rows.append(runtime_row)
                with runtime_path.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=runtime_fields, extrasaction="ignore")
                    if handle.tell() == 0:
                        writer.writeheader()
                    writer.writerow(runtime_row)
                completed_runtime.add(stem)
        prediction_rows.extend(image_rows)
        if gt is not None and len(gt):
            metrics = distance_match_metrics(pred, gt, match_radius)
            per_rows.append(
                {
                    "micrograph_name": stem,
                    "num_gt": int(len(gt)),
                    "num_predictions": int(len(pred)),
                    "tp": metrics["tp"],
                    "fp": metrics["fp"],
                    "fn": metrics["fn"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                }
            )
            print(f"{stem}: P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f} pred={len(pred)} gt={len(gt)}", flush=True)
        else:
            print(f"{stem}: pred={len(pred)} (no GT)", flush=True)

    write_all_star(args.output_dir / "all_predictions.star", prediction_rows)
    write_prediction_csv(args.output_dir / "all_predictions.csv", prediction_rows)
    write_rows(
        args.output_dir / "per_micrograph_metrics.csv",
        per_rows,
        ["micrograph_name", "num_gt", "num_predictions", "tp", "fp", "fn", "precision", "recall", "f1"],
    )
    summary = summarize_distance(per_rows) if per_rows else {}
    split_summary = json.loads((args.split_dir / "split_summary.json").read_text())
    summary.update(
        {
            "dataset_name": args.dataset_name,
            "setting": "fewshot_adapted",
            "num_support_micrographs": int(split_summary["num_support_micrographs"]),
            "num_query_micrographs": int(split_summary["num_query_micrographs"]),
            "num_positive_exemplars": int(split_summary.get("num_positive_exemplars", 0)),
            "num_random_regions": int(split_summary.get("num_random_regions", 0)),
            "support_gt_used": True,
            "query_gt_used_for_training": False,
            "query_gt_used_for_threshold_selection": False,
            "match_radius": match_radius,
            "dataset_empiar": empiar,
            "evaluation_metric": "distance_center",
            "query_micrographs_with_gt": len(per_rows),
        }
    )
    if args.require_exclusive_gpu:
        require_exclusive_gpu(device)
    if runtime_path.is_file():
        with runtime_path.open(newline="", encoding="utf-8") as handle:
            recorded_times = list(csv.DictReader(handle))
        if recorded_times:
            seconds = [float(row["elapsed_seconds"]) for row in recorded_times]
            summary["runtime_profile"] = {
                "scope": (
                    "per micrograph after model load, including image I/O, inference and candidate selection"
                    + ("; overlays skipped" if args.no_overlays else " and overlay")
                ),
                "num_profiled_micrographs": len(recorded_times),
                "mean_seconds": float(np.mean(seconds)),
                "median_seconds": float(np.median(seconds)),
                "p95_seconds": float(np.percentile(seconds, 95)),
                "peak_gpu_allocated_mib": max(float(row["peak_gpu_allocated_mib"]) for row in recorded_times),
                "peak_gpu_reserved_mib": max(float(row["peak_gpu_reserved_mib"]) for row in recorded_times),
                "exclusive_gpu_requested": bool(args.require_exclusive_gpu),
                "inference_batch": int(args.inference_batch),
                "input_shape_counts": input_shape_counts,
                "weights_dtype": str(next(model.parameters()).dtype),
                "torch_version": str(torch.__version__),
                "cuda_version": torch.version.cuda,
                "cpu_threads": torch.get_num_threads(),
                "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "model_load_included": False,
                "cold_start_first_micrograph_included": True,
            }
    (args.output_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
