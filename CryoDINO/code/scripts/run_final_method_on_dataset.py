#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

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
)
from heatmap_candidate_postfilter_sweep import (  # noqa: E402
    generate_or_load_candidates,
    load_heatmap_model,
    save_patch_grid,
    source_features,
    source_row_for_topk,
    topk_indices,
)
from infer_heatmap_with_reranker import candidate_features  # noqa: E402
from repro.cryomae.reproduce import (  # noqa: E402
    CryoPPP,
    PAPER_DIAMETERS,
    exemplar_features,
    load_gray,
    load_model_from_checkpoint,
)
from evaluate_heatmap_postfilter_multigraph import (  # noqa: E402
    select_predictions,
    source_topk,
    summarize,
    write_all_star,
)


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


def resolve_gt_path(path: Path | None, empiar: str) -> Path | None:
    if path is None:
        return None
    if not path.exists():
        return None
    if path.is_file():
        return path
    candidates = [
        path / f"empiar-{empiar}_particles_selected.star",
        path / f"empiar-{empiar}_particles_selected.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(list(path.glob("*.star")) + list(path.glob("*.csv")))
    return matches[0] if matches else None


def micrograph_paths(directory: Path) -> list[Path]:
    exts = {".mrc", ".mrcs", ".map", ".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    return sorted(path for path in require_path(directory, "micrograph_dir").iterdir() if path.is_file() and path.suffix.lower() in exts)


def read_split_stems(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    require_path(path, "split_query_only")
    stems = set()
    for raw in path.read_text().splitlines():
        item = raw.strip()
        if not item or item.startswith("#"):
            continue
        stems.add(Path(item).stem)
    if not stems:
        raise ValueError(f"split_query_only contains no micrograph stems: {path}")
    return stems


def load_method_config(path: Path, key: str) -> dict[str, Any]:
    data = yaml.safe_load(require_path(path, "method_config").read_text()) or {}
    if key in data:
        return dict(data[key])
    if "fixed_best_multigraph_config" in data:
        return dict(data["fixed_best_multigraph_config"])
    if "candidate_source" in data:
        return dict(data)
    raise ValueError(f"Method config lacks {key!r}, fixed_best_multigraph_config, or top-level candidate_source: {path}")


def write_method_config(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def file_hash(path: Path) -> str:
    return hashlib.sha256(require_path(path, "method_config").read_bytes()).hexdigest()[:16]


def infer_empiar(dataset_name: str, fallback: str) -> str:
    match = re.search(r"(\d{5})", dataset_name)
    return match.group(1) if match else fallback


def match_radius_from_config(config: dict[str, Any], dataset_empiar: str, explicit: float | None = None) -> float:
    if explicit is not None:
        return float(explicit)
    evaluation = config.get("evaluation", {}) or {}
    if isinstance(evaluation, dict) and evaluation.get("match_radius") is not None:
        return float(evaluation["match_radius"])
    diameter = PAPER_DIAMETERS.get(str(dataset_empiar))
    if diameter is not None:
        return float(diameter) * 0.5
    return 74.5


def distance_match_metrics(pred: np.ndarray, gt: np.ndarray | None, radius: float) -> dict[str, float]:
    if gt is None:
        return {"tp": np.nan, "fp": np.nan, "fn": np.nan, "precision": np.nan, "recall": np.nan, "f1": np.nan}
    matched = np.zeros(len(gt), dtype=bool)
    tp = fp = 0
    if len(pred) and len(gt):
        dist = np.sqrt(((pred[:, None, :] - gt[None, :, :]) ** 2).sum(axis=2))
        for i in np.argsort(dist.min(axis=1)):
            masked = np.where(matched, np.inf, dist[i])
            best = int(np.argmin(masked))
            if masked[best] <= radius:
                matched[best] = True
                tp += 1
            else:
                fp += 1
    else:
        fp += len(pred)
    fn = int((~matched).sum())
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return {"tp": float(tp), "fp": float(fp), "fn": float(fn), "precision": precision, "recall": recall, "f1": f1}


def summarize_distance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_gt = int(sum(int(row["num_gt"]) for row in rows))
    total_pred = int(sum(int(row["num_predictions"]) for row in rows))
    tp = float(sum(float(row["tp"]) for row in rows))
    fp = float(sum(float(row["fp"]) for row in rows))
    fn = float(sum(float(row["fn"]) for row in rows))
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    ps = np.asarray([float(row["precision"]) for row in rows], dtype=np.float32)
    rs = np.asarray([float(row["recall"]) for row in rows], dtype=np.float32)
    fs = np.asarray([float(row["f1"]) for row in rows], dtype=np.float32)
    return {
        "num_micrographs": len(rows),
        "total_gt": total_gt,
        "total_predictions": total_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "micro_precision": float(precision),
        "micro_recall": float(recall),
        "micro_f1": float(f1),
        "macro_precision": float(ps.mean()) if len(ps) else None,
        "macro_recall": float(rs.mean()) if len(rs) else None,
        "macro_f1": float(fs.mean()) if len(fs) else None,
        "median_f1": float(np.median(fs)) if len(fs) else None,
        "std_f1": float(fs.std()) if len(fs) else None,
    }


def write_prediction_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_rows(path, rows, fieldnames=["micrograph_name", "x", "y", "score"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the frozen final DINO heatmap post-filter method on one dataset.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline_checkpoint", type=Path, default=Path("repro/runs/table1_10345_dinov3b_topazdenoised_u360_masked_20260628T141403Z/model.pt"))
    parser.add_argument("--heatmap_checkpoint", type=Path, required=True)
    parser.add_argument("--method_config", type=Path, required=True)
    parser.add_argument("--method_config_key", default="fixed_best_multigraph_config")
    parser.add_argument("--micrograph_dir", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, default=None)
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--dataset_empiar", default=None)
    parser.add_argument("--match_radius", type=float, default=None)
    parser.add_argument("--split_query_only", type=Path, default=None, help="Optional text file limiting evaluation to listed query micrograph stems.")
    parser.add_argument("--candidate_sweep_results", type=Path, default=Path("outputs/heatmap_candidate_sweep/heatmap_candidate_sweep_results.csv"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--inference-batch", type=int, default=256)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions").mkdir(exist_ok=True)
    (args.output_dir / "overlays").mkdir(exist_ok=True)
    run_log = args.output_dir / "run_log.txt"
    log_handle = run_log.open("w")

    def log(message: str) -> None:
        print(message, flush=True)
        log_handle.write(message + "\n")
        log_handle.flush()

    op = load_method_config(args.method_config, args.method_config_key)
    write_method_config(args.output_dir / "method_config_used.yaml", op)
    method_hash = file_hash(args.method_config)
    config = load_config(args.config)
    dataset_empiar = str(args.dataset_empiar or infer_empiar(args.dataset_name, str(config.get("empiar", "10345"))))
    match_radius = match_radius_from_config(config, dataset_empiar, args.match_radius)
    checkpoint = resolve_checkpoint(args.baseline_checkpoint)
    cfg = runtime_config(config, checkpoint, args.output_dir)
    cfg.use_hard_negative_penalty = False
    cfg.use_hard_negatives = False
    cfg.inference_batch = int(args.inference_batch)
    dataset = CryoPPP(Path(cfg.data_root), cfg.empiar)
    gt_path = resolve_gt_path(args.gt_dir, dataset_empiar)
    has_gt = gt_path is not None

    model, cfg, ref, exemplar_coords = load_model_from_checkpoint(checkpoint, cfg)
    model.eval()
    device = next(model.parameters()).device
    heat_head, heat_payload = load_heatmap_model(args.heatmap_checkpoint, device)
    from models.reviewer_ablation_readout import restore_lora_from_payload
    restore_lora_from_payload(model, heat_payload)
    head_cfg = dict(heat_payload.get("head_config", {}))
    ex_feat = exemplar_features(model, dataset, ref, exemplar_coords, cfg)
    diameter = float(PAPER_DIAMETERS.get(dataset_empiar, PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size)))
    crop_size = int(max(cfg.crop_size, round(diameter * 1.5)))
    sweep = pd.read_csv(require_path(args.candidate_sweep_results, "candidate_sweep_results"))
    source_row = source_row_for_topk(sweep, source_topk(op["candidate_source"]))
    allowed_stems = read_split_stems(args.split_query_only)
    all_paths = micrograph_paths(args.micrograph_dir)
    eval_paths = [path for path in all_paths if allowed_stems is None or path.stem in allowed_stems]
    if not eval_paths:
        raise FileNotFoundError(f"No micrographs selected for evaluation under {args.micrograph_dir}")
    missing_split = sorted(allowed_stems - {path.stem for path in all_paths}) if allowed_stems is not None else []
    if missing_split:
        raise FileNotFoundError(f"split_query_only references missing micrographs: {missing_split[:10]}")

    per_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    log(f"dataset_name={args.dataset_name}")
    log(f"dataset_empiar={dataset_empiar}")
    log(f"method_config={args.method_config}")
    log(f"method_config_hash={method_hash}")
    log(f"candidate_source={op['candidate_source']}")
    log(f"match_radius={match_radius}")
    log(f"gt_path={gt_path if gt_path is not None else 'None'}")
    log(f"num_micrographs_selected={len(eval_paths)}")
    if args.split_query_only is not None:
        log(f"split_query_only={args.split_query_only}")
    for image_path in eval_paths:
        image = load_gray(image_path)
        gt = load_gt(gt_path, dataset, image_path.stem) if has_gt else None
        coords, scores = generate_or_load_candidates(
            model,
            heat_head,
            head_cfg,
            image,
            cfg,
            source_row,
            args.inference_batch,
            cache={},
        )
        selected = topk_indices(scores, source_topk(op["candidate_source"]))
        stage_scores = scores[selected].astype(np.float32)
        cand = candidate_features(model, image, coords[selected], stage_scores, ex_feat, cfg, max(1, cfg.inference_batch))
        features = source_features(
            str(op["candidate_source"]),
            coords,
            scores,
            selected,
            image,
            np.empty((0, 2), dtype=np.float32) if gt is None else gt,
            diameter,
            crop_size,
            cand["sim_particle_max"],
            cand["sim_particle_mean"],
        )
        pred, pred_scores, _selected_features = select_predictions(features, op)
        image_rows = [
            {"micrograph_name": image_path.stem, "x": float(x), "y": float(y), "score": float(score)}
            for (x, y), score in zip(pred, pred_scores)
        ]
        prediction_rows.extend(image_rows)
        write_all_star(
            args.output_dir / "predictions" / f"{image_path.stem}.star",
            image_rows,
        )
        write_prediction_csv(args.output_dir / "predictions" / f"{image_path.stem}.csv", image_rows)
        save_overlay(image, pred, gt, args.output_dir / "overlays" / f"{image_path.stem}.png")
        if has_gt and gt is not None and len(gt):
            metrics = distance_match_metrics(pred, gt, match_radius)
            per_rows.append(
                {
                    "micrograph_name": image_path.stem,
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
            log(
                f"{image_path.stem}: P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
                f"F1={metrics['f1']:.3f} pred={len(pred)} gt={len(gt)}"
            )
        else:
            log(f"{image_path.stem}: pred={len(pred)} (no GT)")

    write_all_star(args.output_dir / "all_predictions.star", prediction_rows)
    write_prediction_csv(args.output_dir / "all_predictions.csv", prediction_rows)
    if per_rows:
        write_rows(
            args.output_dir / "per_micrograph_metrics.csv",
            per_rows,
            fieldnames=[
                "micrograph_name",
                "num_gt",
                "num_predictions",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
            ],
        )
        summary = summarize_distance(per_rows)
        summary["dataset_name"] = args.dataset_name
        summary["has_gt"] = True
    else:
        summary = {
            "dataset_name": args.dataset_name,
            "num_micrographs": len(eval_paths),
            "total_gt": None,
            "total_predictions": len(prediction_rows),
            "tp": None,
            "fp": None,
            "fn": None,
            "micro_precision": None,
            "micro_recall": None,
            "micro_f1": None,
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "median_f1": None,
            "std_f1": None,
            "has_gt": False,
        }
    summary["method_config_path"] = str(args.method_config)
    summary["method_config_used"] = str(args.output_dir / "method_config_used.yaml")
    summary["method_config_hash"] = method_hash
    summary["match_radius"] = match_radius
    summary["dataset_empiar"] = dataset_empiar
    summary["evaluation_metric"] = "distance_center"
    summary["split_query_only"] = str(args.split_query_only) if args.split_query_only is not None else None
    (args.output_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(f"final method outputs: {args.output_dir}")
    log_handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
