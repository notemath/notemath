#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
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
    apply_candidate_cap,
    generate_or_load_candidates,
    label_candidates,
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
    center_box_iou,
    distance_nms,
    exemplar_features,
    load_gray,
    load_model_from_checkpoint,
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


def load_operating_point(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(require_path(path, "operating_point").read_text()) or {}
    if "candidate_source" not in data:
        raise ValueError(f"operating point lacks candidate_source: {path}")
    return data


def source_topk(name: str) -> int:
    text = str(name)
    if not text.startswith("heatmap_top"):
        raise ValueError(f"Unsupported heatmap candidate source: {name}")
    return int(text.replace("heatmap_top", ""))


def optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {"none", "null", ""}:
        return None
    if pd.isna(value):
        return None
    return float(value)


def apply_operating_point(features: pd.DataFrame, op: dict[str, Any]) -> np.ndarray:
    keep = np.ones(len(features), dtype=bool)
    rules = [
        ("heatmap_score_min", "heatmap_score", ">="),
        ("black_pixel_ratio_max", "black_pixel_ratio", "<="),
        ("largest_dark_blob_area_max", "largest_dark_blob_area", "<="),
        ("peak_sharpness_min", "peak_sharpness", ">="),
        ("peak_isolation_min", "peak_isolation", ">="),
        ("sim_particle_max_min", "sim_particle_max", ">="),
    ]
    for key, col, op_name in rules:
        threshold = optional_float(op.get(key))
        if threshold is None:
            continue
        values = features[col].to_numpy(dtype=np.float32)
        if op_name == "<=":
            keep &= values <= threshold
        else:
            keep &= values >= threshold
    selection = str(op.get("candidate_selection", "fixed_topk"))
    score_threshold = optional_float(op.get("adaptive_score_threshold")) or 0.0
    separation_min = optional_float(op.get("adaptive_separation_min")) or 0.0
    if selection == "robust_z":
        keep &= features["score_robust_z"].to_numpy(dtype=np.float32) >= score_threshold
        keep &= features["score_tail_separation"].to_numpy(dtype=np.float32) >= separation_min
    elif selection == "two_component":
        keep &= features["score_high_component_prob"].to_numpy(dtype=np.float32) >= score_threshold
        keep &= features["score_component_separation"].to_numpy(dtype=np.float32) >= separation_min
    elif selection not in {"fixed_topk", "support_density_topn"}:
        raise ValueError(f"Unsupported candidate_selection={selection!r}")
    return keep


def select_predictions(features: pd.DataFrame, op: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    # A model may legitimately produce no candidates for a micrograph.  Treat
    # that case as an empty prediction set instead of indexing columns that do
    # not exist on an empty, column-less DataFrame.
    if features.empty:
        return (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            features.copy(),
        )
    keep = apply_operating_point(features, op)
    keep = apply_candidate_cap(features, keep, op)
    sub = features.loc[keep].copy()
    if sub.empty:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32), sub
    coords = sub[["x", "y"]].to_numpy(dtype=np.float32)
    scores = sub["heatmap_score"].to_numpy(dtype=np.float32)
    keep_nms = distance_nms(coords, scores, float(op.get("final_nms_radius", 80)))
    out = sub.iloc[keep_nms].copy()
    return coords[keep_nms], scores[keep_nms], out


def matched_masks(pred: np.ndarray, gt: np.ndarray, diameter: float) -> tuple[np.ndarray, np.ndarray]:
    pred_mask = np.zeros(len(pred), dtype=bool)
    gt_mask = np.zeros(len(gt), dtype=bool)
    if len(pred) == 0 or len(gt) == 0:
        return pred_mask, gt_mask
    ious = center_box_iou(pred.astype(np.float32), gt.astype(np.float32), diameter)
    for i in range(len(pred)):
        best = int(np.argmax(np.where(gt_mask, -1.0, ious[i])))
        if not gt_mask[best] and ious[i, best] >= 0.5:
            pred_mask[i] = True
            gt_mask[best] = True
    return pred_mask, gt_mask


def write_all_star(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        handle.write("data_particles\n\nloop_\n")
        handle.write("_rlnMicrographName #1\n_rlnCoordinateX #2\n_rlnCoordinateY #3\n_rlnAutopickFigureOfMerit #4\n")
        for row in rows:
            handle.write(
                f"{row['micrograph_name']}.mrc {float(row['x']):.3f} {float(row['y']):.3f} {float(row['score']):.6f}\n"
            )


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_gt = int(sum(int(r["num_gt"]) for r in rows))
    total_pred = int(sum(int(r["num_predictions"]) for r in rows))
    tp = float(sum(float(r["tp"]) for r in rows))
    fp = float(sum(float(r["fp"]) for r in rows))
    fn = float(sum(float(r["fn"]) for r in rows))
    micro_precision = tp / (tp + fp + 1e-9)
    micro_recall = tp / (tp + fn + 1e-9)
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall + 1e-9)
    f1s = np.asarray([float(r["f1"]) for r in rows], dtype=np.float32)
    ps = np.asarray([float(r["precision"]) for r in rows], dtype=np.float32)
    rs = np.asarray([float(r["recall"]) for r in rows], dtype=np.float32)
    return {
        "num_micrographs": len(rows),
        "total_gt": total_gt,
        "total_predictions": total_pred,
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "micro_f1": float(micro_f1),
        "macro_precision": float(ps.mean()) if len(ps) else float("nan"),
        "macro_recall": float(rs.mean()) if len(rs) else float("nan"),
        "macro_f1": float(f1s.mean()) if len(f1s) else float("nan"),
        "median_f1": float(np.median(f1s)) if len(f1s) else float("nan"),
        "std_f1": float(f1s.std()) if len(f1s) else float("nan"),
    }


def micrograph_paths(directory: Path) -> list[Path]:
    exts = {".mrc", ".mrcs", ".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    return sorted(path for path in require_path(directory, "micrograph_dir").iterdir() if path.is_file() and path.suffix.lower() in exts)


def resolve_gt_path(path: Path, empiar: str) -> Path:
    path = require_path(path, "gt_dir")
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
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No .star/.csv GT file found in {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a fixed heatmap post-filter operating point over multiple micrographs.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline_checkpoint", type=Path, default=Path("repro/runs/table1_10345_dinov3b_topazdenoised_u360_masked_20260628T141403Z/model.pt"))
    parser.add_argument("--heatmap_checkpoint", type=Path, required=True)
    parser.add_argument("--micrograph_dir", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, required=True)
    parser.add_argument("--operating_point", type=Path, required=True)
    parser.add_argument("--candidate_sweep_results", type=Path, default=Path("outputs/heatmap_candidate_sweep/heatmap_candidate_sweep_results.csv"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--inference-batch", type=int, default=256)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    op = load_operating_point(args.operating_point)
    topk = source_topk(op["candidate_source"])
    config = load_config(args.config)
    checkpoint = resolve_checkpoint(args.baseline_checkpoint)
    cfg = runtime_config(config, checkpoint, args.output_dir)
    cfg.use_hard_negative_penalty = False
    cfg.use_hard_negatives = False
    cfg.inference_batch = int(args.inference_batch)
    dataset = CryoPPP(Path(cfg.data_root), cfg.empiar)
    gt_path = resolve_gt_path(args.gt_dir, cfg.empiar)
    model, cfg, ref, exemplar_coords = load_model_from_checkpoint(checkpoint, cfg)
    model.eval()
    device = next(model.parameters()).device
    heat_head, heat_payload = load_heatmap_model(args.heatmap_checkpoint, device)
    head_cfg = dict(heat_payload.get("head_config", {}))
    ex_feat = exemplar_features(model, dataset, ref, exemplar_coords, cfg)
    diameter = float(PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size))
    crop_size = int(max(cfg.crop_size, round(diameter * 1.5)))
    sweep = pd.read_csv(require_path(args.candidate_sweep_results, "candidate_sweep_results"))
    source_row = source_row_for_topk(sweep, topk)

    per_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    feature_rows: list[pd.DataFrame] = []
    for image_path in micrograph_paths(args.micrograph_dir):
        image = load_gray(image_path)
        gt = load_gt(gt_path, dataset, image_path.stem)
        if gt is None or len(gt) == 0:
            continue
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
        selected = topk_indices(scores, topk)
        stage_scores = scores[selected].astype(np.float32)
        cand = candidate_features(model, image, coords[selected], stage_scores, ex_feat, cfg, max(1, cfg.inference_batch))
        features = source_features(
            str(op["candidate_source"]),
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
        features["micrograph_name"] = image_path.stem
        feature_rows.append(features)
        pred, pred_scores, selected_features = select_predictions(features, op)
        metrics = evaluate_predictions(pred, gt, diameter)
        pred_mask, gt_mask = matched_masks(pred, gt, diameter)
        save_overlay(image, pred, gt, args.output_dir / "overlays" / f"{image_path.stem}.png")
        save_patch_grid(image, pred[~pred_mask], args.output_dir / "false_positive_grids" / f"{image_path.stem}.png", crop_size=crop_size)
        save_patch_grid(image, gt[~gt_mask], args.output_dir / "false_negative_grids" / f"{image_path.stem}.png", crop_size=crop_size)
        for (x, y), score in zip(pred, pred_scores):
            prediction_rows.append(
                {
                    "micrograph_name": image_path.stem,
                    "x": float(x),
                    "y": float(y),
                    "score": float(score),
                }
            )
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
        print(
            f"{image_path.stem}: P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
            f"F1={metrics['f1']:.3f} pred={len(pred)} gt={len(gt)}",
            flush=True,
        )

    write_rows(
        args.output_dir / "per_micrograph_metrics.csv",
        per_rows,
        fieldnames=["micrograph_name", "num_gt", "num_predictions", "tp", "fp", "fn", "precision", "recall", "f1"],
    )
    summary = summarize(per_rows)
    summary["operating_point"] = str(args.operating_point)
    summary["candidate_source"] = str(op["candidate_source"])
    (args.output_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_all_star(args.output_dir / "all_predictions.star", prediction_rows)
    if feature_rows:
        pd.concat(feature_rows, ignore_index=True).to_csv(args.output_dir / "all_candidate_features.csv", index=False)
    print("Multigraph heatmap post-filter summary")
    print(json.dumps(summary, indent=2))
    print(f"outputs: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
