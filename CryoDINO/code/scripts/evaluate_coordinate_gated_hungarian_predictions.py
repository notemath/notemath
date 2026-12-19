#!/usr/bin/env python3
"""Evaluate predicted centers with threshold-gated Hungarian matching.

Unlike the historical evaluator, this implementation treats pairs farther than
the matching radius as unavailable *before* assignment.  Dummy assignments
represent unmatched predictions and GT centers, so the assignment first
maximizes valid one-to-one matches and then minimizes their center distance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_v71_with_cryofsl_coord_protocol import (  # noqa: E402
    dataset_radius,
    image_index,
    load_gt_scaled,
    load_prediction_groups,
    metrics,
    query_stems,
    write_csv,
)


def gated_hungarian_matches(
    pred: np.ndarray, gt: np.ndarray, radius: float,
) -> tuple[int, int, int, np.ndarray]:
    """Match only in-radius pairs, maximizing TP count before distance.

    A direct Hungarian solve on the full distance matrix followed by a radius
    cutoff can discard feasible matches in dense micrographs.  Here, each side
    gets dummy unmatched nodes.  One valid edge always costs less than leaving
    its prediction and GT separately unmatched; an invalid edge costs more.
    """
    n_pred, n_gt = len(pred), len(gt)
    if n_pred == 0 or n_gt == 0:
        return 0, n_pred, n_gt, np.empty(0, dtype=np.float64)

    distances = np.linalg.norm(pred[:, None, :] - gt[None, :, :], axis=2)
    unmatched_cost = float(radius) + 1.0
    invalid_cost = 3.0 * unmatched_cost

    # Rows: real predictions then dummy rows for GT. Columns: real GT then
    # dummy columns for predictions. This square assignment permits either
    # side to remain unmatched without consuming a real counterpart.
    cost = np.zeros((n_pred + n_gt, n_gt + n_pred), dtype=np.float64)
    cost[:n_pred, :n_gt] = invalid_cost
    valid = distances <= float(radius)
    cost[:n_pred, :n_gt][valid] = distances[valid]
    cost[:n_pred, n_gt:] = unmatched_cost
    cost[n_pred:, :n_gt] = unmatched_cost

    rows, cols = linear_sum_assignment(cost)
    real_pairs = (rows < n_pred) & (cols < n_gt)
    real_rows = rows[real_pairs]
    real_cols = cols[real_pairs]
    accepted = valid[real_rows, real_cols]
    matched_distances = distances[real_rows[accepted], real_cols[accepted]]
    tp = int(len(matched_distances))
    return tp, n_pred - tp, n_gt - tp, matched_distances


def gated_hungarian_match(pred: np.ndarray, gt: np.ndarray, radius: float) -> tuple[int, int, int]:
    """Backwards-compatible count-only wrapper around the gated assignment."""
    tp, fp, fn, _distances = gated_hungarian_matches(pred, gt, radius)
    return tp, fp, fn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--prediction-csv", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method-label", required=True)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Match distance as a fraction of the annotated particle diameter.",
    )
    parser.add_argument("--target-size", type=int, default=1024)
    parser.add_argument("--empiar-root", type=Path, default=Path("/root/EMPIAR"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.0 < float(args.alpha) <= 1.0:
        raise ValueError("--alpha must be in (0, 1].")
    if not args.prediction_csv.is_file():
        raise FileNotFoundError(f"Missing prediction CSV: {args.prediction_csv}")

    query_path = args.split_dir / "query_micrographs.txt"
    query = query_stems(query_path)
    dataset_root = args.empiar_root / args.dataset_id
    coordinate_dir = dataset_root / "ground_truth" / "particle_coordinates"
    images = image_index(dataset_root / "micrographs")
    nominal_radius = dataset_radius(coordinate_dir, images, args.target_size)
    radius = 2.0 * float(args.alpha) * nominal_radius
    predictions = load_prediction_groups(args.prediction_csv)
    unexpected = sorted(set(predictions) - set(query))
    if unexpected:
        raise ValueError(f"Predictions outside query split: {unexpected[:5]}")

    rows: list[dict[str, object]] = []
    all_center_errors: list[np.ndarray] = []
    for stem in query:
        coordinate_path = coordinate_dir / f"{stem}.csv"
        micrograph_path = images.get(stem)
        if not coordinate_path.is_file() or micrograph_path is None:
            raise FileNotFoundError(f"Missing GT or micrograph for {args.dataset_id}/{stem}")
        gt, _, scales = load_gt_scaled(coordinate_path, micrograph_path, args.target_size)
        pred = np.asarray(predictions.get(stem, []), dtype=np.float32).reshape(-1, 2)
        if len(pred):
            pred[:, 0] *= scales[0]
            pred[:, 1] *= scales[1]
        tp, fp, fn, center_errors = gated_hungarian_matches(pred, gt, radius)
        if len(center_errors):
            all_center_errors.append(center_errors)
        rows.append(
            {
                "dataset_id": args.dataset_id,
                "seed": args.seed,
                "micrograph_name": stem,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "pred_count": len(pred),
                "gt_count": len(gt),
                **metrics(tp, fp, fn),
                "method": args.method_label,
                "alpha": float(args.alpha),
                "nominal_particle_radius_1024": float(nominal_radius),
                "matching_radius_1024": float(radius),
                "mean_center_error_1024": float(np.mean(center_errors)) if len(center_errors) else None,
                "median_center_error_1024": float(np.median(center_errors)) if len(center_errors) else None,
            }
        )

    tp = int(sum(int(row["tp"]) for row in rows))
    fp = int(sum(int(row["fp"]) for row in rows))
    fn = int(sum(int(row["fn"]) for row in rows))
    micro = metrics(tp, fp, fn)
    pooled_center_errors = (
        np.concatenate(all_center_errors) if all_center_errors else np.empty(0, dtype=np.float64)
    )
    summary = {
        "dataset_id": args.dataset_id,
        "seed": args.seed,
        "method": args.method_label,
        "prediction_csv": str(args.prediction_csv),
        "query_split": str(query_path),
        "evaluation_name": "shared_1024_gated_hungarian_coordinate_protocol",
        "matching_algorithm": "threshold_gated_hungarian_max_cardinality_then_min_distance",
        "alpha": float(args.alpha),
        "nominal_particle_radius_1024": float(nominal_radius),
        "matching_radius_1024": float(radius),
        "coordinate_matching": "Gated Hungarian one-to-one; match distance <= alpha * annotated particle diameter",
        "coord_iou": "TP / (TP + FP + FN)",
        "num_micrographs": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "pred_count": int(sum(int(row["pred_count"]) for row in rows)),
        "gt_count": int(sum(int(row["gt_count"]) for row in rows)),
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "micro_f1": micro["f1"],
        "micro_coord_iou": micro["coord_iou"],
        "macro_precision": float(np.mean([float(row["precision"]) for row in rows])),
        "macro_recall": float(np.mean([float(row["recall"]) for row in rows])),
        "macro_f1": float(np.mean([float(row["f1"]) for row in rows])),
        "macro_coord_iou": float(np.mean([float(row["coord_iou"]) for row in rows])),
        "mean_center_error_1024": float(np.mean(pooled_center_errors)) if len(pooled_center_errors) else None,
        "median_center_error_1024": float(np.median(pooled_center_errors)) if len(pooled_center_errors) else None,
        "p90_center_error_1024": float(np.percentile(pooled_center_errors, 90)) if len(pooled_center_errors) else None,
        "median_center_error_fraction_of_diameter": (
            float(np.median(pooled_center_errors)) / (2.0 * float(nominal_radius))
            if len(pooled_center_errors) else None
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_micrograph_metrics.csv", rows)
    (args.output_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"{args.dataset_id}: macro P/R/F1/Coord-IoU="
        f"{summary['macro_precision']:.4f}/{summary['macro_recall']:.4f}/"
        f"{summary['macro_f1']:.4f}/{summary['macro_coord_iou']:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
