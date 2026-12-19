#!/usr/bin/env python3
"""Evaluate one coordinate CSV in the shared 1024-space Hungarian protocol."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_v71_with_cryofsl_coord_protocol import (  # noqa: E402
    dataset_radius,
    evaluate_v71,
    image_index,
    query_stems,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--prediction-csv", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method-label", required=True)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Match distance as a fraction of the annotated particle diameter."
        " alpha=0.5 equals one annotated particle radius.",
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
    # dataset_radius is D / 2, therefore alpha * D = 2 * alpha * radius.
    radius = 2.0 * float(args.alpha) * nominal_radius

    summary, rows = evaluate_v71(
        args.dataset_id,
        args.seed,
        query,
        args.prediction_csv,
        coordinate_dir,
        images,
        nominal_radius,
        radius,
        "post_assignment_gate",
        args.target_size,
    )
    summary.update(
        {
            "method": args.method_label,
            "prediction_csv": str(args.prediction_csv),
            "query_split": str(query_path),
            "evaluation_name": "shared_1024_hungarian_coordinate_protocol",
            "alpha": float(args.alpha),
            "nominal_particle_radius_1024": float(nominal_radius),
            "matching_radius_1024": float(radius),
            "coordinate_matching": "Hungarian one-to-one; match distance <= alpha * annotated particle diameter",
            "coord_iou": "TP / (TP + FP + FN)",
        }
    )
    for row in rows:
        row["method"] = args.method_label
        row["alpha"] = float(args.alpha)
        row["nominal_particle_radius_1024"] = float(nominal_radius)
        row["matching_radius_1024"] = float(radius)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_micrograph_metrics.csv", rows)
    (args.output_dir / "summary_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{args.dataset_id}: macro P/R/F1/Coord-IoU="
        f"{summary['macro_precision']:.4f}/{summary['macro_recall']:.4f}/"
        f"{summary['macro_f1']:.4f}/{summary['macro_coord_iou']:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
