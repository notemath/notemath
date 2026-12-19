#!/usr/bin/env python3
"""Evaluate v71 coordinates with CryoFSL's coordinate-matching protocol.

CryoFSL predicts a segmentation mask and converts that mask to centers. v71
already predicts centers, so it enters the shared evaluator at the predicted
center stage. Both methods are then evaluated in the 1024 x 1024 coordinate
space with the same dataset radius and Hungarian one-to-one assignment.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


DATASET_IDS = ("10028", "10081", "10017", "10345", "10093", "11056")
IMAGE_SUFFIXES = (".mrc", ".mrcs", ".png", ".jpg", ".jpeg", ".tif", ".tiff")
EPSILON = 1e-7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-ids", nargs="+", default=list(DATASET_IDS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[71, 72])
    parser.add_argument("--target-size", type=int, default=1024)
    parser.add_argument(
        "--match-radius-multiplier",
        type=float,
        default=1.0,
        help=(
            "Shared matching radius as a multiplier of the dataset median particle radius. "
            "1.0 is alpha=0.5 of particle diameter; 0.5 is alpha=0.25."
        ),
    )
    parser.add_argument(
        "--matching-mode",
        choices=["post_assignment_gate", "gated"],
        default="post_assignment_gate",
        help=(
            "post_assignment_gate reproduces legacy full-distance Hungarian then filtering; "
            "gated maximizes legal one-to-one pairs after the distance gate, then minimizes distance."
        ),
    )
    parser.add_argument("--empiar-root", type=Path, default=Path("/root/EMPIAR"))
    parser.add_argument(
        "--v71-root",
        type=Path,
        default=Path("outputs/v71_final_fresh_retrain_raw"),
    )
    parser.add_argument(
        "--cryofsl-coordinate-root",
        type=Path,
        default=Path(
            "/root/CryoSPARC/CryoFSL/author_code/repro_results/"
            "cryofsl_5shot_seed2026_e4000_paper_strict_b2_nondet/"
            "coordinate_matching_thr050_author_match1_no11056_all_images"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("OUT/v71_cryofsl_coord_hungarian_comparison_20260715"),
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def cryofsl_source_protocol(coordinate_root: Path, dataset_id: str) -> tuple[float, str] | None:
    """Read the matching configuration used to score cached CryoFSL counts."""
    summary_path = coordinate_root / f"{dataset_id}_summary.csv"
    if not summary_path.is_file():
        return None
    rows = read_csv(summary_path)
    if len(rows) != 1 or "matching_radius" not in rows[0]:
        raise ValueError(f"Invalid CryoFSL coordinate summary: {summary_path}")
    matching_mode = rows[0].get("matching_mode", "post_assignment_gate")
    return float(rows[0]["matching_radius"]), matching_mode


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_stem(value: str) -> str:
    """Strip only a known image suffix; preserve dots inside micrograph names."""
    name = Path(value).name
    lowered = name.lower()
    for suffix in IMAGE_SUFFIXES:
        if lowered.endswith(suffix):
            return name[: -len(suffix)]
    return name


def image_index(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing micrograph directory: {directory}")
    result: dict[str, Path] = {}
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            result.setdefault(path.stem, path)
    return result


def image_size(path: Path) -> tuple[int, int]:
    if path.suffix.lower() in {".mrc", ".mrcs"}:
        import mrcfile

        with mrcfile.open(path, permissive=True, header_only=True) as handle:
            return int(handle.header.nx), int(handle.header.ny)
    from PIL import Image

    with Image.open(path) as image:
        return int(image.width), int(image.height)


def query_stems(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing query split: {path}")
    stems = [normalize_stem(line.strip()) for line in path.read_text().splitlines() if line.strip()]
    if len(stems) != len(set(stems)):
        raise ValueError(f"Duplicate query micrographs in {path}")
    return stems


def load_prediction_groups(path: Path) -> dict[str, list[tuple[float, float]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing v71 predictions: {path}")
    groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in read_csv(path):
        groups[normalize_stem(row["micrograph_name"])].append((float(row["x"]), float(row["y"])))
    return groups


def load_gt_scaled(
    coordinate_path: Path,
    micrograph_path: Path,
    target_size: int,
) -> tuple[np.ndarray, list[float], tuple[float, float]]:
    width, height = image_size(micrograph_path)
    scale_x = target_size / width
    scale_y = target_size / height
    centers: list[tuple[float, float]] = []
    radii: list[float] = []
    for row in read_csv(coordinate_path):
        centers.append(
            (
                float(row["X-Coordinate"]) * scale_x,
                float(row["Y-Coordinate"]) * scale_y,
            )
        )
        radii.append(0.5 * float(row["Diameter"]) * (scale_x + scale_y) / 2.0)
    return np.asarray(centers, dtype=np.float32).reshape(-1, 2), radii, (scale_x, scale_y)


def dataset_radius(
    coordinate_dir: Path,
    images: dict[str, Path],
    target_size: int,
) -> float:
    radii: list[float] = []
    for coordinate_path in sorted(coordinate_dir.glob("*.csv")):
        micrograph_path = images.get(coordinate_path.stem)
        if micrograph_path is None:
            continue
        _, image_radii, _ = load_gt_scaled(coordinate_path, micrograph_path, target_size)
        radii.extend(image_radii)
    if not radii:
        raise RuntimeError(f"Could not derive particle radius from {coordinate_dir}")
    return float(np.median(np.asarray(radii, dtype=np.float64)))


def match_hungarian(
    pred: np.ndarray, gt: np.ndarray, radius: float, matching_mode: str
) -> tuple[int, int, int]:
    if len(pred) == 0 or len(gt) == 0:
        return 0, len(pred), len(gt)
    distances = np.linalg.norm(pred[:, None, :] - gt[None, :, :], axis=2)
    if matching_mode == "post_assignment_gate":
        pred_indices, gt_indices = linear_sum_assignment(distances)
        matched = distances[pred_indices, gt_indices] <= radius
        tp = int(matched.sum())
    elif matching_mode == "gated":
        # Private dummy columns make unmatched predictions possible. Their
        # cost dominates every possible legal-distance rearrangement, so the
        # assignment maximizes legal matches first and minimizes distance next.
        unmatched_cost = max(
            1.0,
            (min(len(pred), len(gt)) + 1) * float(radius) + 1.0,
        )
        invalid_cost = unmatched_cost * 2.0
        costs = np.full(
            (len(pred), len(gt) + len(pred)), unmatched_cost, dtype=np.float64
        )
        costs[:, : len(gt)] = np.where(distances <= radius, distances, invalid_cost)
        pred_indices, assigned_indices = linear_sum_assignment(costs)
        matched = (assigned_indices < len(gt)) & (
            distances[pred_indices, assigned_indices.clip(max=len(gt) - 1)] <= radius
        )
        tp = int(matched.sum())
    else:
        raise ValueError(f"Unknown matching mode: {matching_mode}")
    return tp, int(len(pred) - tp), int(len(gt) - tp)


def metrics(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = (tp + EPSILON) / (tp + fp + EPSILON)
    recall = (tp + EPSILON) / (tp + fn + EPSILON)
    f1 = 2 * precision * recall / (precision + recall + EPSILON)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "coord_iou": (tp + EPSILON) / (tp + fp + fn + EPSILON),
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = int(sum(int(row["tp"]) for row in rows))
    fp = int(sum(int(row["fp"]) for row in rows))
    fn = int(sum(int(row["fn"]) for row in rows))
    micro = metrics(tp, fp, fn)
    return {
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
    }


def evaluate_v71(
    dataset_id: str,
    seed: int,
    query: list[str],
    prediction_path: Path,
    coordinate_dir: Path,
    images: dict[str, Path],
    particle_radius: float,
    matching_radius: float,
    matching_mode: str,
    target_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    predictions = load_prediction_groups(prediction_path)
    unexpected = sorted(set(predictions) - set(query))
    if unexpected:
        raise ValueError(f"v71 contains predictions outside the query split: {unexpected[:5]}")
    rows: list[dict[str, Any]] = []
    for stem in query:
        coordinate_path = coordinate_dir / f"{stem}.csv"
        micrograph_path = images.get(stem)
        if not coordinate_path.is_file() or micrograph_path is None:
            raise FileNotFoundError(f"Missing GT or micrograph for {dataset_id}/{stem}")
        gt, _, scales = load_gt_scaled(coordinate_path, micrograph_path, target_size)
        pred_original = np.asarray(predictions.get(stem, []), dtype=np.float32).reshape(-1, 2)
        pred = pred_original.copy()
        if len(pred):
            pred[:, 0] *= scales[0]
            pred[:, 1] *= scales[1]
        tp, fp, fn = match_hungarian(pred, gt, matching_radius, matching_mode)
        row_metrics = metrics(tp, fp, fn)
        rows.append(
            {
                "dataset_id": dataset_id,
                "seed": seed,
                "micrograph_name": stem,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "pred_count": len(pred),
                "gt_count": len(gt),
                **row_metrics,
            }
        )
    summary = {
        "dataset_id": dataset_id,
        "seed": seed,
        "method": "v71_direct_centers",
        "particle_radius_1024": particle_radius,
        "matching_radius_1024": matching_radius,
        "matching_mode": matching_mode,
        **aggregate(rows),
    }
    return summary, rows


def subset_cryofsl(
    dataset_id: str,
    seed: int,
    query: list[str],
    per_image_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source = {normalize_stem(row["filename"]): row for row in read_csv(per_image_path)}
    missing = sorted(set(query) - set(source))
    if missing:
        raise ValueError(f"CryoFSL per-image results miss query images: {missing[:5]}")
    rows: list[dict[str, Any]] = []
    for stem in query:
        source_row = source[stem]
        tp, fp, fn = (int(source_row[key]) for key in ("tp", "fp", "fn"))
        row_metrics = metrics(tp, fp, fn)
        rows.append(
            {
                "dataset_id": dataset_id,
                "seed": seed,
                "micrograph_name": stem,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "pred_count": int(source_row["pred_count"]),
                "gt_count": int(source_row["gt_count"]),
                **row_metrics,
            }
        )
    summary = {
        "dataset_id": dataset_id,
        "seed": seed,
        "method": "cryofsl_mask_to_centers_author_thr0.5",
        **aggregate(rows),
    }
    return summary, rows


def mean_std(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    result: dict[str, Any] = {"num_seeds": len(rows)}
    for metric_name in (
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "micro_coord_iou",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "macro_coord_iou",
    ):
        values = np.asarray([float(row[metric_name]) for row in rows], dtype=np.float64)
        result[f"{prefix}_{metric_name}_mean"] = float(values.mean())
        result[f"{prefix}_{metric_name}_std"] = float(values.std())
    return result


def markdown_table(rows: list[dict[str, Any]]) -> str:
    columns = [
        "dataset_id",
        "v71_micro_precision_mean",
        "v71_micro_recall_mean",
        "v71_micro_f1_mean",
        "v71_micro_coord_iou_mean",
        "cryofsl_micro_precision_mean",
        "cryofsl_micro_recall_mean",
        "cryofsl_micro_f1_mean",
        "cryofsl_micro_coord_iou_mean",
        "delta_micro_f1_v71_minus_cryofsl",
    ]
    labels = ["Dataset", "v71 P", "v71 R", "v71 F1", "v71 Coord-IoU", "CryoFSL P", "CryoFSL R", "CryoFSL F1", "CryoFSL Coord-IoU", "Delta F1"]
    lines = ["| " + " | ".join(labels) + " |", "| " + " | ".join(["---"] * len(labels)) + " |"]
    for row in rows:
        values: list[str] = []
        for key in columns:
            value = row.get(key)
            values.append("N/A" if value in (None, "") else (str(value) if key == "dataset_id" else f"{float(value):.4f}"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def average_metrics(rows: list[dict[str, Any]], prefix: str) -> dict[str, float]:
    return {
        metric_name: float(
            np.mean([float(row[f"{prefix}_micro_{metric_name}_mean"]) for row in rows])
        )
        for metric_name in ("precision", "recall", "f1", "coord_iou")
    }


def save_comparison_figure(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib.pyplot as plt

    common = [row for row in rows if row.get("cryofsl_micro_f1_mean") is not None]
    labels = [str(row["dataset_id"]) for row in common]
    x = np.arange(len(labels), dtype=np.float32)
    width = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    for axis, metric_name, title in zip(
        axes,
        ("precision", "recall", "f1"),
        ("Precision", "Recall", "F1"),
        strict=True,
    ):
        v71_values = [float(row[f"v71_micro_{metric_name}_mean"]) for row in common]
        cryofsl_values = [float(row[f"cryofsl_micro_{metric_name}_mean"]) for row in common]
        axis.bar(x - width / 2, v71_values, width, label="v71", color="#2C6E9F")
        axis.bar(x + width / 2, cryofsl_values, width, label="CryoFSL", color="#D67A3C")
        axis.set_title(title, fontsize=11)
        axis.set_xticks(x, labels, rotation=35, ha="right")
        axis.set_ylim(0.0, 1.02)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.8)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Micro-averaged score")
    axes[-1].legend(frameon=False, loc="lower left")
    fig.suptitle("CryoFSL Coordinate Protocol: v71 vs CryoFSL", fontsize=13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_evaluation_report(
    comparisons: list[dict[str, Any]],
    v71_summaries: list[dict[str, Any]],
    summary_payload: dict[str, Any],
    path: Path,
) -> None:
    lines = [
        "# v71 vs CryoFSL Coordinate Evaluation",
        "",
        "## Protocol",
        "",
        "- Both methods are evaluated in a 1024 x 1024 coordinate system.",
        (
            "- Matching uses Hungarian one-to-one assignment with radius "
            f"`{summary_payload['matching_radius_multiplier']:.2f} x` the dataset median particle radius "
            f"and mode `{summary_payload['matching_mode']}`."
        ),
        "- v71 enters at the final-center stage because it does not predict a segmentation mask.",
        "- CryoFSL uses its threshold-0.5 mask, author center extraction, and the same matcher.",
        "- CryoFSL results are restricted to each v71 seed's exact query micrograph list.",
        "- The available CryoFSL checkpoint uses a different five-shot support split, so this is evaluator-aligned but not fully support-aligned.",
        "",
        "## Micro Metrics",
        "",
        "| Dataset | v71 P | v71 R | v71 F1 | v71 Coord-IoU | CryoFSL P | CryoFSL R | CryoFSL F1 | CryoFSL Coord-IoU | F1 delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in comparisons:
        def value(key: str) -> str:
            item = row.get(key)
            return "N/A" if item in (None, "") else f"{float(item):.4f}"

        lines.append(
            "| {dataset} | {vp} | {vr} | {vf} | {vi} | {cp} | {cr} | {cf} | {ci} | {delta} |".format(
                dataset=row["dataset_id"],
                vp=value("v71_micro_precision_mean"),
                vr=value("v71_micro_recall_mean"),
                vf=value("v71_micro_f1_mean"),
                vi=value("v71_micro_coord_iou_mean"),
                cp=value("cryofsl_micro_precision_mean"),
                cr=value("cryofsl_micro_recall_mean"),
                cf=value("cryofsl_micro_f1_mean"),
                ci=value("cryofsl_micro_coord_iou_mean"),
                delta=value("delta_micro_f1_v71_minus_cryofsl"),
            )
        )
    v71_common = summary_payload["v71_common_datasets_unweighted_mean"]
    cryofsl_common = summary_payload["cryofsl_common_datasets_unweighted_mean"]
    lines.extend(
        [
            "",
            "## Common-Dataset Average",
            "",
            f"- v71: P={v71_common['precision']:.4f}, R={v71_common['recall']:.4f}, F1={v71_common['f1']:.4f}, Coord-IoU={v71_common['coord_iou']:.4f}.",
            f"- CryoFSL: P={cryofsl_common['precision']:.4f}, R={cryofsl_common['recall']:.4f}, F1={cryofsl_common['f1']:.4f}, Coord-IoU={cryofsl_common['coord_iou']:.4f}.",
            f"- F1 difference: {v71_common['f1'] - cryofsl_common['f1']:+.4f}.",
            "",
            "## Evaluator Effect on v71",
            "",
            "| Dataset | Previous greedy F1 | CryoFSL-Hungarian F1 | Delta |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for dataset_id in DATASET_IDS:
        dataset_rows = [row for row in v71_summaries if row["dataset_id"] == dataset_id]
        if not dataset_rows:
            continue
        old = float(np.mean([float(row["legacy_greedy_f1"]) for row in dataset_rows]))
        new = float(np.mean([float(row["micro_f1"]) for row in dataset_rows]))
        lines.append(f"| {dataset_id} | {old:.4f} | {new:.4f} | {new - old:+.4f} |")
    lines.extend(
        [
            "",
            "The score decrease above is caused by changing the evaluator, not by rerunning or modifying v71 predictions.",
            "",
            "11056 has no local CryoFSL coordinate checkpoint/result in the fixed comparison source and is therefore reported as N/A.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    v71_summaries: list[dict[str, Any]] = []
    cryofsl_summaries: list[dict[str, Any]] = []
    protocol_rows: list[dict[str, Any]] = []

    for dataset_id in args.dataset_ids:
        dataset_root = args.empiar_root / dataset_id
        coordinate_dir = dataset_root / "ground_truth" / "particle_coordinates"
        images = image_index(dataset_root / "micrographs")
        particle_radius = dataset_radius(coordinate_dir, images, args.target_size)
        matching_radius = particle_radius * args.match_radius_multiplier
        cryofsl_path = args.cryofsl_coordinate_root / f"{dataset_id}_per_image.csv"
        source_protocol = cryofsl_source_protocol(
            args.cryofsl_coordinate_root, dataset_id
        )
        if source_protocol is not None:
            source_matching_radius, source_matching_mode = source_protocol
            if not np.isclose(source_matching_radius, matching_radius, rtol=0.0, atol=1e-6):
                raise ValueError(
                    f"CryoFSL cache for {dataset_id} was scored with matching radius "
                    f"{source_matching_radius:.6f}, but this comparison requests "
                    f"{matching_radius:.6f}. Regenerate or select the matching-radius-consistent cache."
                )
            if source_matching_mode != args.matching_mode:
                raise ValueError(
                    f"CryoFSL cache for {dataset_id} used matching mode {source_matching_mode!r}, "
                    f"but this comparison requests {args.matching_mode!r}."
                )

        for seed in args.seeds:
            split_dir = args.v71_root / "splits" / f"EMPIAR-{dataset_id}-raw" / f"seed_{seed}"
            query = query_stems(split_dir / "query_micrographs.txt")
            prediction_path = (
                args.v71_root / "runs" / dataset_id / f"seed_{seed}" / "v71" / "all_predictions.csv"
            )
            old_summary_path = prediction_path.parent / "summary_metrics.json"
            v71_summary, v71_per_image = evaluate_v71(
                dataset_id,
                seed,
                query,
                prediction_path,
                coordinate_dir,
                images,
                particle_radius,
                matching_radius,
                args.matching_mode,
                args.target_size,
            )
            if old_summary_path.is_file():
                old = json.loads(old_summary_path.read_text())
                v71_summary.update(
                    {
                        "legacy_greedy_precision": old.get("precision"),
                        "legacy_greedy_recall": old.get("recall"),
                        "legacy_greedy_f1": old.get("f1"),
                        "hungarian_minus_greedy_f1": float(v71_summary["micro_f1"]) - float(old.get("f1", 0.0)),
                    }
                )
            v71_summaries.append(v71_summary)
            write_csv(
                args.output_dir / "per_image" / f"v71_{dataset_id}_seed_{seed}.csv",
                v71_per_image,
            )

            cryofsl_available = cryofsl_path.is_file()
            if cryofsl_available:
                cryofsl_summary, cryofsl_per_image = subset_cryofsl(
                    dataset_id,
                    seed,
                    query,
                    cryofsl_path,
                )
                cryofsl_summary["particle_radius_1024"] = particle_radius
                cryofsl_summary["matching_radius_1024"] = matching_radius
                cryofsl_summary["matching_mode"] = args.matching_mode
                cryofsl_summaries.append(cryofsl_summary)
                write_csv(
                    args.output_dir / "per_image" / f"cryofsl_{dataset_id}_seed_{seed}.csv",
                    cryofsl_per_image,
                )
            protocol_rows.append(
                {
                    "dataset_id": dataset_id,
                    "seed": seed,
                    "query_micrographs": len(query),
                    "target_size": args.target_size,
                    "matching_radius_1024": matching_radius,
                    "matching_mode": args.matching_mode,
                    "query_set_aligned": cryofsl_available,
                    "evaluator_aligned": cryofsl_available,
                    "support_split_aligned": False,
                    "cryofsl_coordinate_result_available": cryofsl_available,
                }
            )
            print(
                f"{dataset_id} seed {seed}: v71 Hungarian "
                f"P={v71_summary['micro_precision']:.4f} "
                f"R={v71_summary['micro_recall']:.4f} "
                f"F1={v71_summary['micro_f1']:.4f}",
                flush=True,
            )

    write_csv(args.output_dir / "v71_hungarian_per_seed.csv", v71_summaries)
    write_csv(args.output_dir / "cryofsl_same_query_per_seed.csv", cryofsl_summaries)
    write_csv(args.output_dir / "protocol_alignment_by_seed.csv", protocol_rows)

    comparisons: list[dict[str, Any]] = []
    for dataset_id in args.dataset_ids:
        v71_rows = [row for row in v71_summaries if row["dataset_id"] == dataset_id]
        cryofsl_rows = [row for row in cryofsl_summaries if row["dataset_id"] == dataset_id]
        row: dict[str, Any] = {"dataset_id": dataset_id, **mean_std(v71_rows, "v71")}
        if cryofsl_rows:
            row.update(mean_std(cryofsl_rows, "cryofsl"))
            for metric_name in ("micro_precision", "micro_recall", "micro_f1", "micro_coord_iou"):
                row[f"delta_{metric_name}_v71_minus_cryofsl"] = (
                    float(row[f"v71_{metric_name}_mean"])
                    - float(row[f"cryofsl_{metric_name}_mean"])
                )
        else:
            row["comparison_note"] = "No local CryoFSL coordinate result/checkpoint for this dataset"
        comparisons.append(row)

    write_csv(args.output_dir / "v71_vs_cryofsl_coord_comparison.csv", comparisons)
    (args.output_dir / "v71_vs_cryofsl_coord_comparison.md").write_text(
        markdown_table(comparisons), encoding="utf-8"
    )
    compact_rows: list[dict[str, Any]] = []
    for row in comparisons:
        compact_rows.append(
            {
                "dataset_id": row["dataset_id"],
                "v71_precision": row.get("v71_micro_precision_mean"),
                "v71_recall": row.get("v71_micro_recall_mean"),
                "v71_f1": row.get("v71_micro_f1_mean"),
                "v71_coord_iou": row.get("v71_micro_coord_iou_mean"),
                "cryofsl_precision": row.get("cryofsl_micro_precision_mean"),
                "cryofsl_recall": row.get("cryofsl_micro_recall_mean"),
                "cryofsl_f1": row.get("cryofsl_micro_f1_mean"),
                "cryofsl_coord_iou": row.get("cryofsl_micro_coord_iou_mean"),
                "f1_delta_v71_minus_cryofsl": row.get("delta_micro_f1_v71_minus_cryofsl"),
                "note": row.get("comparison_note", ""),
            }
        )
    common_rows = [row for row in comparisons if row.get("cryofsl_micro_f1_mean") is not None]
    summary_payload = {
        "common_dataset_ids": [row["dataset_id"] for row in common_rows],
        "v71_common_datasets_unweighted_mean": average_metrics(common_rows, "v71"),
        "cryofsl_common_datasets_unweighted_mean": average_metrics(common_rows, "cryofsl"),
        "v71_all_requested_datasets_unweighted_mean": average_metrics(comparisons, "v71"),
        "matching_radius_multiplier": args.match_radius_multiplier,
        "matching_mode": args.matching_mode,
        "comparison_scope": "Two completed v71 seeds (71, 72); identical query subsets per seed and matching-radius-consistent Hungarian coordinate evaluator",
        "support_split_warning": "CryoFSL uses its stored seed-2026 five-shot checkpoint, not the v71 seed-71/72 support micrographs",
    }
    common_count = len(common_rows)
    compact_rows.append(
        {
            "dataset_id": f"Average_common{common_count}",
            "v71_precision": summary_payload["v71_common_datasets_unweighted_mean"]["precision"],
            "v71_recall": summary_payload["v71_common_datasets_unweighted_mean"]["recall"],
            "v71_f1": summary_payload["v71_common_datasets_unweighted_mean"]["f1"],
            "v71_coord_iou": summary_payload["v71_common_datasets_unweighted_mean"]["coord_iou"],
            "cryofsl_precision": summary_payload["cryofsl_common_datasets_unweighted_mean"]["precision"],
            "cryofsl_recall": summary_payload["cryofsl_common_datasets_unweighted_mean"]["recall"],
            "cryofsl_f1": summary_payload["cryofsl_common_datasets_unweighted_mean"]["f1"],
            "cryofsl_coord_iou": summary_payload["cryofsl_common_datasets_unweighted_mean"]["coord_iou"],
            "f1_delta_v71_minus_cryofsl": (
                summary_payload["v71_common_datasets_unweighted_mean"]["f1"]
                - summary_payload["cryofsl_common_datasets_unweighted_mean"]["f1"]
            ),
            "note": f"Unweighted mean over {common_count} datasets with local CryoFSL coordinate results",
        }
    )
    write_csv(args.output_dir / "comparison_compact.csv", compact_rows)
    (args.output_dir / "comparison_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    save_comparison_figure(
        comparisons,
        args.output_dir / "v71_vs_cryofsl_coord_metrics.png",
    )
    save_evaluation_report(
        comparisons,
        v71_summaries,
        summary_payload,
        args.output_dir / "evaluation_report.md",
    )
    protocol = {
        "evaluation_name": "CryoFSL coordinate protocol adapted to v71 direct-center output",
        "target_size": args.target_size,
        "coordinate_matching": (
            "Hungarian one-to-one assignment; match if distance <= "
            f"{args.match_radius_multiplier:.6g} x dataset median particle radius; "
            f"mode={args.matching_mode}"
        ),
        "coord_iou": "TP / (TP + FP + FN)",
        "v71_entry_point": "final predicted centers; no synthetic mask and no mask-to-center postprocessing",
        "cryofsl_entry_point": "sigmoid mask threshold 0.5, author mask-to-center postprocessing, then matching",
        "query_alignment": "CryoFSL per-image results are restricted to each v71 seed's exact query list",
        "support_alignment": (
            "Not aligned: v71 uses seed 71/72 five-GT support splits; the available CryoFSL checkpoint "
            "uses its stored seed-2026 five-shot split. This is evaluator-aligned, not a fully support-aligned retraining comparison."
        ),
        "cryofsl_source": str(args.cryofsl_coordinate_root),
        "v71_source": str(args.v71_root),
        "datasets_without_local_cryofsl_coordinate_result": [
            dataset_id
            for dataset_id in args.dataset_ids
            if not (args.cryofsl_coordinate_root / f"{dataset_id}_per_image.csv").is_file()
        ],
    }
    (args.output_dir / "protocol_report.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output_dir / "v71_vs_cryofsl_coord_comparison.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
