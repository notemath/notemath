#!/usr/bin/env python3
"""Run one fair five-support-micrograph Topaz or RELION baseline.

The runner is deliberately independent from the frozen v76 picker.  It uses
the exact v76 support/query split, uses all annotated particles in the five
support micrographs, never reads query annotations during inference, and
exports predictions in the original micrograph coordinate system.  The common
Hungarian evaluator then applies alpha=0.25 to every method.

Topaz follows the architecture and optimisation settings stated in the CryoFSL
paper where specified: ResNet with 32 units, batch normalization, 50 epochs,
learning rate 2e-4, and the GE-binomial objective.  The GE positive prior is
derived only from the five fully labelled support micrographs and is inflated
by a fixed, recorded factor so that Topaz does not silently fall back to PN
when its observed and expected positive fractions are identical.
RELION uses template correlation from support-only class averages.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mrcfile
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import zoom
from sklearn.cluster import MiniBatchKMeans


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("10028", "10081", "10017", "10345", "10093", "11056")
IMAGE_SUFFIXES = (".mrc", ".mrcs", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("topaz", "relion"), required=True)
    parser.add_argument("--dataset-id", choices=DATASETS, required=True)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=None,
        help="Defaults to the frozen v76 split for this dataset.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/external_baselines_v76_5support_raw_alpha025"),
    )
    parser.add_argument("--empiar-root", type=Path, default=Path("/root/EMPIAR"))
    parser.add_argument(
        "--topaz-exe",
        type=Path,
        default=REPO_ROOT / ".venvs/topaz/bin/topaz",
    )
    parser.add_argument("--topaz-device", type=int, default=0)
    parser.add_argument("--topaz-workers", type=int, default=4)
    parser.add_argument("--topaz-threads", type=int, default=4)
    parser.add_argument(
        "--topaz-no-pretrained",
        action="store_true",
        help="Initialize Topaz from random weights instead of a packaged ResNet checkpoint.",
    )
    parser.add_argument("--topaz-epochs", type=int, default=50)
    parser.add_argument("--topaz-epoch-size", type=int, default=1000)
    parser.add_argument("--topaz-batch-size", type=int, default=4)
    parser.add_argument(
        "--topaz-train-radius",
        type=int,
        default=3,
        help="Topaz positive-label radius in training pixels; Topaz's documented default is 3.",
    )
    parser.add_argument(
        "--topaz-method",
        choices=("PN", "GE-KL", "GE-binomial", "PU"),
        default="GE-binomial",
        help="CryoFSL paper-aligned Topaz objective; expected particle density comes from support only.",
    )
    parser.add_argument(
        "--topaz-ge-prior-inflation",
        type=float,
        default=1.10,
        help=(
            "Fixed multiplier applied to the support particle density for GE-KL/GE-binomial. "
            "It must be > 1 so Topaz keeps the requested GE objective instead of falling back to PN."
        ),
    )
    parser.add_argument(
        "--topaz-score-threshold",
        type=float,
        default=-6.0,
        help="Wide Topaz extraction floor. -6 is Topaz's documented default.",
    )
    parser.add_argument(
        "--topaz-threshold-mode",
        choices=("fixed", "support_density"),
        default="support_density",
        help="Use the fixed extraction floor, or derive a score cutoff from support particle density only.",
    )
    parser.add_argument("--relion-exe", default="relion_autopick")
    parser.add_argument("--relion-mpi-exe", default="mpirun")
    parser.add_argument("--relion-autopick-mpi-exe", default="relion_autopick_mpi")
    parser.add_argument(
        "--relion-mpi-ranks",
        type=int,
        default=8,
        help="CPU MPI ranks for RELION template matching; use 1 for the serial binary.",
    )
    parser.add_argument("--relion-templates", type=int, default=16)
    parser.add_argument(
        "--relion-score-floor",
        type=float,
        default=-0.50,
        help=(
            "Permissive, dataset-independent RELION template-correlation floor before "
            "support-only density calibration. This is deliberately a candidate-generation "
            "floor, not the final detection threshold."
        ),
    )
    parser.add_argument(
        "--relion-threshold-mode",
        choices=("fixed", "support_density"),
        default="support_density",
        help="Keep the correlation floor directly, or apply a support-density cutoff to the RELION FOM scores.",
    )
    parser.add_argument("--relion-use-gpu", action="store_true")
    parser.add_argument(
        "--keep-relion-mrc",
        action="store_true",
        help="Keep temporary query MRC files. They can be regenerated from the raw 1024 PNGs.",
    )
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--target-size", type=int, default=1024)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.topaz_method in {"GE-KL", "GE-binomial"} and float(args.topaz_ge_prior_inflation) <= 1.0:
        parser.error("--topaz-ge-prior-inflation must be > 1 for a GE objective.")
    return args


def normalize_stem(value: str) -> str:
    value = Path(value).name
    lower = value.lower()
    for suffix in IMAGE_SUFFIXES:
        if lower.endswith(suffix):
            return value[: -len(suffix)]
    return value


def read_split(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing split file: {path}")
    result = [normalize_stem(line.strip()) for line in path.read_text().splitlines() if line.strip()]
    if not result:
        raise ValueError(f"No micrographs in {path}")
    if len(result) != len(set(result)):
        raise ValueError(f"Duplicate micrograph in {path}")
    return result


def image_index(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing image directory: {directory}")
    result: dict[str, Path] = {}
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            result.setdefault(path.stem, path)
    return result


def image_size(path: Path) -> tuple[int, int]:
    if path.suffix.lower() in {".mrc", ".mrcs"}:
        with mrcfile.open(path, permissive=True, header_only=True) as handle:
            return int(handle.header.nx), int(handle.header.ny)
    with Image.open(path) as image:
        return int(image.width), int(image.height)


def load_gt_scaled(path: Path, scale_x: float, scale_y: float) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing GT coordinates: {path}")
    table = pd.read_csv(path)
    required = {"X-Coordinate", "Y-Coordinate", "Diameter"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing coordinate columns: {sorted(missing)}")
    centers = np.column_stack(
        [
            table["X-Coordinate"].to_numpy(np.float32) * float(scale_x),
            table["Y-Coordinate"].to_numpy(np.float32) * float(scale_y),
        ]
    )
    diameters = table["Diameter"].to_numpy(np.float32) * float((scale_x + scale_y) * 0.5)
    return centers, diameters


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or [])
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def update_progress(root: Path, method: str, dataset: str, stage: str, status: str, **extra: Any) -> None:
    path = root / "progress.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            try:
                state = json.loads(path.read_text()) if path.is_file() else {}
            except json.JSONDecodeError:
                state = {}
            state.setdefault("methods", {}).setdefault(method, {})[dataset] = {
                "stage": stage,
                "status": status,
                "updated_unix": time.time(),
                **extra,
            }
            temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            temp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            temp.replace(path)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def link_or_copy(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        if target.resolve() == source.resolve():
            return
        target.unlink()
    target.symlink_to(source)


def default_split_dir(dataset: str) -> Path:
    return REPO_ROOT / "OUT/v76_final_geometry_rec/splits" / dataset


def prepare_common(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    dataset = args.dataset_id
    split_dir = args.split_dir or default_split_dir(dataset)
    support = read_split(split_dir / "support_micrographs.txt")
    query = read_split(split_dir / "query_micrographs.txt")
    if len(support) != 5:
        raise ValueError(f"Expected exactly five support micrographs, found {len(support)} in {split_dir}")
    if set(support) & set(query):
        raise ValueError("Support/query micrographs overlap")

    dataset_root = args.empiar_root / dataset
    raw_images = image_index(dataset_root / "micrographs")
    raw_1024_dir = dataset_root / "outputs_1024/images"
    if "denois" in str(raw_1024_dir).lower():
        raise ValueError(f"Refusing denoised input directory: {raw_1024_dir}")
    resized_images = image_index(raw_1024_dir)
    coordinate_dir = dataset_root / "ground_truth/particle_coordinates"
    if not coordinate_dir.is_dir():
        raise FileNotFoundError(f"Missing per-micrograph GT directory: {coordinate_dir}")

    selected = support + query
    missing_raw = [stem for stem in selected if stem not in raw_images]
    missing_resized = [stem for stem in selected if stem not in resized_images]
    missing_gt = [stem for stem in selected if not (coordinate_dir / f"{stem}.csv").is_file()]
    if missing_raw or missing_resized or missing_gt:
        raise FileNotFoundError(
            f"{dataset} input mismatch: raw={missing_raw[:3]}, resized={missing_resized[:3]}, gt={missing_gt[:3]}"
        )

    root = args.output_root / dataset / f"seed_{args.seed}"
    common = root / "common"
    common.mkdir(parents=True, exist_ok=True)
    # Topaz 0.3.20's training statistics path only scans .mrc files, even
    # though its image loader also supports PNG.  These are format-only MRC
    # conversions of the same 1024 raw images, not denoised replacements.
    support_dir = common / "topaz_support_mrc"
    support_dir.mkdir(exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    support_targets: list[dict[str, Any]] = []
    all_diameters: list[float] = []

    for stem in selected:
        raw = raw_images[stem]
        resized = resized_images[stem]
        raw_width, raw_height = image_size(raw)
        width, height = image_size(resized)
        if (width, height) != (args.target_size, args.target_size):
            raise ValueError(f"Expected {args.target_size}x{args.target_size}: {resized} is {width}x{height}")
        scale_x = float(width) / float(raw_width)
        scale_y = float(height) / float(raw_height)
        # Query annotations must remain unopened until final evaluation.  The
        # manifest needs their image geometry only; support annotations are
        # the sole source of training boxes, box size, and score calibration.
        if stem in support:
            centers, diameters = load_gt_scaled(coordinate_dir / f"{stem}.csv", scale_x, scale_y)
            gt_count: int | None = int(len(centers))
        else:
            centers = np.empty((0, 2), dtype=np.float32)
            diameters = np.empty((0,), dtype=np.float32)
            gt_count = None
        manifest_rows.append(
            {
                "micrograph_name": stem,
                "raw_image": str(raw),
                "resized_image": str(resized),
                "raw_width": raw_width,
                "raw_height": raw_height,
                "input_width": width,
                "input_height": height,
                "scale_x": scale_x,
                "scale_y": scale_y,
                "split": "support" if stem in support else "query",
                "gt_count": gt_count,
            }
        )
        if stem in support:
            image_to_mrc(resized, support_dir / f"{stem}.mrc")
            for x, y in centers:
                support_targets.append({"image_name": stem, "x_coord": float(x), "y_coord": float(y)})
            all_diameters.extend(float(value) for value in diameters)

    if not support_targets or not all_diameters:
        raise RuntimeError(f"No support particles available for {dataset}")
    # Topaz 0.3.x detects its training coordinate format from the filename
    # suffix and only recognizes .txt/.tab for the tab-separated coord format.
    support_targets_path = common / "topaz_support_targets.txt"
    pd.DataFrame(support_targets).to_csv(support_targets_path, sep="\t", index=False)
    write_csv(common / "image_manifest.csv", manifest_rows)
    (common / "support_micrographs.txt").write_text("\n".join(support) + "\n", encoding="utf-8")
    (common / "query_micrographs.txt").write_text("\n".join(query) + "\n", encoding="utf-8")

    payload = {
        "dataset_id": dataset,
        "seed": int(args.seed),
        "support_count": len(support),
        "query_count": len(query),
        "support_micrographs": support,
        "query_micrographs": query,
        "input": "raw CryoPPP micrographs resized to 1024 without denoising",
        "denoise_applied": False,
        "raw_1024_directory": str(raw_1024_dir),
        "support_particle_count": len(support_targets),
        "mean_particles_per_support_micrograph": float(len(support_targets) / len(support)),
        "median_particle_diameter_1024": float(np.median(np.asarray(all_diameters, dtype=np.float64))),
        "median_particle_radius_1024": float(np.median(np.asarray(all_diameters, dtype=np.float64)) * 0.5),
        "split_dir": str(split_dir),
        "coordinate_dir": str(coordinate_dir),
    }
    write_json(common / "manifest.json", payload)
    return root, payload


def run_command(command: list[str], log_path: Path, env: dict[str, str] | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("COMMAND: " + " ".join(command) + "\n\n")
        handle.flush()
        completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, env=merged, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed ({completed.returncode}): {' '.join(command)}. See {log_path}")


def original_coordinate_predictions(raw_table: pd.DataFrame, manifest: pd.DataFrame) -> list[dict[str, Any]]:
    lookup = {str(row.micrograph_name): row for row in manifest.itertuples(index=False)}
    numeric_lookup: dict[int, Any] = {}
    for stem, item in lookup.items():
        if stem.isdigit():
            numeric_lookup.setdefault(int(stem), item)
    output: list[dict[str, Any]] = []
    for row in raw_table.itertuples(index=False):
        stem = normalize_stem(str(getattr(row, "image_name")))
        item = lookup.get(stem)
        if item is None and stem.isdigit():
            item = numeric_lookup.get(int(stem))
        if item is None:
            raise ValueError(f"Prediction contains unknown micrograph: {stem}")
        score = getattr(row, "score", np.nan)
        output.append(
            {
                "micrograph_name": stem,
                "x": float(getattr(row, "x_coord")) / float(item.scale_x),
                "y": float(getattr(row, "y_coord")) / float(item.scale_y),
                "score": float(score) if np.isfinite(score) else "",
            }
        )
    return output


def run_evaluation(args: argparse.Namespace, root: Path, method: str, prediction_csv: Path) -> None:
    output = root / method / "hungarian_alpha025"
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts/evaluate_coordinate_hungarian_predictions.py"),
        "--dataset-id",
        args.dataset_id,
        "--prediction-csv",
        str(prediction_csv),
        "--split-dir",
        str(args.split_dir or default_split_dir(args.dataset_id)),
        "--output-dir",
        str(output),
        "--method-label",
        f"{method}_five_support_raw",
        "--seed",
        str(args.seed),
        "--alpha",
        str(args.alpha),
        "--target-size",
        str(args.target_size),
        "--empiar-root",
        str(args.empiar_root),
    ]
    run_command(command, root / method / "evaluate.log")


def finalize_topaz_predictions(
    args: argparse.Namespace,
    root: Path,
    method_dir: Path,
    manifest_payload: dict[str, Any],
    raw_predictions: Path,
    *,
    resumed_from_raw_predictions: bool,
    training_meta: dict[str, Any],
) -> None:
    manifest = pd.read_csv(root / "common/image_manifest.csv", dtype={"micrograph_name": str})
    if raw_predictions.is_file() and raw_predictions.stat().st_size > 0:
        table = pd.read_csv(raw_predictions, sep="\t", dtype={"image_name": str})
    else:
        table = pd.DataFrame(columns=["image_name", "x_coord", "y_coord", "score"])
    required = {"image_name", "x_coord", "y_coord"}
    if not required.issubset(table.columns):
        raise ValueError(f"Unexpected Topaz output columns: {list(table.columns)}")
    table, calibration = select_score_candidates(
        table,
        manifest_payload,
        mode=str(args.topaz_threshold_mode),
        candidate_floor=float(args.topaz_score_threshold),
    )
    predictions = original_coordinate_predictions(table, manifest)
    prediction_csv = method_dir / "all_predictions.csv"
    write_csv(prediction_csv, predictions, ["micrograph_name", "x", "y", "score"])
    write_json(method_dir / "support_only_score_calibration.json", calibration)
    shutil.rmtree(method_dir / "temporary_query_mrc", ignore_errors=True)
    write_json(
        method_dir / "config.json",
        {
            "method": "Topaz",
            "paper_aligned": {
                "backbone": "Topaz ResNet8 default variant; paper specifies ResNet but not depth",
                "units": 32,
                "batch_norm": True,
                "epochs": int(args.topaz_epochs),
                "learning_rate": 2e-4,
                "training_objective": str(training_meta["training_objective_effective"]),
                "training_objective_requested": str(training_meta["training_objective_requested"]),
                "training_objective_effective": str(training_meta["training_objective_effective"]),
                "ge_objective_verified": bool(training_meta["ge_objective_verified"]),
                "observed_support_particles_per_micrograph": float(training_meta["observed_support_particles_per_micrograph"]),
                "ge_prior_particles_per_micrograph": float(training_meta["ge_prior_particles_per_micrograph"]),
                "ge_prior_inflation": float(training_meta["ge_prior_inflation"]),
                "ge_slack": training_meta["ge_slack"],
                "train_positive_radius_px": int(args.topaz_train_radius),
                "pretrained_resnet8": not bool(args.topaz_no_pretrained),
            },
            "support_only": True,
            "support_micrographs": manifest_payload["support_micrographs"],
            "query_micrographs": manifest_payload["query_micrographs"],
            "input": "raw 1024 images; no denoising",
            "denoise_applied": False,
            "candidate_extraction_floor": float(args.topaz_score_threshold),
            "threshold_mode": str(args.topaz_threshold_mode),
            "selected_score_cutoff": calibration["selected_score_cutoff"],
            "nms_radius_1024": float(manifest_payload["median_particle_radius_1024"]),
            "query_gt_used": False,
            "resumed_from_completed_raw_predictions": resumed_from_raw_predictions,
        },
    )
    update_progress(args.output_root, "topaz", args.dataset_id, "hungarian_alpha025", "running")
    run_evaluation(args, root, "topaz", prediction_csv)
    update_progress(args.output_root, "topaz", args.dataset_id, "complete", "complete")


def select_score_candidates(
    table: pd.DataFrame,
    manifest_payload: dict[str, Any],
    *,
    mode: str,
    candidate_floor: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    scores = pd.to_numeric(table.get("score"), errors="coerce")
    valid = table.loc[np.isfinite(scores)].copy()
    valid["score"] = scores.loc[valid.index].astype(np.float64)
    calibration: dict[str, Any] = {
        "mode": mode,
        "query_gt_used": False,
        "support_particle_count": int(manifest_payload["support_particle_count"]),
        "support_micrograph_count": int(manifest_payload["support_count"]),
        "support_mean_particles_per_micrograph": float(manifest_payload["mean_particles_per_support_micrograph"]),
        "query_micrograph_count": int(manifest_payload["query_count"]),
        "raw_candidate_count": int(len(valid)),
        "candidate_extraction_floor": candidate_floor,
    }
    if mode == "fixed" or valid.empty:
        selected = valid.loc[valid["score"] >= float(candidate_floor)].copy()
        calibration.update(
            {
                "target_prediction_count": None,
                "selected_score_cutoff": candidate_floor,
                "selected_prediction_count": int(len(selected)),
                "selection_rule": "fixed extraction threshold",
            }
        )
        return selected, calibration

    target = max(1, int(round(float(manifest_payload["mean_particles_per_support_micrograph"]) * int(manifest_payload["query_count"]))))
    ranked = valid.sort_values(["score", "image_name", "x_coord", "y_coord"], ascending=[False, True, True, True], kind="mergesort")
    cutoff = float(ranked.iloc[min(target, len(ranked)) - 1]["score"])
    selected = valid.loc[valid["score"] >= cutoff].copy()
    calibration.update(
        {
            "target_prediction_count": int(target),
            "selected_score_cutoff": cutoff,
            "selected_prediction_count": int(len(selected)),
            "selection_rule": "global score cutoff derived from the five-support mean particle density",
        }
    )
    return selected, calibration


def topaz_training_metadata(args: argparse.Namespace, manifest_payload: dict[str, Any]) -> dict[str, Any]:
    """Build a support-only GE prior and keep enough provenance to audit it."""
    observed = float(manifest_payload["mean_particles_per_support_micrograph"])
    requested = str(args.topaz_method)
    is_ge = requested in {"GE-KL", "GE-binomial"}
    inflation = float(args.topaz_ge_prior_inflation) if is_ge else 1.0
    prior = observed * inflation
    return {
        "training_objective_requested": requested,
        "training_objective_effective": requested,
        "ge_objective_verified": False,
        "observed_support_particles_per_micrograph": observed,
        "ge_prior_particles_per_micrograph": prior,
        "ge_prior_inflation": inflation,
        "ge_slack": 1.0 if requested == "GE-binomial" else (10.0 if requested == "GE-KL" else None),
    }


def topaz_training_config_matches(
    args: argparse.Namespace,
    existing_config: dict[str, Any],
    training_meta: dict[str, Any],
) -> bool:
    paper = existing_config.get("paper_aligned", {})
    requested = str(training_meta["training_objective_requested"])
    return (
        existing_config.get("threshold_mode") == args.topaz_threshold_mode
        and int(paper.get("epochs", -1)) == int(args.topaz_epochs)
        and bool(paper.get("pretrained_resnet8", False)) == (not bool(args.topaz_no_pretrained))
        and paper.get("training_objective_requested", paper.get("training_objective")) == requested
        and paper.get("training_objective_effective") == requested
        and (requested not in {"GE-KL", "GE-binomial"} or bool(paper.get("ge_objective_verified")))
        and math.isclose(
            float(paper.get("ge_prior_inflation", 0.0)),
            float(training_meta["ge_prior_inflation"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    )


def verify_topaz_effective_objective(train_log: Path, training_meta: dict[str, Any]) -> None:
    """Fail closed if Topaz changed a requested GE objective to PN."""
    requested = str(training_meta["training_objective_requested"])
    text = train_log.read_text(errors="replace") if train_log.is_file() else ""
    if requested in {"GE-KL", "GE-binomial"} and "setting method to PN" in text:
        raise RuntimeError(
            "Topaz fell back from the requested GE objective to PN. "
            "Increase --topaz-ge-prior-inflation and rerun; this result must not be reported as GE-binomial."
        )
    training_meta["training_objective_effective"] = requested
    training_meta["ge_objective_verified"] = requested in {"GE-KL", "GE-binomial"}


def run_topaz(args: argparse.Namespace, root: Path, manifest_payload: dict[str, Any]) -> None:
    if not args.topaz_exe.is_file():
        raise FileNotFoundError(f"Topaz executable not found: {args.topaz_exe}")
    method_dir = root / "topaz"
    prediction_csv = method_dir / "all_predictions.csv"
    summary_path = method_dir / "hungarian_alpha025/summary_metrics.json"
    config_path = method_dir / "config.json"
    training_meta = topaz_training_metadata(args, manifest_payload)
    existing_config: dict[str, Any] = {}
    if config_path.is_file():
        try:
            existing_config = json.loads(config_path.read_text())
        except json.JSONDecodeError:
            existing_config = {}
    config_matches = topaz_training_config_matches(args, existing_config, training_meta)
    if prediction_csv.is_file() and summary_path.is_file() and config_path.is_file() and not args.force:
        if config_matches:
            print(f"{args.dataset_id} Topaz already complete: {summary_path}", flush=True)
            return
    method_dir.mkdir(parents=True, exist_ok=True)
    raw_predictions = method_dir / "topaz_predictions_1024.tsv"
    if raw_predictions.is_file() and raw_predictions.stat().st_size > 0 and not args.force and config_matches:
        print(f"{args.dataset_id} Topaz reusing completed raw extraction: {raw_predictions}", flush=True)
        finalize_topaz_predictions(
            args,
            root,
            method_dir,
            manifest_payload,
            raw_predictions,
            resumed_from_raw_predictions=True,
            training_meta=training_meta,
        )
        return
    update_progress(args.output_root, "topaz", args.dataset_id, "training", "running")
    common = root / "common"
    train_dir = method_dir / "train"
    train_dir.mkdir(exist_ok=True)
    epochs = int(args.topaz_epochs)
    save_prefix = train_dir / "model"
    final_model = train_dir / f"model_epoch{epochs:0{max(1, len(str(epochs)))}d}.sav"
    train_command = [
        str(args.topaz_exe),
        "train",
        "--train-images",
        str(common / "topaz_support_mrc"),
        "--train-targets",
        str(common / "topaz_support_targets.txt"),
        "--format",
        "coord",
        "--num-particles",
        f"{float(training_meta['ge_prior_particles_per_micrograph']):.8f}",
        "--radius",
        str(int(args.topaz_train_radius)),
        "--method",
        str(args.topaz_method),
        "--model",
        "resnet8",
        "--units",
        "32",
        "--bn",
        "on",
        "--num-epochs",
        str(epochs),
        "--epoch-size",
        str(int(args.topaz_epoch_size)),
        "--learning-rate",
        "2e-4",
        "--num-workers",
        str(int(args.topaz_workers)),
        "--num-threads",
        str(int(args.topaz_threads)),
        "--device",
        str(int(args.topaz_device)),
        "--save-prefix",
        str(save_prefix),
        "--output",
        str(train_dir / "train_curve.tsv"),
    ]
    if args.topaz_no_pretrained:
        train_command.append("--no-pretrained")
    run_command(
        train_command,
        train_dir / "command.log",
        {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": str(args.topaz_threads), "MKL_NUM_THREADS": str(args.topaz_threads)},
    )
    verify_topaz_effective_objective(train_dir / "command.log", training_meta)
    if not final_model.is_file():
        found = sorted(train_dir.glob("model_epoch*.sav"))
        if not found:
            raise FileNotFoundError(f"Topaz did not save a model under {train_dir}")
        final_model = found[-1]
    for checkpoint in train_dir.glob("model_epoch*.sav"):
        if checkpoint != final_model:
            checkpoint.unlink()

    update_progress(args.output_root, "topaz", args.dataset_id, "query_inference", "running")
    query = read_split(common / "query_micrographs.txt")
    manifest = pd.read_csv(common / "image_manifest.csv", dtype={"micrograph_name": str})
    image_lookup = {str(row.micrograph_name): str(row.resized_image) for row in manifest.itertuples(index=False)}
    query_mrc_dir = method_dir / "temporary_query_mrc"
    query_images: list[str] = []
    for stem in query:
        mrc_path = query_mrc_dir / f"{stem}.mrc"
        image_to_mrc(Path(image_lookup[stem]), mrc_path)
        query_images.append(str(mrc_path))
    extract_command = [
        str(args.topaz_exe),
        "extract",
        *query_images,
        "--model",
        str(final_model),
        "--radius",
        str(max(1, int(round(manifest_payload["median_particle_radius_1024"]))),),
        "--threshold",
        str(float(args.topaz_score_threshold)),
        "--batch-size",
        str(int(args.topaz_batch_size)),
        "--num-workers",
        str(int(args.topaz_workers)),
        "--num-threads",
        str(int(args.topaz_threads)),
        "--device",
        str(int(args.topaz_device)),
        "--format",
        "coord",
        "--output",
        str(raw_predictions),
    ]
    run_command(
        extract_command,
        method_dir / "extract.log",
        {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": str(args.topaz_threads), "MKL_NUM_THREADS": str(args.topaz_threads)},
    )
    finalize_topaz_predictions(
        args,
        root,
        method_dir,
        manifest_payload,
        raw_predictions,
        resumed_from_raw_predictions=False,
        training_meta=training_meta,
    )


def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("F"), dtype=np.float32)


def standardized(image: np.ndarray) -> np.ndarray:
    median = float(np.median(image))
    sigma = float(np.std(image))
    return (image.astype(np.float32) - median) / max(sigma, 1e-6)


def centered_crop(image: np.ndarray, x: float, y: float, size: int) -> np.ndarray | None:
    half = size // 2
    cx, cy = int(round(x)), int(round(y))
    x0, x1 = cx - half, cx - half + size
    y0, y1 = cy - half, cy - half + size
    if x0 < 0 or y0 < 0 or x1 > image.shape[1] or y1 > image.shape[0]:
        return None
    return image[y0:y1, x0:x1].copy()


def relion_templates(common: Path, manifest_payload: dict[str, Any], template_path: Path, requested_clusters: int) -> dict[str, Any]:
    manifest = pd.read_csv(common / "image_manifest.csv", dtype={"micrograph_name": str})
    support_rows = manifest.loc[manifest["split"] == "support"]
    box = int(math.ceil(float(manifest_payload["median_particle_diameter_1024"]) * 1.5 / 8.0) * 8)
    patches: list[np.ndarray] = []
    for row in support_rows.itertuples(index=False):
        image = standardized(read_gray(Path(row.resized_image)))
        centers, _ = load_gt_scaled(
            Path(manifest_payload["coordinate_dir"]) / f"{row.micrograph_name}.csv",
            float(row.scale_x),
            float(row.scale_y),
        )
        for x, y in centers:
            patch = centered_crop(image, float(x), float(y), box)
            if patch is None:
                continue
            patches.append(standardized(patch))
    if not patches:
        raise RuntimeError("No valid support crops available for RELION templates")
    stack = np.stack(patches).astype(np.float32)
    feature_size = min(32, box)
    features = np.stack(
        [zoom(patch, (feature_size / box, feature_size / box), order=1).ravel() for patch in stack],
        axis=0,
    )
    features -= features.mean(axis=1, keepdims=True)
    features /= np.maximum(features.std(axis=1, keepdims=True), 1e-6)
    clusters = int(min(max(1, requested_clusters), len(stack)))
    if clusters == 1:
        labels = np.zeros(len(stack), dtype=np.int32)
    else:
        model = MiniBatchKMeans(
            n_clusters=clusters,
            random_state=71,
            batch_size=min(512, len(stack)),
            n_init=5,
        )
        labels = model.fit_predict(features)
    templates = []
    cluster_sizes: list[int] = []
    for index in range(clusters):
        members = stack[labels == index]
        if not len(members):
            continue
        template = standardized(members.mean(axis=0))
        templates.append(template)
        cluster_sizes.append(int(len(members)))
    output = np.stack(templates).astype(np.float32)
    template_path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(template_path, overwrite=True) as handle:
        handle.set_data(output)
    return {
        "template_box_size": box,
        "support_particle_crops": int(len(stack)),
        "num_templates": int(len(output)),
        "cluster_sizes": cluster_sizes,
    }


def image_to_mrc(source: Path, target: Path) -> None:
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    image = standardized(read_gray(source))
    with mrcfile.new(target, overwrite=True) as handle:
        handle.set_data(image.astype(np.float32))


def write_micrograph_star(path: Path, micrographs: list[Path]) -> None:
    lines = [
        "data_optics",
        "",
        "loop_",
        "_rlnOpticsGroupName #1",
        "_rlnOpticsGroup #2",
        "_rlnMicrographPixelSize #3",
        "_rlnMicrographOriginalPixelSize #4",
        "_rlnVoltage #5",
        "_rlnSphericalAberration #6",
        "_rlnAmplitudeContrast #7",
        "opticsGroup1 1 1.0 1.0 300.0 2.7 0.1",
        "",
        "data_micrographs",
        "",
        "loop_",
        "_rlnMicrographName #1",
        "_rlnOpticsGroup #2",
    ]
    # RELION mirrors the input micrograph path below --odir when that path is
    # relative. Store absolute paths so MPI workers write a flat, predictable
    # set of per-micrograph STAR files under the requested output directory.
    lines.extend(f"{item.resolve()} 1" for item in micrographs)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_relion_star(path: Path, fallback_stem: str) -> list[dict[str, Any]]:
    lines = [line.strip() for line in path.read_text(errors="replace").splitlines()]
    labels: list[str] = []
    rows: list[list[str]] = []
    in_loop = False
    for line in lines:
        if not line or line.startswith("#"):
            continue
        if line == "loop_":
            in_loop = True
            labels = []
            rows = []
            continue
        if in_loop and line.startswith("_"):
            labels.append(line.split()[0].lstrip("_"))
            continue
        if in_loop and labels:
            values = line.split()
            if len(values) >= len(labels):
                rows.append(values[: len(labels)])
    if not labels:
        return []
    table = pd.DataFrame(rows, columns=labels)
    x_key = next((key for key in table.columns if key.endswith("CoordinateX")), None)
    y_key = next((key for key in table.columns if key.endswith("CoordinateY")), None)
    score_key = next((key for key in table.columns if "FigureOfMerit" in key), None)
    mic_key = next((key for key in table.columns if key.endswith("MicrographName")), None)
    if x_key is None or y_key is None:
        return []
    output: list[dict[str, Any]] = []
    for row in table.itertuples(index=False):
        data = row._asdict()
        stem = normalize_stem(data[mic_key]) if mic_key is not None else fallback_stem
        score = float(data[score_key]) if score_key is not None else np.nan
        output.append({"image_name": stem, "x_coord": float(data[x_key]), "y_coord": float(data[y_key]), "score": score})
    return output


def run_relion(args: argparse.Namespace, root: Path, manifest_payload: dict[str, Any]) -> None:
    method_dir = root / "relion"
    prediction_csv = method_dir / "all_predictions.csv"
    summary_path = method_dir / "hungarian_alpha025/summary_metrics.json"
    if prediction_csv.is_file() and summary_path.is_file() and not args.force:
        print(f"{args.dataset_id} RELION already complete: {summary_path}", flush=True)
        return
    method_dir.mkdir(parents=True, exist_ok=True)
    update_progress(args.output_root, "relion", args.dataset_id, "build_support_templates", "running")
    common = root / "common"
    templates = method_dir / "support_templates.mrcs"
    template_meta = relion_templates(common, manifest_payload, templates, int(args.relion_templates))

    update_progress(args.output_root, "relion", args.dataset_id, "convert_query_mrc", "running")
    manifest = pd.read_csv(common / "image_manifest.csv", dtype={"micrograph_name": str})
    query_rows = manifest.loc[manifest["split"] == "query"]
    mrc_dir = method_dir / "temporary_query_mrc"
    mrc_paths: list[Path] = []
    for row in query_rows.itertuples(index=False):
        target = mrc_dir / f"{row.micrograph_name}.mrc"
        image_to_mrc(Path(row.resized_image), target)
        mrc_paths.append(target)
    micrograph_star = method_dir / "query_micrographs.star"
    write_micrograph_star(micrograph_star, mrc_paths)

    update_progress(args.output_root, "relion", args.dataset_id, "query_template_matching", "running")
    autopick_dir = method_dir / "autopick"
    if autopick_dir.exists():
        shutil.rmtree(autopick_dir)
    if int(args.relion_mpi_ranks) > 1:
        command = [
            str(args.relion_mpi_exe),
            "--allow-run-as-root",
            "-np",
            str(int(args.relion_mpi_ranks)),
            str(args.relion_autopick_mpi_exe),
        ]
    else:
        command = [str(args.relion_exe)]
    command += [
        "--i",
        str(micrograph_star.resolve()),
        "--ref",
        str(templates.resolve()),
        "--odir",
        # RELION interprets a relative --odir relative to each input MRC's
        # directory. Use an absolute path so all worker outputs land together.
        str(autopick_dir.resolve()) + "/",
        "--pickname",
        "autopick",
        "--angpix",
        "1.0",
        "--angpix_ref",
        "1.0",
        "--particle_diameter",
        f"{float(manifest_payload['median_particle_diameter_1024']):.4f}",
        "--threshold",
        str(float(args.relion_score_floor)),
        "--verb",
        "1",
    ]
    if args.relion_use_gpu:
        # RELION requires an explicit GPU identifier; a bare --gpu flag is not
        # a valid autopick invocation in RELION 3.1.
        command += ["--gpu", "0"]
    run_command(
        command,
        method_dir / "autopick.log",
        {
            "OMP_NUM_THREADS": "4" if args.relion_use_gpu else "12",
            "MKL_NUM_THREADS": "4" if args.relion_use_gpu else "12",
        },
    )
    stars = sorted(autopick_dir.rglob("*_autopick.star"))
    if not stars:
        raise FileNotFoundError(f"RELION produced no coordinate STAR files under {autopick_dir}")
    raw_rows: list[dict[str, Any]] = []
    for path in stars:
        name = path.name
        fallback = normalize_stem(name.replace("_autopick.star", ".mrc"))
        raw_rows.extend(parse_relion_star(path, fallback))
    raw_table = pd.DataFrame(raw_rows, columns=["image_name", "x_coord", "y_coord", "score"])
    write_csv(method_dir / "relion_predictions_raw_1024.csv", raw_rows, ["image_name", "x_coord", "y_coord", "score"])
    selected_table, calibration = select_score_candidates(
        raw_table,
        manifest_payload,
        mode=str(args.relion_threshold_mode),
        candidate_floor=float(args.relion_score_floor),
    )
    selected_rows = selected_table.to_dict("records")
    write_csv(method_dir / "relion_predictions_1024.csv", selected_rows, ["image_name", "x_coord", "y_coord", "score"])
    write_json(method_dir / "support_only_score_calibration.json", calibration)
    predictions = original_coordinate_predictions(selected_table, manifest) if len(selected_table) else []
    write_csv(prediction_csv, predictions, ["micrograph_name", "x", "y", "score"])
    write_json(
        method_dir / "config.json",
        {
            "method": "RELION template correlation",
            "support_only": True,
            "support_micrographs": manifest_payload["support_micrographs"],
            "query_micrographs": manifest_payload["query_micrographs"],
            "template_generation": template_meta,
            "input": "raw 1024 images; no denoising",
            "denoise_applied": False,
            "particle_diameter_1024": float(manifest_payload["median_particle_diameter_1024"]),
            "candidate_score_floor": float(args.relion_score_floor),
            "threshold_mode": str(args.relion_threshold_mode),
            "selected_score_cutoff": calibration["selected_score_cutoff"],
            "mpi_ranks": int(args.relion_mpi_ranks),
            "relion_executable": str(args.relion_exe),
            "gpu_requested": bool(args.relion_use_gpu),
            "query_gt_used": False,
        },
    )
    update_progress(args.output_root, "relion", args.dataset_id, "hungarian_alpha025", "running")
    run_evaluation(args, root, "relion", prediction_csv)
    if not args.keep_relion_mrc:
        shutil.rmtree(mrc_dir, ignore_errors=True)
    update_progress(args.output_root, "relion", args.dataset_id, "complete", "complete")


def main() -> int:
    args = parse_args()
    if not 0.0 < float(args.alpha) <= 1.0:
        raise ValueError("--alpha must be in (0, 1].")
    args.output_root.mkdir(parents=True, exist_ok=True)
    update_progress(args.output_root, args.method, args.dataset_id, "prepare", "running")
    try:
        root, manifest = prepare_common(args)
        if args.method == "topaz":
            run_topaz(args, root, manifest)
        else:
            run_relion(args, root, manifest)
    except Exception as exc:
        update_progress(args.output_root, args.method, args.dataset_id, "failed", "failed", error=str(exc))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
