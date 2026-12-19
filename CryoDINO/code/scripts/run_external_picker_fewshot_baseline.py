#!/usr/bin/env python3
"""Run paper-protocol five-support baselines for crYOLO, EMAN2, or Xmipp.

All methods use the frozen v76 five-support split, raw (not denoised) 1024
micrographs, all annotations from the five support micrographs, and the shared
Hungarian coordinate evaluator.  Query annotations are only opened by the
evaluator after prediction files have been written.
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
from pathlib import Path
from typing import Any

import mrcfile
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from run_topaz_relion_fewshot_baseline import (
    DATASETS,
    REPO_ROOT,
    centered_crop,
    default_split_dir,
    image_to_mrc,
    link_or_copy,
    load_gt_scaled,
    prepare_common,
    read_gray,
    relion_templates,
    run_evaluation,
    select_score_candidates,
    standardized,
    update_progress,
    write_csv,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("cryolo", "eman2", "scipion_xmipp"))
    parser.add_argument("--dataset-id", required=True, choices=DATASETS)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/external_baselines_v76_5support_raw_alpha025_eman2_scipion_cryolo_v5"),
    )
    parser.add_argument("--empiar-root", type=Path, default=Path("/root/EMPIAR"))
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--target-size", type=int, default=1024)
    parser.add_argument("--force", action="store_true")

    parser.add_argument("--cryolo-train-exe", type=Path, default=None)
    parser.add_argument("--cryolo-predict-exe", type=Path, default=None)
    parser.add_argument("--cryolo-gpu", type=int, default=0)
    parser.add_argument("--cryolo-cpu", type=int, default=8)
    parser.add_argument("--cryolo-batch-size", type=int, default=8)
    parser.add_argument("--cryolo-warmup", type=int, default=5)
    parser.add_argument("--cryolo-early-stop", type=int, default=15)
    parser.add_argument("--cryolo-predict-batch", type=int, default=4)
    parser.add_argument(
        "--cryolo-no-pretrained",
        action="store_true",
        help=(
            "Force a random crYOLO backbone initialization and block the packaged "
            "full_yolo_backend.h5 bootstrap."
        ),
    )
    parser.add_argument(
        "--cryolo-score-mode",
        choices=("fixed", "support_density"),
        default="fixed",
        help=(
            "Candidate selection after crYOLO inference. 'fixed' reproduces the "
            "crYOLO default confidence threshold; 'support_density' is retained "
            "only as a separately labelled support-calibrated diagnostic."
        ),
    )
    parser.add_argument(
        "--cryolo-fixed-threshold",
        type=float,
        default=0.30,
        help="crYOLO confidence threshold used when --cryolo-score-mode=fixed.",
    )

    parser.add_argument("--eman2-boxer-exe", type=Path, default=None)
    parser.add_argument("--eman2-proc2d-exe", type=Path, default=None)
    parser.add_argument("--eman2-threads", type=int, default=8)
    parser.add_argument("--eman2-template-count", type=int, default=16)
    parser.add_argument("--eman2-correlation-threshold", type=float, default=5.0)
    parser.add_argument(
        "--eman2-threshold-grid",
        default="0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,5.0",
        help=(
            "Fixed auto_local threshold grid calibrated only on the five support "
            "micrographs. Values are EMAN2's standardized auto_local scores."
        ),
    )
    parser.add_argument(
        "--eman2-disable-support-calibration",
        action="store_true",
        help="Use --eman2-correlation-threshold directly instead of support-only calibration.",
    )

    parser.add_argument("--xmipp-exe", type=Path, default=None)
    parser.add_argument("--xmipp-threads", type=int, default=8)
    parser.add_argument("--xmipp-fast", action="store_true")
    return parser.parse_args()


def command_path(value: Path | None, environment_key: str, fallback: str) -> Path:
    if value is not None:
        return value
    candidate = os.environ.get(environment_key, fallback)
    return Path(candidate)


def run_command(
    command: list[str],
    log_path: Path,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("COMMAND: " + " ".join(command) + "\n\n")
        handle.flush()
        completed = subprocess.run(command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT, env=merged, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed ({completed.returncode}): {' '.join(command)}. See {log_path}")


def method_dir(root: Path, method: str) -> Path:
    return root / method


def completed(root: Path, method: str) -> bool:
    return (method_dir(root, method) / "hungarian_alpha025" / "summary_metrics.json").is_file()


def manifest_table(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "common" / "image_manifest.csv", dtype={"micrograph_name": str})


def original_predictions(table: pd.DataFrame, manifest: pd.DataFrame) -> list[dict[str, Any]]:
    lookup = {str(row.micrograph_name): row for row in manifest.itertuples(index=False)}
    result: list[dict[str, Any]] = []
    for row in table.itertuples(index=False):
        stem = str(getattr(row, "image_name"))
        item = lookup.get(stem)
        if item is None:
            raise ValueError(f"Prediction has no selected micrograph: {stem}")
        result.append(
            {
                "micrograph_name": stem,
                "x": float(getattr(row, "x_coord")) / float(item.scale_x),
                "y": float(getattr(row, "y_coord")) / float(item.scale_y),
                "score": float(getattr(row, "score", 1.0)),
            }
        )
    return result


def split_mrcs(root: Path, manifest: pd.DataFrame, method: str, split: str) -> dict[str, Path]:
    """Materialize raw 1024 MRC files for one split without opening query GT."""
    directory = method_dir(root, method) / f"{split}_raw_1024_mrc"
    paths: dict[str, Path] = {}
    for row in manifest.loc[manifest["split"] == split].itertuples(index=False):
        path = directory / f"{row.micrograph_name}.mrc"
        image_to_mrc(Path(row.resized_image), path)
        paths[str(row.micrograph_name)] = path
    return paths


def query_mrcs(root: Path, manifest: pd.DataFrame, method: str) -> dict[str, Path]:
    return split_mrcs(root, manifest, method, "query")


def support_diameter(root: Path, payload: dict[str, Any]) -> tuple[int, int]:
    diameter = max(8, int(round(float(payload["median_particle_diameter_1024"]))))
    box = int(math.ceil(diameter * 1.5 / 8.0) * 8)
    return diameter, box


def support_box_annotations(root: Path, payload: dict[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    manifest = manifest_table(root)
    diameter, _ = support_diameter(root, payload)
    for row in manifest.loc[manifest["split"] == "support"].itertuples(index=False):
        centers, _ = load_gt_scaled(
            Path(payload["coordinate_dir"]) / f"{row.micrograph_name}.csv",
            float(row.scale_x),
            float(row.scale_y),
        )
        box_path = output / f"{row.micrograph_name}.box"
        with box_path.open("w", encoding="utf-8") as handle:
            for x, y in centers:
                # EMAN/crYOLO .box coordinates are lower-left corners.
                handle.write(f"{float(x) - diameter / 2:.4f}\t{float(y) - diameter / 2:.4f}\t{diameter}\t{diameter}\n")


def parse_cbox(path: Path) -> list[tuple[float, float, float]]:
    """Read crYOLO's STAR-like CBOX table as particle centers and confidence.

    CBOX rows contain ``x, y, z, width, height, depth, est_width,
    est_height, confidence, ...``.  The optional z/depth fields are emitted as
    ``<NA>`` for 2-D micrographs, so this cannot be parsed as a plain numeric
    four-column EMAN ``.box`` file.
    """
    rows: list[tuple[float, float, float]] = []
    for raw_line in path.read_text(errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "data_", "loop_", "_")):
            continue
        fields = line.replace(",", " ").split()
        if len(fields) < 9:
            continue
        try:
            x, y = float(fields[0]), float(fields[1])
            width, height = float(fields[3]), float(fields[4])
            score = float(fields[8])
        except ValueError:
            continue
        if not np.isfinite((x, y, width, height, score)).all():
            continue
        rows.append((x + width / 2.0, y + height / 2.0, score))
    return rows


def verify_cryolo_random_initialization(log_path: Path) -> None:
    """Fail closed unless the explicit random-backbone control took effect."""
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    marker = "CRYOLO_FORCE_RANDOM_BACKEND=1: random backend initialization"
    if marker not in text:
        raise RuntimeError(f"crYOLO random-initialization marker missing from {log_path}")
    if "Initialization of model with " in text or "Use custom backend path:" in text:
        raise RuntimeError(f"crYOLO unexpectedly loaded packaged backend weights; see {log_path}")


def run_cryolo(args: argparse.Namespace, root: Path, payload: dict[str, Any]) -> None:
    method = "cryolo"
    output = method_dir(root, method)
    if completed(root, method) and not args.force:
        print(f"{args.dataset_id} crYOLO already complete", flush=True)
        return
    train_exe = command_path(args.cryolo_train_exe, "CRYOLO_TRAIN_EXE", "cryolo_train.py")
    predict_exe = command_path(args.cryolo_predict_exe, "CRYOLO_PREDICT_EXE", "cryolo_predict.py")
    if not train_exe.is_file() or not predict_exe.is_file():
        raise FileNotFoundError(f"crYOLO executables unavailable: train={train_exe}, predict={predict_exe}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = manifest_table(root)
    common = root / "common"
    annotation_dir = output / "support_annotations"
    support_box_annotations(root, payload, annotation_dir)
    model_path = output / "model" / "five_support_phosaurusnet.h5"
    config_path = output / "cryolo_config.json"
    cli_env = {"OMP_NUM_THREADS": str(args.cryolo_cpu), "MKL_NUM_THREADS": str(args.cryolo_cpu)}
    shim_dir = Path(__file__).resolve().parents[1] / "external_tools" / "cryolo_cli_shim"
    if shim_dir.is_dir():
        existing_pythonpath = os.environ.get("PYTHONPATH", "")
        cli_env["PYTHONPATH"] = str(shim_dir) + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
    if args.cryolo_no_pretrained:
        cli_env["CRYOLO_FORCE_RANDOM_BACKEND"] = "1"
    support_counts = manifest.loc[manifest["split"] == "support", "gt_count"].astype(int)
    diameter, _ = support_diameter(root, payload)
    config = {
        "model": {
            "architecture": "PhosaurusNet",
            "input_size": 768,
            "anchors": [diameter, diameter],
            "max_box_per_image": int(max(700, int(support_counts.max()) + 16)),
            "norm": "STANDARD",
        },
        "train": {
            "train_image_folder": str((common / "topaz_support_mrc").resolve()),
            "train_annot_folder": str(annotation_dir.resolve()),
            "train_times": 10,
            "pretrained_weights": "",
            "batch_size": int(args.cryolo_batch_size),
            "learning_rate": 1e-4,
            "nb_epoch": 100,
            "object_scale": 5.0,
            "no_object_scale": 1.0,
            "coord_scale": 1.0,
            "class_scale": 1.0,
            "saved_weights_name": str(model_path.resolve()),
            "debug": True,
        },
        "valid": {"valid_image_folder": "", "valid_annot_folder": "", "valid_times": 1},
        "other": {"log_path": str((output / "logs").resolve())},
    }
    write_json(config_path, config)
    if not model_path.is_file() or args.force:
        update_progress(args.output_root, method, args.dataset_id, "training", "running")
        run_command(
            [
                str(train_exe), "-c", str(config_path), "-w", str(args.cryolo_warmup),
                "-g", str(args.cryolo_gpu), "-e", str(args.cryolo_early_stop),
                "-nc", str(args.cryolo_cpu), "--seed", str(args.seed),
            ],
            output / "train.log",
            env=cli_env,
        )
    if args.cryolo_no_pretrained:
        verify_cryolo_random_initialization(output / "train.log")
    if not model_path.is_file():
        raise FileNotFoundError(f"crYOLO training did not create {model_path}")
    raw_table_path = output / "raw_cbox_candidates.tsv"
    raw_table_exists = raw_table_path.is_file() and raw_table_path.stat().st_size > 40
    if not raw_table_exists or args.force:
        update_progress(args.output_root, method, args.dataset_id, "query_inference", "running")
        inputs = query_mrcs(root, manifest, method)
        prediction_dir = output / "prediction"
        cbox_dir = prediction_dir / "CBOX"
        complete_cached_prediction = all(list(cbox_dir.glob(f"{stem}*.cbox")) for stem in inputs)
        if complete_cached_prediction and not args.force:
            print("Reusing complete cached crYOLO CBOX prediction set", flush=True)
        else:
            run_command(
                [
                    str(predict_exe), "-c", str(config_path), "-w", str(model_path),
                    "-i", str((output / "query_raw_1024_mrc").resolve()),
                    "-o", str(prediction_dir), "-g", str(args.cryolo_gpu),
                    "-t", "0.0", "-d", str(max(1, int(round(diameter * 0.5)))),
                    "-pbs", str(args.cryolo_predict_batch), "-nc", str(args.cryolo_cpu), "--write_empty",
                ],
                output / "predict.log",
                env=cli_env,
            )
        rows: list[dict[str, Any]] = []
        for stem in sorted(inputs):
            candidates = list((prediction_dir / "CBOX").glob(f"{stem}*.cbox"))
            if not candidates:
                continue
            for x, y, score in parse_cbox(candidates[0]):
                rows.append({"image_name": stem, "x_coord": x, "y_coord": y, "score": score})
        write_csv(raw_table_path, rows, ["image_name", "x_coord", "y_coord", "score"])
    raw_table = pd.read_csv(raw_table_path, dtype={"image_name": str}) if raw_table_path.stat().st_size else pd.DataFrame(columns=["image_name", "x_coord", "y_coord", "score"])
    if not 0.0 <= float(args.cryolo_fixed_threshold) <= 1.0:
        raise ValueError("--cryolo-fixed-threshold must be in [0, 1]")
    candidate_floor = float(args.cryolo_fixed_threshold) if args.cryolo_score_mode == "fixed" else 0.0
    selected, calibration = select_score_candidates(
        raw_table,
        payload,
        mode=str(args.cryolo_score_mode),
        candidate_floor=candidate_floor,
    )
    prediction_csv = output / "all_predictions.csv"
    write_csv(prediction_csv, original_predictions(selected, manifest), ["micrograph_name", "x", "y", "score"])
    calibration["method"] = "crYOLO PhosaurusNet"
    calibration["query_gt_used"] = False
    write_json(output / "support_only_score_calibration.json", calibration)
    write_json(output / "config.json", {
        "method": "crYOLO", "architecture": "PhosaurusNet", "input_size": 768,
        "epochs": 100, "learning_rate": 1e-4, "pretrained_weights": "",
        "backend_initialization": "random" if args.cryolo_no_pretrained else "packaged_full_yolo_backend",
        "packaged_backend_pretrained": not bool(args.cryolo_no_pretrained),
        "support_micrographs": payload["support_micrographs"], "query_micrographs": payload["query_micrographs"],
        "input": "raw 1024 micrographs; no denoising and no low-pass/filter setting", "denoise_applied": False,
        "query_gt_used": False,
        "threshold_selection": calibration["selection_rule"],
        "cryolo_score_mode": str(args.cryolo_score_mode),
        "cryolo_fixed_threshold": float(args.cryolo_fixed_threshold),
    })
    update_progress(args.output_root, method, args.dataset_id, "hungarian_alpha025", "running")
    run_evaluation(args, root, method, prediction_csv)
    update_progress(args.output_root, method, args.dataset_id, "complete", "complete")


def parse_eman2_boxes(path: Path) -> list[tuple[float, float]]:
    payload = json.loads(path.read_text())
    boxes = payload.get("boxes", []) if isinstance(payload, dict) else []
    result: list[tuple[float, float]] = []
    for box in boxes:
        if not isinstance(box, (list, tuple)) or len(box) < 2:
            continue
        try:
            result.append((float(box[0]), float(box[1])))
        except (TypeError, ValueError):
            continue
    return result


def parse_eman2_threshold_grid(value: str) -> list[float]:
    try:
        grid = sorted({float(item.strip()) for item in value.split(",") if item.strip()})
    except ValueError as error:
        raise ValueError(f"Invalid --eman2-threshold-grid: {value!r}") from error
    if not grid or any(not np.isfinite(item) or item <= 0.0 for item in grid):
        raise ValueError("--eman2-threshold-grid must contain one or more positive finite values")
    return grid


def gated_hungarian_counts(prediction: np.ndarray, target: np.ndarray, radius: float) -> tuple[int, int, int]:
    """One-to-one, radius-gated matching used for support-only calibration.

    Invalid pairs are unavailable before assignment, so the result maximizes
    valid matches rather than letting a long-distance assignment consume a
    prediction or a target. Query annotations are never accessed here.
    """
    n_pred, n_target = len(prediction), len(target)
    if n_pred == 0 or n_target == 0:
        return 0, n_pred, n_target

    distances = np.linalg.norm(prediction[:, None, :] - target[None, :, :], axis=2)
    unmatched_cost = float(radius) + 1.0
    invalid_cost = 3.0 * unmatched_cost
    cost = np.zeros((n_pred + n_target, n_target + n_pred), dtype=np.float64)
    cost[:n_pred, :n_target] = invalid_cost
    valid = distances <= float(radius)
    cost[:n_pred, :n_target][valid] = distances[valid]
    cost[:n_pred, n_target:] = unmatched_cost
    cost[n_pred:, :n_target] = unmatched_cost
    rows, columns = linear_sum_assignment(cost)
    real_pairs = (rows < n_pred) & (columns < n_target)
    true_positive = int(np.sum(valid[rows[real_pairs], columns[real_pairs]]))
    return true_positive, n_pred - true_positive, n_target - true_positive


def metric_values(true_positive: int, false_positive: int, false_negative: int) -> dict[str, float]:
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = true_positive / (true_positive + false_positive + false_negative) if true_positive + false_positive + false_negative else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "coord_iou": iou}


def prepare_eman2_project(
    *,
    project: Path,
    sources: dict[str, Path],
    template_stack: Path,
    proc2d: Path,
    log_path: Path,
    force: bool,
) -> None:
    """Create an independent EMAN2 project so threshold trials cannot reuse boxes."""
    micrographs = project / "micrographs"
    info = project / "info"
    micrographs.mkdir(parents=True, exist_ok=True)
    info.mkdir(parents=True, exist_ok=True)
    for stem, source in sources.items():
        link_or_copy(source, micrographs / f"{stem}.mrc")
    reference_stack = info / "boxrefs.hdf"
    if force or not reference_stack.is_file():
        run_command([str(proc2d), str(template_stack), str(reference_stack)], log_path, cwd=project)


def run_eman2_autopick(
    *,
    boxer: Path,
    project: Path,
    diameter: int,
    box: int,
    threads: int,
    threshold: float,
    log_path: Path,
) -> None:
    run_command(
        [
            str(boxer), "--allmicrographs", "--boxsize", str(box), "--ptclsize", str(diameter),
            "--apix", "1.0", "--no_ctf", "--threads", str(threads),
            "--autopick", f"auto_local:threshold={threshold:.4f}",
        ],
        log_path,
        cwd=project,
        env={"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)},
    )


def eman2_predictions(project: Path, stems: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for stem in sorted(stems):
        info_path = project / "info" / f"{stem}_info.json"
        if not info_path.is_file():
            missing.append(stem)
            continue
        for x, y in parse_eman2_boxes(info_path):
            rows.append({"image_name": stem, "x_coord": x, "y_coord": y, "score": 1.0})
    return rows, missing


def score_eman2_support_threshold(
    *,
    manifest: pd.DataFrame,
    payload: dict[str, Any],
    predictions: list[dict[str, Any]],
    diameter: int,
    alpha: float,
    threshold: float,
) -> dict[str, Any]:
    """Evaluate one threshold on support GT only; query GT remains unopened."""
    grouped: dict[str, list[tuple[float, float]]] = {}
    for row in predictions:
        grouped.setdefault(str(row["image_name"]), []).append((float(row["x_coord"]), float(row["y_coord"])))

    per_micrograph: list[dict[str, Any]] = []
    support = manifest.loc[manifest["split"] == "support"]
    for row in support.itertuples(index=False):
        target, _ = load_gt_scaled(
            Path(payload["coordinate_dir"]) / f"{row.micrograph_name}.csv",
            float(row.scale_x),
            float(row.scale_y),
        )
        prediction = np.asarray(grouped.get(str(row.micrograph_name), []), dtype=np.float32).reshape(-1, 2)
        tp, fp, fn = gated_hungarian_counts(prediction, target, float(alpha) * float(diameter))
        per_micrograph.append(
            {
                "micrograph_name": str(row.micrograph_name),
                "threshold": float(threshold),
                "pred_count": int(len(prediction)),
                "gt_count": int(len(target)),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                **metric_values(tp, fp, fn),
            }
        )

    total_tp = sum(int(row["tp"]) for row in per_micrograph)
    total_fp = sum(int(row["fp"]) for row in per_micrograph)
    total_fn = sum(int(row["fn"]) for row in per_micrograph)
    micro = metric_values(total_tp, total_fp, total_fn)
    return {
        "threshold": float(threshold),
        "support_micrographs": len(per_micrograph),
        "support_predictions": int(sum(int(row["pred_count"]) for row in per_micrograph)),
        "support_gt": int(sum(int(row["gt_count"]) for row in per_micrograph)),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "micro_f1": micro["f1"],
        "micro_coord_iou": micro["coord_iou"],
        "macro_precision": float(np.mean([float(row["precision"]) for row in per_micrograph])),
        "macro_recall": float(np.mean([float(row["recall"]) for row in per_micrograph])),
        "macro_f1": float(np.mean([float(row["f1"]) for row in per_micrograph])),
        "macro_coord_iou": float(np.mean([float(row["coord_iou"]) for row in per_micrograph])),
    }


def run_eman2(args: argparse.Namespace, root: Path, payload: dict[str, Any]) -> None:
    # EMAN2 runs with ``project`` as its working directory.  All files passed
    # to its command-line tools and all micrograph links therefore need to be
    # absolute; otherwise an otherwise valid relative path is interpreted
    # relative to ``project`` and cannot be opened.
    root = root.resolve()
    method = "eman2"
    output = method_dir(root, method).resolve()
    if completed(root, method) and not args.force:
        print(f"{args.dataset_id} EMAN2 already complete", flush=True)
        return
    boxer = command_path(args.eman2_boxer_exe, "EMAN2_BOXER_EXE", "e2boxer.py")
    proc2d = command_path(args.eman2_proc2d_exe, "EMAN2_PROC2D_EXE", "e2proc2d.py")
    if not boxer.is_file() or not proc2d.is_file():
        raise FileNotFoundError(f"EMAN2 executables unavailable: boxer={boxer}, proc2d={proc2d}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = manifest_table(root)
    diameter, box = support_diameter(root, payload)
    template_stack = output / "support_templates.mrcs"
    template_info = relion_templates(root / "common", payload, template_stack, int(args.eman2_template_count))

    if args.eman2_disable_support_calibration:
        selected_threshold = float(args.eman2_correlation_threshold)
        calibration = {
            "enabled": False,
            "selection_rule": "fixed --eman2-correlation-threshold",
            "selected_threshold": selected_threshold,
            "query_gt_used": False,
        }
    else:
        update_progress(args.output_root, method, args.dataset_id, "support_threshold_calibration", "running")
        support_inputs = split_mrcs(root, manifest, method, "support")
        threshold_rows: list[dict[str, Any]] = []
        calibration_root = output / "support_threshold_calibration"
        for threshold in parse_eman2_threshold_grid(str(args.eman2_threshold_grid)):
            name = f"threshold_{threshold:.2f}".replace(".", "p")
            project = calibration_root / name / "project"
            prepare_eman2_project(
                project=project,
                sources=support_inputs,
                template_stack=template_stack,
                proc2d=proc2d,
                log_path=calibration_root / name / "convert_templates.log",
                force=args.force,
            )
            run_eman2_autopick(
                boxer=boxer,
                project=project,
                diameter=diameter,
                box=box,
                threads=int(args.eman2_threads),
                threshold=threshold,
                log_path=calibration_root / name / "autopick.log",
            )
            rows, missing = eman2_predictions(project, list(support_inputs))
            if missing:
                raise FileNotFoundError(f"EMAN2 support calibration did not write info boxes for {missing[:5]}")
            threshold_rows.append(
                score_eman2_support_threshold(
                    manifest=manifest,
                    payload=payload,
                    predictions=rows,
                    diameter=diameter,
                    alpha=float(args.alpha),
                    threshold=threshold,
                )
            )
        write_csv(calibration_root / "threshold_sweep.csv", threshold_rows)
        selected = sorted(
            threshold_rows,
            key=lambda row: (
                -float(row["macro_f1"]),
                -float(row["macro_precision"]),
                -float(row["macro_recall"]),
                float(row["threshold"]),
            ),
        )[0]
        selected_threshold = float(selected["threshold"])
        calibration = {
            "enabled": True,
            "selection_rule": (
                "Fixed global EMAN2 auto_local threshold grid; select maximum support-only "
                "macro F1 under gated Hungarian alpha=0.25, then macro precision, then recall."
            ),
            "threshold_grid": parse_eman2_threshold_grid(str(args.eman2_threshold_grid)),
            "selected_threshold": selected_threshold,
            "selected_support_metrics": selected,
            "query_gt_used": False,
            "support_gt_used": True,
            "support_matching_radius_1024": float(args.alpha) * float(diameter),
        }
        write_json(calibration_root / "selected_threshold.json", calibration)

    query_inputs = query_mrcs(root, manifest, method)
    project = output / "query_project"
    prepare_eman2_project(
        project=project,
        sources=query_inputs,
        template_stack=template_stack,
        proc2d=proc2d,
        log_path=output / "convert_templates.log",
        force=args.force,
    )
    update_progress(args.output_root, method, args.dataset_id, "query_inference", "running")
    run_eman2_autopick(
        boxer=boxer,
        project=project,
        diameter=diameter,
        box=box,
        threads=int(args.eman2_threads),
        threshold=selected_threshold,
        log_path=output / "autopick.log",
    )
    rows, missing = eman2_predictions(project, list(query_inputs))
    if missing:
        raise FileNotFoundError(f"EMAN2 did not write info boxes for {missing[:5]}")
    raw_candidates = output / "raw_candidates.tsv"
    write_csv(raw_candidates, rows, ["image_name", "x_coord", "y_coord", "score"])
    prediction_csv = output / "all_predictions.csv"
    write_csv(prediction_csv, original_predictions(pd.DataFrame(rows), manifest), ["micrograph_name", "x", "y", "score"])
    write_json(output / "config.json", {
        "method": "EMAN2 e2boxer auto_local", "template_source": "support-only KMeans class averages",
        "template_info": template_info, "support_micrographs": payload["support_micrographs"],
        "query_micrographs": payload["query_micrographs"], "particle_diameter_1024": diameter,
        "box_size_1024": box, "correlation_threshold": selected_threshold,
        "threshold_selection": calibration["selection_rule"], "support_calibration": calibration,
        "query_gt_used": False,
        "input": "raw 1024 micrographs; no denoising", "denoise_applied": False,
    })
    update_progress(args.output_root, method, args.dataset_id, "hungarian_alpha025", "running")
    run_evaluation(args, root, method, prediction_csv)
    update_progress(args.output_root, method, args.dataset_id, "complete", "complete")


def write_xmipp_pos(path: Path, coordinates: np.ndarray, mic_id: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# XMIPP_STAR_1 *\n#\ndata_header\nloop_\n_pickingMicrographState\nManual\ndata_particles\nloop_\n_itemId\n_enabled\n_xcoor\n_ycoor\n_cost\n_micrographId\n")
        for index, (x, y) in enumerate(coordinates, start=1):
            handle.write(f" {index:06d}   1   {int(round(x))}  {int(round(y))}  1   {mic_id:06d}\n")


def parse_xmipp_pos(path: Path) -> list[tuple[float, float]]:
    results: list[tuple[float, float]] = []
    for raw_line in path.read_text(errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "data_", "loop_", "_")):
            continue
        fields = line.split()
        if len(fields) >= 6:
            try:
                enabled = int(float(fields[1]))
                if enabled < 0:
                    continue
                results.append((float(fields[2]), float(fields[3])))
            except ValueError:
                continue
        elif len(fields) >= 2:
            try:
                results.append((float(fields[0]), float(fields[1])))
            except ValueError:
                continue
    return results


def xmipp_java_runtime(xmipp: Path) -> tuple[Path, Path, Path]:
    """Return Xmipp's JNI jar, native library folder, and Scipion Python lib.

    Xmipp's Java bindings link against both the Xmipp shared libraries and the
    Python runtime shipped with Scipion.  Deriving these paths from the picker
    executable keeps the baseline runnable without relying on a shell profile.
    """
    dist = xmipp.parent.parent
    jar = dist / "bindings" / "java" / "lib" / "XmippJNI.jar"
    native_lib = dist / "lib"
    scipion_root = dist.parents[3]
    scipion_python = scipion_root / ".scipion3" / "bin" / "python"
    if not jar.is_file() or not native_lib.is_dir() or not scipion_python.exists():
        raise FileNotFoundError(
            "Incomplete Xmipp Java runtime: "
            f"jar={jar}, native_lib={native_lib}, scipion_python={scipion_python}"
        )
    bootstrap_lib = scipion_python.resolve().parents[1] / "lib"
    if not bootstrap_lib.is_dir():
        raise FileNotFoundError(f"Scipion Python library directory is missing: {bootstrap_lib}")
    return jar, native_lib, bootstrap_lib


def compile_xmipp_headless_picker(xmipp: Path, output: Path) -> tuple[Path, Path, Path, Path]:
    """Compile the small bridge around Scipion/Xmipp's official JNI picker."""
    jar, native_lib, bootstrap_lib = xmipp_java_runtime(xmipp)
    source = REPO_ROOT / "scripts" / "XmippHeadlessPicker.java"
    classes = output / "xmipp_headless_picker_classes"
    class_file = classes / "XmippHeadlessPicker.class"
    if not source.is_file():
        raise FileNotFoundError(f"Xmipp JNI bridge source is missing: {source}")
    if not class_file.is_file() or class_file.stat().st_mtime < source.stat().st_mtime:
        classes.mkdir(parents=True, exist_ok=True)
        run_command(
            ["javac", "-cp", str(jar), "-d", str(classes), str(source)],
            output / "logs" / "compile_xmipp_headless_picker.log",
        )
    return classes, jar, native_lib, bootstrap_lib


def xmipp_java_env(native_lib: Path, bootstrap_lib: Path, threads: int) -> dict[str, str]:
    library_path = os.pathsep.join(
        value for value in (str(bootstrap_lib), str(native_lib), os.environ.get("LD_LIBRARY_PATH", "")) if value
    )
    return {
        "LD_LIBRARY_PATH": library_path,
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
    }


def write_xmipp_manifest(path: Path, rows: list[tuple[Path, Path]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for first, second in rows:
            handle.write(f"{first.resolve()}\t{second.resolve()}\n")


def parse_xmipp_predictions(path: Path) -> list[tuple[float, float, float]]:
    predictions: list[tuple[float, float, float]] = []
    for raw_line in path.read_text(errors="replace").splitlines():
        fields = raw_line.strip().split("\t")
        if len(fields) != 3:
            continue
        try:
            x, y, score = (float(field) for field in fields)
        except ValueError:
            continue
        if np.isfinite((x, y, score)).all():
            predictions.append((x, y, score))
    return predictions


def run_scipion_xmipp(args: argparse.Namespace, root: Path, payload: dict[str, Any]) -> None:
    """Run Scipion/Xmipp's official supervised automatic picker.

    The public CLI only applies a pre-built picker model.  Scipion's manual
    picking workflow trains through ``PickingClassifier`` instead, so this
    runner invokes that official JNI API via a tiny non-interactive bridge.
    """
    method = "scipion_xmipp"
    output = method_dir(root, method)
    if completed(root, method) and not args.force:
        print(f"{args.dataset_id} Scipion/Xmipp already complete", flush=True)
        return
    xmipp = command_path(args.xmipp_exe, "XMIPP_AUTOPICK_EXE", "xmipp_micrograph_automatic_picking")
    if not xmipp.is_file():
        raise FileNotFoundError(f"Xmipp picker executable unavailable: {xmipp}")
    output.mkdir(parents=True, exist_ok=True)
    classes, jar, native_lib, bootstrap_lib = compile_xmipp_headless_picker(xmipp, output)
    java_env = xmipp_java_env(native_lib, bootstrap_lib, int(args.xmipp_threads))
    manifest = manifest_table(root)
    diameter, _ = support_diameter(root, payload)
    support_dir = output / "support_raw_1024_mrc"
    support_pos = output / "support_pos"
    model_dir = output / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_root = model_dir / "model"
    support_manifest_rows: list[tuple[Path, Path]] = []
    for mic_index, row in enumerate(manifest.loc[manifest["split"] == "support"].itertuples(index=False), start=1):
        mic = support_dir / f"{row.micrograph_name}.mrc"
        image_to_mrc(Path(row.resized_image), mic)
        centers, _ = load_gt_scaled(
            Path(payload["coordinate_dir"]) / f"{row.micrograph_name}.csv",
            float(row.scale_x), float(row.scale_y),
        )
        pos = support_pos / f"{row.micrograph_name}.pos"
        write_xmipp_pos(pos, centers, mic_index)
        support_manifest_rows.append((mic, pos))
        update_progress(args.output_root, method, args.dataset_id, "training", "running", support_micrograph=row.micrograph_name)
    support_manifest = output / "support_manifest.tsv"
    write_xmipp_manifest(support_manifest, support_manifest_rows)
    expected_model = [model_dir / name for name in ("model_svm.txt", "model_pca_model.stk", "model_rotpca_model.stk", "model_particle_avg.xmp")]
    if not all(path.is_file() for path in expected_model):
        run_command(
            [
                "java", f"-Djava.library.path={native_lib}", "-cp", f"{classes}{os.pathsep}{jar}",
                "XmippHeadlessPicker", "train", str(diameter), str(model_root.resolve()), str(support_manifest.resolve()),
                str(int(args.target_size)), str(int(args.target_size)),
            ],
            output / "logs" / "train_five_support.log",
            env=java_env,
        )
    missing_model = [str(path) for path in expected_model if not path.is_file()]
    if missing_model:
        raise RuntimeError("Xmipp did not create the required support-trained model files: " + ", ".join(missing_model))
    inputs = query_mrcs(root, manifest, method)
    update_progress(args.output_root, method, args.dataset_id, "query_inference", "running")
    query_dir = output / "query"
    query_manifest_rows: list[tuple[Path, Path]] = [
        (mic, query_dir / f"{stem}.tsv") for stem, mic in sorted(inputs.items())
    ]
    query_manifest = output / "query_manifest.tsv"
    write_xmipp_manifest(query_manifest, query_manifest_rows)
    if not all(prediction_path.is_file() for _, prediction_path in query_manifest_rows):
        run_command(
            [
                "java", f"-Djava.library.path={native_lib}", "-cp", f"{classes}{os.pathsep}{jar}",
                "XmippHeadlessPicker", "predict", str(diameter), str(model_root.resolve()), str(query_manifest.resolve()),
            ],
            output / "logs" / "query_autopick.log",
            env=java_env,
        )
    rows: list[dict[str, Any]] = []
    for (stem, _), (_, prediction_path) in zip(sorted(inputs.items()), query_manifest_rows):
        if not prediction_path.is_file():
            raise FileNotFoundError(f"Xmipp did not write {prediction_path}")
        for x, y, score in parse_xmipp_predictions(prediction_path):
            rows.append({"image_name": stem, "x_coord": x, "y_coord": y, "score": score})
    raw_candidates = output / "raw_candidates.tsv"
    write_csv(raw_candidates, rows, ["image_name", "x_coord", "y_coord", "score"])
    prediction_csv = output / "all_predictions.csv"
    write_csv(prediction_csv, original_predictions(pd.DataFrame(rows), manifest), ["micrograph_name", "x", "y", "score"])
    write_json(output / "config.json", {
        "method": "Scipion/Xmipp supervised automatic picker", "support_micrographs": payload["support_micrographs"],
        "query_micrographs": payload["query_micrographs"], "particle_diameter_1024": diameter,
        "model_training": "Scipion/Xmipp PickingClassifier.train using five support GT .pos files",
        "inference": "Scipion/Xmipp PickingClassifier.autopick with percent=90",
        "xmipp_jni_jar": str(jar),
        "query_gt_used": False, "input": "raw 1024 micrographs; no denoising", "denoise_applied": False,
    })
    update_progress(args.output_root, method, args.dataset_id, "hungarian_alpha025", "running")
    run_evaluation(args, root, method, prediction_csv)
    update_progress(args.output_root, method, args.dataset_id, "complete", "complete")


def main() -> int:
    args = parse_args()
    lock_dir = args.output_root / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{args.method}_{args.dataset_id}.lock"
    with lock_path.open("w", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        root, payload = prepare_common(args)
        try:
            if args.method == "cryolo":
                run_cryolo(args, root, payload)
            elif args.method == "eman2":
                run_eman2(args, root, payload)
            else:
                run_scipion_xmipp(args, root, payload)
        except Exception as error:
            update_progress(args.output_root, args.method, args.dataset_id, "failed", "failed", error=str(error))
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
