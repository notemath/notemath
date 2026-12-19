from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from repro.cryomae.reproduce import (  # noqa: E402
    CryoPPP,
    PAPER_DIAMETERS,
    RunConfig,
    auto_threshold,
    center_box_iou,
    config_from_dict,
    distance_nms,
    hard_negative_penalty,
    local_maxima_indices,
    nms,
)


def require_path(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def load_config(path: Path) -> dict[str, Any]:
    require_path(path, "config")
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(path.read_text()) or {}
    elif path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
    else:
        raise ValueError(f"Unsupported config format {path.suffix!r}; use .yaml/.yml/.json")
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping, got {type(data).__name__}")
    return data


def resolve_checkpoint(value: str | Path | None) -> Path:
    if not value:
        raise ValueError("checkpoint must point to model.pt, a run directory, or a latest_*.txt marker")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    require_path(path, "checkpoint")
    if path.suffix == ".txt":
        target = Path(path.read_text().strip()).expanduser()
        if not target.is_absolute():
            target = REPO_ROOT / target
        path = target / "model.pt" if target.is_dir() else target
    elif path.is_dir():
        path = path / "model.pt"
    return require_path(path, "checkpoint model")


def nested_config(config: dict[str, Any], section: str) -> dict[str, Any]:
    value = config.get(section, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"config field {section!r} must be a mapping")
    return value


def runtime_config(config: dict[str, Any], checkpoint: Path, output_dir: Path) -> RunConfig:
    ckpt = torch.load(checkpoint, map_location="cpu")
    base = dict(ckpt.get("config", {}))
    base.update({key: value for key, value in config.items() if key in RunConfig.__dataclass_fields__})
    data_cfg = nested_config(config, "data")
    train_cfg = nested_config(config, "train")
    infer_cfg = nested_config(config, "infer")
    for key in ("hard_negative_dir", "use_hard_negatives"):
        if key in data_cfg:
            base[key] = data_cfg[key]
    for key in (
        "hard_negative_per_batch",
        "hard_negative_loss_weight",
        "use_hard_negative_margin_loss",
        "hard_negative_margin",
    ):
        if key in train_cfg:
            base[key] = train_cfg[key]
    for key in (
        "use_hard_negative_penalty",
        "lambda_hard",
        "hard_negative_prototype_source",
        "hard_negative_penalty_mode",
        "hard_negative_prototypes_path",
        "hard_negative_softmax_temperature",
        "threshold_method",
        "threshold_percentile",
        "threshold_topk",
        "fixed_threshold",
    ):
        if key in infer_cfg:
            base[key] = infer_cfg[key]
    if "percentile" in infer_cfg and "threshold_percentile" not in infer_cfg:
        base["threshold_percentile"] = infer_cfg["percentile"]
    if "topk" in infer_cfg and "threshold_topk" not in infer_cfg:
        base["threshold_topk"] = infer_cfg["topk"]
    if "temperature" in infer_cfg and "hard_negative_softmax_temperature" not in infer_cfg:
        base["hard_negative_softmax_temperature"] = infer_cfg["temperature"]
    if "empiar" not in base:
        raise ValueError("Could not infer empiar from config/checkpoint")
    if "data_root" not in base:
        raise ValueError("Config must define data_root")
    base["output_dir"] = str(output_dir)
    cfg = config_from_dict(base)
    cfg.device = str(config.get("device", cfg.device))
    cfg.pick_workers = 1
    return cfg


def parse_star(path: Path, stem: str | None = None) -> np.ndarray:
    headers: list[str] = []
    rows: list[list[str]] = []
    in_loop = False
    for raw in path.read_text(errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == "loop_":
            in_loop = True
            headers = []
            rows = []
            continue
        if in_loop and line.startswith("_"):
            headers.append(line.split()[0])
            continue
        if in_loop and headers:
            parts = line.split()
            if len(parts) >= len(headers):
                rows.append(parts[: len(headers)])
    if not headers or not rows:
        raise ValueError(f"No STAR loop rows found in {path}")
    idx = {h: i for i, h in enumerate(headers)}
    x_key = next((k for k in ("_rlnCoordinateX", "_rlnOriginX") if k in idx), None)
    y_key = next((k for k in ("_rlnCoordinateY", "_rlnOriginY") if k in idx), None)
    if x_key is None or y_key is None:
        raise ValueError(f"STAR file {path} lacks coordinate columns")
    mic_key = next((k for k in ("_rlnMicrographName", "_rlnMicrographMovieName") if k in idx), None)
    coords = []
    for row in rows:
        if stem is not None and mic_key is not None:
            mic_stem = Path(row[idx[mic_key]]).stem
            if mic_stem != stem and stem not in mic_stem:
                continue
        coords.append([float(row[idx[x_key]]), float(row[idx[y_key]])])
    return np.asarray(coords, dtype=np.float32)


def load_gt(gt_path: Path | None, dataset: CryoPPP, stem: str) -> np.ndarray | None:
    if gt_path is None:
        return dataset.grouped.get(stem)
    require_path(gt_path, "GT")
    if gt_path.suffix.lower() == ".star":
        return parse_star(gt_path, stem)
    if gt_path.suffix.lower() != ".csv":
        raise ValueError(f"Unsupported GT format {gt_path.suffix!r}; use .star or .csv")
    table = pd.read_csv(gt_path)
    mic_col = next(
        (
            c
            for c in (
                "micrograph",
                "Micrographs Filename",
                "MicrographName",
                "rlnMicrographName",
                "_rlnMicrographName",
            )
            if c in table.columns
        ),
        None,
    )
    if mic_col is not None:
        table = table[
            table[mic_col].map(lambda value: Path(str(value)).stem == stem or stem in Path(str(value)).stem)
        ]
    x_col = next((c for c in ("x", "X-Coordinate", "CoordinateX", "rlnCoordinateX") if c in table.columns), None)
    y_col = next((c for c in ("y", "Y-Coordinate", "CoordinateY", "rlnCoordinateY") if c in table.columns), None)
    if x_col is None or y_col is None:
        raise ValueError(f"CSV GT {gt_path} lacks x/y coordinate columns")
    return table[[x_col, y_col]].to_numpy(dtype=np.float32)


def display_image(arr: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    scaled = (arr - lo) / (hi - lo + 1e-6)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def save_score_map(coords: np.ndarray, scores: np.ndarray, out_path: Path, title: str | None = None) -> None:
    xs = sorted({int(x) for x in coords[:, 0]})
    ys = sorted({int(y) for y in coords[:, 1]})
    grid = np.full((len(ys), len(xs)), np.nan, dtype=np.float32)
    xi = {x: i for i, x in enumerate(xs)}
    yi = {y: i for i, y in enumerate(ys)}
    for (x, y), score in zip(coords, scores):
        grid[yi[int(y)], xi[int(x)]] = score
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    im = ax.imshow(grid, cmap="magma")
    ax.set_title(title or out_path.stem)
    ax.axis("off")
    fig.colorbar(im, ax=ax)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_overlay(image: np.ndarray, pred: np.ndarray, gt: np.ndarray | None, out_path: Path) -> None:
    base = Image.fromarray(display_image(image), mode="L").convert("RGB")
    w0, h0 = base.size
    base.thumbnail((1600, 1600), Image.Resampling.BILINEAR)
    sx = base.size[0] / w0
    sy = base.size[1] / h0
    draw = ImageDraw.Draw(base)
    if gt is not None:
        for x, y in gt:
            r = 4
            draw.ellipse((x * sx - r, y * sy - r, x * sx + r, y * sy + r), outline=(0, 255, 0), width=2)
    for x, y in pred:
        r = 4
        draw.line((x * sx - r, y * sy, x * sx + r, y * sy), fill=(255, 0, 0), width=2)
        draw.line((x * sx, y * sy - r, x * sx, y * sy + r), fill=(255, 0, 0), width=2)
    draw.text((8, 8), "red=prediction, green=GT", fill=(255, 255, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base.save(out_path)


def nearest_distances(coords: np.ndarray, gt: np.ndarray) -> np.ndarray:
    if len(coords) == 0:
        return np.empty((0,), dtype=np.float32)
    if gt is None or len(gt) == 0:
        return np.full((len(coords),), np.inf, dtype=np.float32)
    diff = coords[:, None, :] - gt[None, :, :]
    return np.sqrt((diff * diff).sum(axis=2)).min(axis=1).astype(np.float32)


def predictions_for_scores(coords: np.ndarray, scores: np.ndarray, cfg: RunConfig) -> tuple[np.ndarray, np.ndarray, float]:
    diameter = float(PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size))
    threshold = auto_threshold(
        scores,
        cfg.threshold_method,
        cfg.threshold_quantile,
        cfg.threshold_search_fraction,
        percentile=cfg.threshold_percentile,
        topk=cfg.threshold_topk,
        fixed_threshold=cfg.fixed_threshold,
    )
    selected = np.where(scores >= threshold)[0]
    if cfg.local_maxima:
        local = set(local_maxima_indices(coords, scores).tolist())
        selected = np.array([idx for idx in selected if int(idx) in local], dtype=np.int64)
    if cfg.suppression_method == "box":
        keep = nms(coords[selected], scores[selected], diameter, cfg.nms_iou)
    elif cfg.suppression_method == "distance":
        keep = distance_nms(coords[selected], scores[selected], diameter * cfg.nms_distance_factor)
    elif cfg.suppression_method == "none":
        keep = np.arange(len(selected), dtype=np.int64)
    else:
        raise ValueError(f"Unknown suppression method: {cfg.suppression_method}")
    selected = selected[keep]
    return coords[selected], scores[selected], float(threshold)


def evaluate_predictions(pred: np.ndarray, gt: np.ndarray | None, diameter: float) -> dict[str, float]:
    if gt is None:
        return {"tp": np.nan, "fp": np.nan, "fn": np.nan, "precision": np.nan, "recall": np.nan, "f1": np.nan}
    matched = np.zeros(len(gt), dtype=bool)
    tp = fp = 0
    if len(pred) and len(gt):
        ious = center_box_iou(pred.astype(np.float32), gt.astype(np.float32), diameter)
        for i in range(len(pred)):
            best = int(np.argmax(np.where(matched, -1.0, ious[i])))
            if not matched[best] and ious[i, best] >= 0.5:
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


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_particles(stem: str, coords: np.ndarray, scores: np.ndarray, threshold: float, out_csv: Path, out_star: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["micrograph", "x", "y", "score", "threshold"])
        writer.writeheader()
        for (x, y), score in zip(coords, scores):
            writer.writerow({"micrograph": stem, "x": float(x), "y": float(y), "score": float(score), "threshold": threshold})
    with out_star.open("w") as handle:
        handle.write("data_particles\n\nloop_\n")
        handle.write("_rlnMicrographName #1\n_rlnCoordinateX #2\n_rlnCoordinateY #3\n_rlnAutopickFigureOfMerit #4\n")
        for (x, y), score in zip(coords, scores):
            handle.write(f"{stem}.mrc {float(x):.3f} {float(y):.3f} {float(score):.6f}\n")


def threshold_variants(base_cfg: RunConfig) -> list[tuple[str, RunConfig]]:
    return [
        ("percentile_99_0", replace(base_cfg, threshold_method="percentile", threshold_percentile=99.0)),
        ("percentile_99_2", replace(base_cfg, threshold_method="percentile", threshold_percentile=99.2)),
        ("percentile_99_5", replace(base_cfg, threshold_method="percentile", threshold_percentile=99.5)),
        ("percentile_99_8", replace(base_cfg, threshold_method="percentile", threshold_percentile=99.8)),
        ("topk_30", replace(base_cfg, threshold_method="topk", threshold_topk=30)),
        ("topk_60", replace(base_cfg, threshold_method="topk", threshold_topk=60)),
        ("topk_100", replace(base_cfg, threshold_method="topk", threshold_topk=100)),
        ("knn", replace(base_cfg, threshold_method="knn")),
    ]


def penalty_from_features(feat: torch.Tensor, hard_ref: torch.Tensor | None, cfg: RunConfig) -> torch.Tensor | None:
    if hard_ref is None:
        return None
    return hard_negative_penalty(feat, hard_ref, cfg)
