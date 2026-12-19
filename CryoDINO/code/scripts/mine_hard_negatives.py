#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from repro.cryomae.reproduce import (  # noqa: E402
    PAPER_DIAMETERS,
    PRETRAIN_IMAGE_EXTENSIONS,
    RunConfig,
    config_from_dict,
    distance_nms,
    effective_window_size,
    load_gray,
    load_model_from_checkpoint,
    prepare_region,
    sliding_patches,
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


def runtime_config(config: dict[str, Any], checkpoint: Path, output_dir: Path, pooling: str) -> RunConfig:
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
    if "empiar" not in base:
        raise ValueError("Could not infer empiar from config/checkpoint")
    if "data_root" not in base:
        raise ValueError("Config must define data_root")
    base["output_dir"] = str(output_dir)
    base["feature_pool"] = pooling
    cfg = config_from_dict(base)
    cfg.device = str(config.get("device", cfg.device))
    cfg.pick_workers = 1
    return cfg


def image_paths(path: Path) -> list[Path]:
    require_path(path, "micrograph_dir")
    if path.is_file():
        return [path]
    return sorted(
        p
        for p in path.rglob("*")
        if p.is_file() and p.suffix.lower() in PRETRAIN_IMAGE_EXTENSIONS
    )


def parse_star_groups(path: Path) -> dict[str, list[list[float]]]:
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
        return {}
    idx = {h: i for i, h in enumerate(headers)}
    x_key = next((k for k in ("_rlnCoordinateX", "_rlnOriginX") if k in idx), None)
    y_key = next((k for k in ("_rlnCoordinateY", "_rlnOriginY") if k in idx), None)
    if x_key is None or y_key is None:
        return {}
    mic_key = next((k for k in ("_rlnMicrographName", "_rlnMicrographMovieName") if k in idx), None)
    groups: dict[str, list[list[float]]] = {}
    for row in rows:
        stem = Path(row[idx[mic_key]]).stem if mic_key is not None else path.stem
        groups.setdefault(stem, []).append([float(row[idx[x_key]]), float(row[idx[y_key]])])
    return groups


def parse_csv_groups(path: Path) -> dict[str, list[list[float]]]:
    table = pd.read_csv(path)
    x_col = next((c for c in ("x", "X-Coordinate", "CoordinateX", "rlnCoordinateX") if c in table.columns), None)
    y_col = next((c for c in ("y", "Y-Coordinate", "CoordinateY", "rlnCoordinateY") if c in table.columns), None)
    if x_col is None or y_col is None:
        return {}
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
    groups: dict[str, list[list[float]]] = {}
    for row in table.to_dict("records"):
        stem = path.stem
        if mic_col is not None:
            stem = Path(str(row.get(mic_col, ""))).stem
            if not stem:
                stem = path.stem
        groups.setdefault(stem, []).append([float(row[x_col]), float(row[y_col])])
    return groups


def load_gt_groups(path: Path, empiar: str) -> dict[str, np.ndarray]:
    require_path(path, "gt_dir")
    files: list[Path]
    if path.is_file():
        files = [path]
    else:
        preferred = path / f"empiar-{empiar}_particles_selected.csv"
        files = [preferred] if preferred.exists() else sorted(path.glob("*.csv")) + sorted(path.glob("*.star"))
    merged: dict[str, list[list[float]]] = {}
    for file_path in files:
        groups = parse_star_groups(file_path) if file_path.suffix.lower() == ".star" else parse_csv_groups(file_path)
        for stem, coords in groups.items():
            merged.setdefault(stem, []).extend(coords)
    return {stem: np.asarray(coords, dtype=np.float32) for stem, coords in merged.items()}


def display_image(arr: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    scaled = (arr - lo) / (hi - lo + 1e-6)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def tensor_to_display(patch: torch.Tensor) -> np.ndarray:
    arr = patch.detach().cpu().float().squeeze().numpy()
    return display_image(arr)


def crop_inside(image_shape: tuple[int, int], x: float, y: float, size: int) -> bool:
    half = size // 2
    cx, cy = int(round(x)), int(round(y))
    return cx - half >= 0 and cy - half >= 0 and cx - half + size <= image_shape[1] and cy - half + size <= image_shape[0]


def nearest_distances(coords: np.ndarray, gt: np.ndarray) -> np.ndarray:
    if len(coords) == 0:
        return np.empty((0,), dtype=np.float32)
    if len(gt) == 0:
        return np.full((len(coords),), np.inf, dtype=np.float32)
    diff = coords[:, None, :] - gt[None, :, :]
    return np.sqrt((diff * diff).sum(axis=2)).min(axis=1).astype(np.float32)


def patch_quality(patch: torch.Tensor) -> dict[str, float | str]:
    arr = patch.detach().cpu().float().squeeze().numpy().astype(np.float32, copy=False)
    disp = display_image(arr)
    border = max(2, arr.shape[0] // 12)
    edge_mask = np.zeros_like(disp, dtype=bool)
    edge_mask[:border, :] = True
    edge_mask[-border:, :] = True
    edge_mask[:, :border] = True
    edge_mask[:, -border:] = True
    p01, p99 = np.percentile(arr, [1, 99])
    black_ratio = float((disp <= 5).mean())
    edge_ratio = float((disp[edge_mask] <= 5).mean())
    std = float(arr.std())
    artifact = "normal"
    if std < 0.05 or black_ratio > 0.45 or edge_ratio > 0.65 or float(p99 - p01) < 0.1:
        artifact = "artifact_extreme"
    elif black_ratio > 0.2 or edge_ratio > 0.4:
        artifact = "artifact_edge_or_dark"
    return {
        "patch_mean": float(arr.mean()),
        "patch_std": std,
        "patch_percentile_1": float(p01),
        "patch_percentile_99": float(p99),
        "black_pixel_ratio": black_ratio,
        "edge_mask_ratio": edge_ratio,
        "artifact_type": artifact,
    }


def diverse_sample_indices(indices: np.ndarray, scores: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if len(indices) <= limit:
        return indices
    order = indices[np.argsort(-scores[indices])]
    split = max(1, len(order) // 2)
    high = order[:split]
    medium = order[split:]
    high_n = min(len(high), max(1, limit // 2))
    med_n = min(len(medium), limit - high_n)
    if med_n < limit - high_n and high_n < len(high):
        high_n = min(len(high), high_n + (limit - high_n - med_n))
    chosen: list[np.ndarray] = []
    if high_n > 0:
        chosen.append(rng.choice(high, size=high_n, replace=False))
    if med_n > 0:
        chosen.append(rng.choice(medium, size=med_n, replace=False))
    if not chosen:
        return order[:limit]
    sampled = np.concatenate(chosen)
    return sampled[np.argsort(-scores[sampled])]


@torch.no_grad()
def score_micrograph(model: torch.nn.Module, image: np.ndarray, cfg: RunConfig) -> tuple[np.ndarray, np.ndarray]:
    coords, patches = sliding_patches(
        image,
        effective_window_size(cfg),
        cfg.crop_size,
        cfg.stride,
        cfg.normalize_mode,
        circular_mask=cfg.circular_mask,
        circular_mask_radius_factor=cfg.circular_mask_radius_factor,
    )
    device = next(model.parameters()).device
    ref_feat = getattr(score_micrograph, "exemplar_features")
    scores = []
    for start in range(0, len(patches), max(1, cfg.inference_batch)):
        batch = patches[start : start + max(1, cfg.inference_batch)].to(device)
        feat = model.features(batch)
        sim = feat @ ref_feat.T
        scores.append(sim.max(dim=1).values.cpu().numpy())
    return np.asarray(coords, dtype=np.float32), np.concatenate(scores).astype(np.float32)


def save_patch_grid(patch_paths: list[Path], out_path: Path, max_patches: int = 100) -> None:
    selected = patch_paths[:max_patches]
    if not selected:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = int(math.ceil(math.sqrt(len(selected))))
    rows = int(math.ceil(len(selected) / cols))
    cell = 112
    canvas = Image.new("RGB", (cols * cell, rows * cell), "white")
    font = ImageFont.load_default()
    for idx, path in enumerate(selected):
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        image = Image.fromarray(display_image(arr), mode="L").resize((cell, cell), Image.Resampling.BILINEAR).convert("RGB")
        draw = ImageDraw.Draw(image)
        cx = cy = cell // 2
        span = cell // 16
        draw.line((cx - span, cy, cx + span, cy), fill=(255, 0, 0), width=2)
        draw.line((cx, cy - span, cx, cy + span), fill=(255, 0, 0), width=2)
        draw.text((3, 3), str(idx), fill=(255, 255, 0), font=font)
        canvas.paste(image, ((idx % cols) * cell, (idx // cols) * cell))
    canvas.save(out_path)


def save_overlay(image: np.ndarray, gt: np.ndarray, hard_neg: np.ndarray, out_path: Path) -> None:
    base = Image.fromarray(display_image(image), mode="L").convert("RGB")
    w0, h0 = base.size
    base.thumbnail((1600, 1600), Image.Resampling.BILINEAR)
    sx = base.size[0] / w0
    sy = base.size[1] / h0
    draw = ImageDraw.Draw(base)
    for x, y in gt:
        r = 4
        draw.ellipse((x * sx - r, y * sy - r, x * sx + r, y * sy + r), outline=(0, 255, 0), width=2)
    for x, y in hard_neg:
        r = 5
        draw.line((x * sx - r, y * sy, x * sx + r, y * sy), fill=(255, 0, 0), width=2)
        draw.line((x * sx, y * sy - r, x * sx, y * sy + r), fill=(255, 0, 0), width=2)
    draw.text((8, 8), "red=hard negative, green=GT", fill=(255, 255, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base.save(out_path)


def write_metadata(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "micrograph_name",
                "x",
                "y",
                "score",
                "nearest_gt_distance",
                "patch_path",
                "patch_mean",
                "patch_std",
                "patch_percentile_1",
                "patch_percentile_99",
                "black_pixel_ratio",
                "edge_mask_ratio",
                "artifact_type",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_progress(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine high-scoring false positives as CryoDINO hard negatives.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--micrograph_dir", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--pooling", default="cls", choices=["cls"])
    parser.add_argument("--top-k-per-micrograph", type=int, default=200)
    parser.add_argument("--candidate-percentile", type=float, default=98.0)
    parser.add_argument("--ignore-radius", type=float, default=0.0)
    parser.add_argument("--nms-radius", type=float, default=0.0)
    parser.add_argument("--diversity-seed", type=int, default=0)
    parser.add_argument("--limit-micrographs", type=int, default=0)
    parser.add_argument("--debug-output-dir", type=Path, default=Path("outputs/hard_negative_debug"))
    args = parser.parse_args()

    config = load_config(args.config)
    checkpoint = resolve_checkpoint(args.checkpoint)
    cfg = runtime_config(config, checkpoint, args.output_dir, args.pooling)
    model, cfg, ref, exemplar_coords = load_model_from_checkpoint(checkpoint, cfg)
    model.eval()

    from repro.cryomae.reproduce import CryoPPP, exemplar_features

    dataset = CryoPPP(Path(cfg.data_root), cfg.empiar)
    score_micrograph.exemplar_features = exemplar_features(model, dataset, ref, exemplar_coords, cfg)

    paths = image_paths(args.micrograph_dir)
    if args.limit_micrographs > 0:
        paths = paths[: args.limit_micrographs]
    if not paths:
        raise FileNotFoundError(f"No micrographs found under {args.micrograph_dir}")
    gt_groups = load_gt_groups(args.gt_dir, cfg.empiar)
    if not gt_groups:
        raise ValueError(f"No GT coordinates found under {args.gt_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    diameter = float(PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size))
    ignore_radius = args.ignore_radius if args.ignore_radius > 0 else diameter * 0.75
    nms_radius = args.nms_radius if args.nms_radius > 0 else diameter * 0.75
    window_size = effective_window_size(cfg)
    rng = np.random.default_rng(args.diversity_seed)
    rows: list[dict[str, Any]] = []
    patch_paths: list[Path] = []
    debug_image: np.ndarray | None = None
    debug_gt: np.ndarray | None = None
    debug_hard: list[list[float]] = []
    progress_path = args.output_dir / "hard_negative_progress.json"
    write_progress(
        progress_path,
        {
            "status": "running",
            "completed_micrographs": 0,
            "total_micrographs": len(paths),
            "saved_patches": 0,
            "current_micrograph": "",
        },
    )

    for micrograph_index, path in enumerate(tqdm(paths, desc="mining hard negatives"), start=1):
        stem = path.stem
        write_progress(
            progress_path,
            {
                "status": "running",
                "completed_micrographs": micrograph_index - 1,
                "total_micrographs": len(paths),
                "saved_patches": len(rows),
                "current_micrograph": stem,
            },
        )
        gt = gt_groups.get(stem)
        if gt is None:
            matches = [coords for gt_stem, coords in gt_groups.items() if stem in gt_stem or gt_stem in stem]
            gt = matches[0] if matches else None
        if gt is None or len(gt) == 0:
            print(f"Warning: no GT for {stem}; skipping", flush=True)
            continue
        image = load_gray(path)
        coords, scores = score_micrograph(model, image, cfg)
        pct = args.candidate_percentile * 100.0 if args.candidate_percentile <= 1.0 else args.candidate_percentile
        candidate_threshold = float(np.percentile(scores, np.clip(pct, 0.0, 100.0)))
        candidate_idx = np.where(scores >= candidate_threshold)[0]
        if len(candidate_idx) == 0:
            continue
        cand_coords = coords[candidate_idx]
        nearest = nearest_distances(cand_coords, gt)
        fp_candidate_idx = candidate_idx[nearest > ignore_radius]
        if len(fp_candidate_idx) == 0:
            continue
        inside_mask = np.asarray(
            [crop_inside(image.shape, float(coords[idx, 0]), float(coords[idx, 1]), window_size) for idx in fp_candidate_idx],
            dtype=bool,
        )
        fp_candidate_idx = fp_candidate_idx[inside_mask]
        if len(fp_candidate_idx) == 0:
            continue
        keep = distance_nms(coords[fp_candidate_idx], scores[fp_candidate_idx], nms_radius)
        nms_idx = fp_candidate_idx[keep]
        order = diverse_sample_indices(nms_idx, scores, args.top_k_per_micrograph, rng)
        saved_for_micrograph = 0
        micrograph_hard: list[list[float]] = []
        for idx in order:
            distance = float(nearest_distances(coords[[idx]], gt)[0])
            x, y = float(coords[idx, 0]), float(coords[idx, 1])
            patch = prepare_region(
                image,
                x,
                y,
                window_size,
                cfg.crop_size,
                cfg.normalize_mode,
                circular_mask=cfg.circular_mask,
                circular_mask_radius_factor=cfg.circular_mask_radius_factor,
            )
            patch_name = f"{stem}_hn{saved_for_micrograph:04d}_x{int(round(x))}_y{int(round(y))}.npy"
            patch_path = args.output_dir / patch_name
            patch_arr = patch.detach().cpu().numpy().astype(np.float32)
            np.save(patch_path, patch_arr)
            row = {
                "micrograph_name": stem,
                "x": x,
                "y": y,
                "score": float(scores[idx]),
                "nearest_gt_distance": distance,
                "patch_path": patch_name,
            }
            row.update(patch_quality(patch))
            rows.append(row)
            patch_paths.append(patch_path)
            micrograph_hard.append([x, y])
            saved_for_micrograph += 1
        if debug_image is None and micrograph_hard:
            debug_image = image
            debug_gt = gt
            debug_hard = micrograph_hard
        write_progress(
            progress_path,
            {
                "status": "running",
                "completed_micrographs": micrograph_index,
                "total_micrographs": len(paths),
                "saved_patches": len(rows),
                "current_micrograph": stem,
            },
        )

    write_metadata(args.output_dir / "hard_negative_metadata.csv", rows)
    if debug_image is not None and debug_gt is not None:
        save_overlay(debug_image, debug_gt, np.asarray(debug_hard, dtype=np.float32), args.debug_output_dir / "hard_negatives_overlay.png")
        save_overlay(debug_image, debug_gt, np.asarray(debug_hard, dtype=np.float32), args.debug_output_dir / "hard_negatives_overlay_filtered.png")
    save_patch_grid(patch_paths, args.debug_output_dir / "hard_negative_patches_grid.png")
    save_patch_grid(patch_paths, args.debug_output_dir / "hard_negative_patches_grid_filtered.png")
    write_progress(
        progress_path,
        {
            "status": "done",
            "completed_micrographs": len(paths),
            "total_micrographs": len(paths),
            "saved_patches": len(rows),
            "current_micrograph": "",
        },
    )

    print("Hard negative mining summary")
    print(f"- checkpoint: {checkpoint}")
    print(f"- micrographs scanned: {len(paths)}")
    print(f"- patches saved: {len(rows)}")
    print(f"- ignore_radius: {ignore_radius:.2f}")
    print(f"- nms_radius: {nms_radius:.2f}")
    print(f"- metadata: {args.output_dir / 'hard_negative_metadata.csv'}")
    print(f"- debug outputs: {args.debug_output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
