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
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from mine_hard_negatives import image_paths, load_gt_groups  # noqa: E402
from repro.cryomae.reproduce import PAPER_DIAMETERS, load_gray, resize_region  # noqa: E402


def write_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def display_image(arr: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    return np.clip((arr - lo) / (hi - lo + 1e-6) * 255.0, 0, 255).astype(np.uint8)


def crop_center(image: np.ndarray, x: float, y: float, size: int) -> np.ndarray:
    half = size // 2
    cx, cy = int(round(float(x))), int(round(float(y)))
    x0, y0 = cx - half, cy - half
    x1, y1 = x0 + size, y0 + size
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - image.shape[1]), max(0, y1 - image.shape[0])
    if pad_l or pad_t or pad_r or pad_b:
        image = np.pad(image, ((pad_t, pad_b), (pad_l, pad_r)), mode="edge")
        x0 += pad_l
        x1 += pad_l
        y0 += pad_t
        y1 += pad_t
    return image[y0:y1, x0:x1].astype(np.float32, copy=False)


def nearest_distance(point: np.ndarray, gt: np.ndarray | None) -> float:
    if gt is None or len(gt) == 0:
        return float("inf")
    diff = gt - point[None, :]
    return float(np.sqrt((diff * diff).sum(axis=1)).min())


def save_patch(path: Path, image: np.ndarray, x: float, y: float, window_size: int, output_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    patch = crop_center(image, x, y, window_size)
    patch = resize_region(patch, output_size)
    np.save(path, patch.astype(np.float32))


def save_grid(patch_paths: list[Path], out_path: Path, max_patches: int = 100) -> None:
    selected = patch_paths[:max_patches]
    if not selected:
        return
    cols = int(math.ceil(math.sqrt(len(selected))))
    rows = int(math.ceil(len(selected) / cols))
    cell = 112
    canvas = Image.new("RGB", (cols * cell, rows * cell), "white")
    font = ImageFont.load_default()
    for idx, path in enumerate(selected):
        patch = np.load(path).astype(np.float32)
        tile = Image.fromarray(display_image(patch), mode="L").resize((cell, cell), Image.Resampling.BILINEAR).convert("RGB")
        draw = ImageDraw.Draw(tile)
        cx = cy = cell // 2
        span = cell // 14
        draw.line((cx - span, cy, cx + span, cy), fill=(255, 0, 0), width=2)
        draw.line((cx, cy - span, cx, cy + span), fill=(255, 0, 0), width=2)
        draw.text((3, 3), str(idx), fill=(255, 255, 0), font=font)
        canvas.paste(tile, ((idx % cols) * cell, (idx // cols) * cell))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def infer_empiar(dataset_name: str) -> str:
    digits = "".join(ch for ch in dataset_name if ch.isdigit())
    return digits[:5] if len(digits) >= 5 else dataset_name


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a leakage-safe few-shot split and support samples.")
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--micrograph_dir", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, required=True)
    parser.add_argument("--num_support_micrographs", type=int, default=3)
    parser.add_argument("--num_positive_exemplars", type=int, default=15)
    parser.add_argument("--num_random_regions", type=int, default=360)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--window-size", type=int, default=0)
    args = parser.parse_args()

    empiar = infer_empiar(args.dataset_name)
    diameter = float(PAPER_DIAMETERS.get(empiar, 172))
    window_size = int(args.window_size or max(args.patch_size, round(diameter * 1.5)))
    contamination_radius = diameter * 0.5
    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    paths = image_paths(args.micrograph_dir)
    if not paths:
        raise FileNotFoundError(f"No micrographs found under {args.micrograph_dir}")
    path_by_stem = {path.stem: path for path in paths}
    gt_groups = load_gt_groups(args.gt_dir, empiar)
    gt_stems = sorted(stem for stem in path_by_stem if stem in gt_groups and len(gt_groups[stem]) > 0)
    if len(gt_stems) < args.num_support_micrographs:
        raise ValueError(
            f"Need at least {args.num_support_micrographs} GT-bearing support micrographs, found {len(gt_stems)}"
        )

    support_stems = sorted(rng.choice(gt_stems, size=args.num_support_micrographs, replace=False).tolist())
    support_set = set(support_stems)
    query_stems = sorted(stem for stem in path_by_stem if stem not in support_set)
    support_query_overlap = sorted(support_set.intersection(query_stems))
    (args.output_dir / "support_micrographs.txt").write_text("\n".join(support_stems) + "\n")
    (args.output_dir / "query_micrographs.txt").write_text("\n".join(query_stems) + "\n")

    image_cache: dict[str, np.ndarray] = {}

    def image_for(stem: str) -> np.ndarray:
        if stem not in image_cache:
            image_cache[stem] = load_gray(path_by_stem[stem])
        return image_cache[stem]

    candidates: list[tuple[str, int, float, float]] = []
    for stem in support_stems:
        for particle_id, (x, y) in enumerate(gt_groups[stem]):
            candidates.append((stem, particle_id, float(x), float(y)))
    if len(candidates) < args.num_positive_exemplars:
        raise ValueError(f"Only {len(candidates)} support particles available, need {args.num_positive_exemplars}")
    chosen_idx = rng.choice(len(candidates), size=args.num_positive_exemplars, replace=False)
    positive_rows: list[dict[str, Any]] = []
    positive_patch_paths: list[Path] = []
    for out_i, idx in enumerate(chosen_idx):
        stem, particle_id, x, y = candidates[int(idx)]
        patch_path = args.output_dir / "patches" / "positive" / f"positive_{out_i:03d}_{stem}.npy"
        save_patch(patch_path, image_for(stem), x, y, window_size, args.patch_size)
        positive_patch_paths.append(patch_path)
        positive_rows.append(
            {
                "micrograph_name": stem,
                "x": f"{x:.3f}",
                "y": f"{y:.3f}",
                "particle_id": particle_id,
                "patch_path": str(patch_path),
            }
        )

    random_rows: list[dict[str, Any]] = []
    random_patch_paths: list[Path] = []
    per_support = int(math.ceil(args.num_random_regions / max(1, len(support_stems))))
    half = window_size / 2.0
    random_count = 0
    for stem in support_stems:
        image = image_for(stem)
        gt = gt_groups.get(stem)
        h, w = image.shape
        for _ in range(per_support):
            if random_count >= args.num_random_regions:
                break
            x = float(rng.uniform(half, max(half + 1.0, w - half)))
            y = float(rng.uniform(half, max(half + 1.0, h - half)))
            nearest = nearest_distance(np.asarray([x, y], dtype=np.float32), gt)
            contaminated = bool(nearest < contamination_radius)
            patch_path = args.output_dir / "patches" / "random" / f"random_{random_count:03d}_{stem}.npy"
            save_patch(patch_path, image, x, y, window_size, args.patch_size)
            random_patch_paths.append(patch_path)
            random_rows.append(
                {
                    "micrograph_name": stem,
                    "x": f"{x:.3f}",
                    "y": f"{y:.3f}",
                    "nearest_gt_distance": f"{nearest:.3f}" if math.isfinite(nearest) else "inf",
                    "possible_particle_contamination": contaminated,
                    "patch_path": str(patch_path),
                }
            )
            random_count += 1

    write_rows(
        args.output_dir / "positive_exemplars.csv",
        positive_rows,
        ["micrograph_name", "x", "y", "particle_id", "patch_path"],
    )
    write_rows(
        args.output_dir / "random_regions.csv",
        random_rows,
        ["micrograph_name", "x", "y", "nearest_gt_distance", "possible_particle_contamination", "patch_path"],
    )
    save_grid(positive_patch_paths, args.output_dir / "positive_exemplars_grid.png")
    save_grid(random_patch_paths, args.output_dir / "random_regions_grid.png")

    contamination = float(np.mean([bool(row["possible_particle_contamination"]) for row in random_rows])) if random_rows else 0.0
    summary = {
        "dataset_name": args.dataset_name,
        "dataset_empiar": empiar,
        "num_total_micrographs": len(paths),
        "num_gt_bearing_micrographs": len(gt_stems),
        "num_support_micrographs": len(support_stems),
        "num_query_micrographs": len(query_stems),
        "num_positive_exemplars": len(positive_rows),
        "num_random_regions": len(random_rows),
        "random_contamination_estimate": contamination,
        "particle_diameter": diameter,
        "match_radius": contamination_radius,
        "random_contamination_radius": contamination_radius,
        "patch_size": args.patch_size,
        "window_size": window_size,
        "seed": args.seed,
        "support_query_overlap": support_query_overlap,
    }
    (args.output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
