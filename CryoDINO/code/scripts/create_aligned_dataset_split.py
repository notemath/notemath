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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from create_fewshot_dataset_split import crop_center, save_grid, save_patch, write_rows  # noqa: E402
from mine_hard_negatives import image_paths, load_gt_groups  # noqa: E402
from repro.cryomae.reproduce import PAPER_DIAMETERS, load_gray  # noqa: E402


def nearest_distance(point: np.ndarray, gt: np.ndarray | None) -> float:
    if gt is None or len(gt) == 0:
        return float("inf")
    diff = gt - point[None, :]
    return float(np.sqrt((diff * diff).sum(axis=1)).min())


def write_text_list(path: Path, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(values) + "\n")


def symlink_micrographs(stems: list[str], path_by_stem: dict[str, Path], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.iterdir():
        if old.is_symlink() or old.is_file():
            old.unlink()
    for stem in stems:
        target = path_by_stem[stem]
        link = out_dir / target.name
        link.symlink_to(target.resolve())


def infer_empiar(dataset_name: str) -> str:
    digits = "".join(ch for ch in dataset_name if ch.isdigit())
    return digits[:5] if len(digits) >= 5 else dataset_name


def main() -> int:
    parser = argparse.ArgumentParser(description="Create train/support/query split for aligned supervised heatmap runs.")
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--micrograph_dir", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, required=True)
    parser.add_argument("--num_support_micrographs", type=int, default=12)
    parser.add_argument("--num_query_micrographs", type=int, default=12)
    parser.add_argument("--num_positive_exemplars", type=int, default=15)
    parser.add_argument("--num_random_regions", type=int, default=360)
    parser.add_argument("--seed", type=int, default=20260701)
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
    need = args.num_support_micrographs + args.num_query_micrographs
    if len(gt_stems) < need:
        raise ValueError(f"Need at least {need} GT-bearing micrographs, found {len(gt_stems)}")

    shuffled = rng.permutation(gt_stems).tolist()
    support_stems = sorted(shuffled[: args.num_support_micrographs])
    query_stems = sorted(shuffled[args.num_support_micrographs : need])
    heldout = set(support_stems) | set(query_stems)
    train_stems = sorted(stem for stem in gt_stems if stem not in heldout)

    write_text_list(args.output_dir / "train_micrographs.txt", train_stems)
    write_text_list(args.output_dir / "support_micrographs.txt", support_stems)
    write_text_list(args.output_dir / "query_micrographs.txt", query_stems)
    symlink_micrographs(train_stems, path_by_stem, args.output_dir / "train_micrographs")
    symlink_micrographs(support_stems, path_by_stem, args.output_dir / "support_micrographs")
    symlink_micrographs(query_stems, path_by_stem, args.output_dir / "query_micrographs")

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

    summary = {
        "dataset_name": args.dataset_name,
        "dataset_empiar": empiar,
        "protocol": "aligned_supervised_heatmap_train_support_query",
        "num_total_micrographs": len(paths),
        "num_gt_bearing_micrographs": len(gt_stems),
        "num_train_micrographs": len(train_stems),
        "num_support_micrographs": len(support_stems),
        "num_query_micrographs": len(query_stems),
        "num_positive_exemplars": len(positive_rows),
        "num_random_regions": len(random_rows),
        "random_contamination_estimate": float(np.mean([bool(row["possible_particle_contamination"]) for row in random_rows])) if random_rows else 0.0,
        "particle_diameter": diameter,
        "match_radius": diameter * 0.5,
        "patch_size": args.patch_size,
        "window_size": window_size,
        "seed": args.seed,
        "query_gt_used_for_training": False,
        "query_gt_used_for_calibration": False,
    }
    (args.output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
