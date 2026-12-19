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

from create_fewshot_dataset_split import nearest_distance, save_grid, save_patch  # noqa: E402
from create_aligned_dataset_split import symlink_micrographs, write_text_list  # noqa: E402
from mine_hard_negatives import image_paths, load_gt_groups  # noqa: E402
from repro.cryomae.reproduce import PAPER_DIAMETERS, load_gray  # noqa: E402


def write_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def infer_empiar(dataset_name: str) -> str:
    digits = "".join(ch for ch in str(dataset_name) if ch.isdigit())
    return digits[:5] if len(digits) >= 5 else str(dataset_name)


def repo_rel(path: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a 5-GT-micrograph support split using all particles as positive support."
    )
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--micrograph_dir", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, required=True)
    parser.add_argument("--num_support_micrographs", type=int, default=5)
    parser.add_argument(
        "--num_validation_micrographs",
        type=int,
        default=0,
        help="Number of GT-bearing micrographs held out from query for validation.",
    )
    parser.add_argument("--num_random_regions", type=int, default=360)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--window-size", type=int, default=0)
    parser.add_argument(
        "--exclude-stems-file",
        type=Path,
        default=None,
        help="Optional newline-delimited micrograph stems that cannot be selected as support.",
    )
    parser.add_argument(
        "--support-stems-file",
        type=Path,
        default=None,
        help=(
            "Optional newline-delimited fixed support stems. When set, no random support "
            "selection is performed."
        ),
    )
    parser.add_argument(
        "--query-stems-file",
        type=Path,
        default=None,
        help=(
            "Optional newline-delimited fixed query stems. This preserves a pre-defined "
            "query set when support stems are selected from a reserved pool."
        ),
    )
    parser.add_argument(
        "--validation-stems-file",
        type=Path,
        default=None,
        help="Optional newline-delimited fixed validation stems selected from the query pool.",
    )
    args = parser.parse_args()

    if int(args.num_validation_micrographs) < 0:
        raise ValueError("--num_validation_micrographs must be non-negative")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    empiar = infer_empiar(args.dataset_name)
    diameter = float(PAPER_DIAMETERS.get(empiar, args.patch_size))
    window_size = int(args.window_size or max(args.patch_size, round(diameter * 1.5)))
    contamination_radius = diameter * 0.5
    rng = np.random.default_rng(int(args.seed))

    paths = image_paths(args.micrograph_dir)
    if not paths:
        raise FileNotFoundError(f"No micrographs found under {args.micrograph_dir}")
    path_by_stem = {path.stem: path for path in paths}
    gt_groups = load_gt_groups(args.gt_dir, empiar)
    excluded_stems: set[str] = set()
    if args.exclude_stems_file is not None:
        if not args.exclude_stems_file.is_file():
            raise FileNotFoundError(f"Support exclusion list does not exist: {args.exclude_stems_file}")
        excluded_stems = {
            line.strip() for line in args.exclude_stems_file.read_text().splitlines() if line.strip()
        }
    gt_stems = sorted(
        stem
        for stem in path_by_stem
        if stem in gt_groups and len(gt_groups[stem]) > 0 and stem not in excluded_stems
    )
    if len(gt_stems) < int(args.num_support_micrographs):
        raise ValueError(
            f"Need {args.num_support_micrographs} GT-bearing support micrographs, found {len(gt_stems)}"
        )

    def read_stems(path: Path, label: str) -> list[str]:
        if not path.is_file():
            raise FileNotFoundError(f"{label} file does not exist: {path}")
        stems = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if len(stems) != len(set(stems)):
            raise ValueError(f"{label} file contains duplicate micrograph stems: {path}")
        return sorted(stems)

    if args.support_stems_file is not None:
        support_stems = read_stems(args.support_stems_file, "Fixed support stems")
        unknown = sorted(set(support_stems) - set(path_by_stem))
        without_gt = sorted(stem for stem in support_stems if stem not in gt_groups or len(gt_groups[stem]) == 0)
        if unknown or without_gt:
            raise ValueError(
                "Fixed support stems must exist as GT-bearing micrographs; "
                f"unknown={unknown}, without_gt={without_gt}"
            )
        if len(support_stems) != int(args.num_support_micrographs):
            raise ValueError(
                f"Expected {args.num_support_micrographs} fixed support micrographs, got {len(support_stems)}"
            )
    else:
        support_stems = sorted(
            rng.choice(gt_stems, size=int(args.num_support_micrographs), replace=False).tolist()
        )
    support_set = set(support_stems)
    if args.query_stems_file is not None:
        query_stems = read_stems(args.query_stems_file, "Fixed query stems")
        unknown = sorted(set(query_stems) - set(path_by_stem))
        without_gt = sorted(stem for stem in query_stems if stem not in gt_groups or len(gt_groups[stem]) == 0)
        overlap = sorted(support_set & set(query_stems))
        if unknown or without_gt or overlap:
            raise ValueError(
                "Fixed query stems must exist, have GT, and be disjoint from support; "
                f"unknown={unknown}, without_gt={without_gt}, overlap={overlap}"
            )
    else:
        query_stems = sorted(stem for stem in gt_stems if stem not in support_set)

    query_set = set(query_stems)
    if args.validation_stems_file is not None:
        validation_stems = read_stems(args.validation_stems_file, "Fixed validation stems")
        unknown = sorted(set(validation_stems) - set(path_by_stem))
        without_gt = sorted(
            stem for stem in validation_stems if stem not in gt_groups or len(gt_groups[stem]) == 0
        )
        overlap_support = sorted(support_set & set(validation_stems))
        outside_query = sorted(set(validation_stems) - query_set)
        if unknown or without_gt or overlap_support or outside_query:
            raise ValueError(
                "Fixed validation stems must be GT-bearing query micrographs and disjoint from support; "
                f"unknown={unknown}, without_gt={without_gt}, overlap_support={overlap_support}, "
                f"outside_query={outside_query}"
            )
        if int(args.num_validation_micrographs) not in {0, len(validation_stems)}:
            raise ValueError(
                "--num_validation_micrographs must be zero or equal the fixed validation count; "
                f"requested={args.num_validation_micrographs}, fixed={len(validation_stems)}"
            )
        validation_selection = "fixed_validation_stems_file"
    elif int(args.num_validation_micrographs) > 0:
        candidates = sorted(query_set)
        if len(candidates) < int(args.num_validation_micrographs):
            raise ValueError(
                f"Need {args.num_validation_micrographs} query micrographs for validation, found {len(candidates)}"
            )
        validation_stems = sorted(
            rng.choice(candidates, size=int(args.num_validation_micrographs), replace=False).tolist()
        )
        validation_selection = "seeded_random_from_query_pool"
    else:
        validation_stems = []
        validation_selection = "disabled"

    validation_set = set(validation_stems)
    query_stems = sorted(query_set - validation_set)
    write_text_list(args.output_dir / "support_micrographs.txt", support_stems)
    write_text_list(args.output_dir / "validation_micrographs.txt", validation_stems)
    write_text_list(args.output_dir / "query_micrographs.txt", query_stems)
    symlink_micrographs(support_stems, path_by_stem, args.output_dir / "support_micrographs")
    symlink_micrographs(validation_stems, path_by_stem, args.output_dir / "validation_micrographs")
    symlink_micrographs(query_stems, path_by_stem, args.output_dir / "query_micrographs")

    image_cache: dict[str, np.ndarray] = {}

    def image_for(stem: str) -> np.ndarray:
        if stem not in image_cache:
            image_cache[stem] = load_gray(path_by_stem[stem])
        return image_cache[stem]

    positive_rows: list[dict[str, Any]] = []
    positive_patch_paths: list[Path] = []
    for stem in support_stems:
        image = image_for(stem)
        for particle_id, (x, y) in enumerate(np.asarray(gt_groups[stem], dtype=np.float32)):
            patch_path = (
                args.output_dir
                / "patches"
                / "positive"
                / f"positive_{len(positive_rows):05d}_{stem}.npy"
            )
            save_patch(patch_path, image, float(x), float(y), window_size, int(args.patch_size))
            positive_patch_paths.append(patch_path)
            positive_rows.append(
                {
                    "micrograph": stem,
                    "micrograph_name": stem,
                    "x": f"{float(x):.3f}",
                    "y": f"{float(y):.3f}",
                    "particle_id": int(particle_id),
                    "support_micrograph_index": int(support_stems.index(stem)),
                    "particle_diameter": f"{diameter:.3f}",
                    "patch_path": repo_rel(patch_path),
                }
            )

    random_rows: list[dict[str, Any]] = []
    random_patch_paths: list[Path] = []
    if int(args.num_random_regions) > 0:
        per_support = int(math.ceil(int(args.num_random_regions) / max(1, len(support_stems))))
        half = window_size / 2.0
        for stem in support_stems:
            image = image_for(stem)
            gt = gt_groups.get(stem)
            h, w = image.shape
            for _ in range(per_support):
                if len(random_rows) >= int(args.num_random_regions):
                    break
                x = float(rng.uniform(half, max(half + 1.0, w - half)))
                y = float(rng.uniform(half, max(half + 1.0, h - half)))
                nearest = nearest_distance(np.asarray([x, y], dtype=np.float32), gt)
                patch_path = (
                    args.output_dir
                    / "patches"
                    / "random"
                    / f"random_{len(random_rows):05d}_{stem}.npy"
                )
                save_patch(patch_path, image, x, y, window_size, int(args.patch_size))
                random_patch_paths.append(patch_path)
                random_rows.append(
                    {
                        "micrograph": stem,
                        "micrograph_name": stem,
                        "x": f"{x:.3f}",
                        "y": f"{y:.3f}",
                        "nearest_gt_distance": f"{nearest:.3f}" if math.isfinite(nearest) else "inf",
                        "possible_particle_contamination": bool(nearest < contamination_radius),
                        "patch_path": repo_rel(patch_path),
                    }
                )

    positive_fields = [
        "micrograph",
        "micrograph_name",
        "x",
        "y",
        "particle_id",
        "support_micrograph_index",
        "particle_diameter",
        "patch_path",
    ]
    random_fields = [
        "micrograph",
        "micrograph_name",
        "x",
        "y",
        "nearest_gt_distance",
        "possible_particle_contamination",
        "patch_path",
    ]
    write_rows(args.output_dir / "positive_exemplars.csv", positive_rows, positive_fields)
    write_rows(args.output_dir / "positive_exemplars_all_particles.csv", positive_rows, positive_fields)
    write_rows(args.output_dir / "random_regions.csv", random_rows, random_fields)
    save_grid(positive_patch_paths, args.output_dir / "positive_exemplars_grid.png", max_patches=100)
    save_grid(random_patch_paths, args.output_dir / "random_regions_grid.png", max_patches=100)

    summary = {
        "dataset_name": args.dataset_name,
        "dataset_empiar": empiar,
        "protocol": "five_gt_micrographs_all_particles_support_optional_validation",
        "seed": int(args.seed),
        "num_total_micrographs": len(paths),
        "num_gt_bearing_micrographs": len(gt_stems),
        "num_support_micrographs": len(support_stems),
        "support_micrographs": support_stems,
        "num_train_micrographs": len(support_stems),
        "train_micrographs": support_stems,
        "support_selection": (
            "fixed_support_stems_file" if args.support_stems_file is not None else "seeded_random_gt_micrographs"
        ),
        "query_selection": (
            "fixed_query_stems_file" if args.query_stems_file is not None else "all_remaining_gt_micrographs"
        ),
        "num_excluded_support_micrographs": len(excluded_stems),
        "excluded_support_micrographs": sorted(excluded_stems),
        "num_query_micrographs": len(query_stems),
        "num_validation_micrographs": len(validation_stems),
        "validation_micrographs": validation_stems,
        "validation_selection": validation_selection,
        "num_positive_exemplars": len(positive_rows),
        "positive_exemplar_source": "all_gt_particles_in_support_micrographs",
        "num_random_regions": len(random_rows),
        "random_region_source": "support_micrographs_uniform_random" if random_rows else "disabled_positive_only",
        "random_contamination_estimate": float(
            np.mean([bool(row["possible_particle_contamination"]) for row in random_rows])
        )
        if random_rows
        else None,
        "particle_diameter": diameter,
        "match_radius": contamination_radius,
        "patch_size": int(args.patch_size),
        "window_size": window_size,
        "query_gt_used_for_support_selection": False,
        "query_gt_used_for_parameter_selection": False,
        "query_gt_used_for_final_evaluation_only": True,
    }
    (args.output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
