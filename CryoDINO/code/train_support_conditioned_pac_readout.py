#!/usr/bin/env python3
"""Train PAC appearance calibration over a frozen LiDeRe center readout."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hard_negative_utils import (  # noqa: E402
    load_config,
    require_path,
    resolve_checkpoint,
    runtime_config,
)
from mine_hard_negatives import image_paths, load_gt_groups  # noqa: E402
from models.support_conditioned_pac_readout import (  # noqa: E402
    CryoAppearanceEncoder,
    LiDeRePACReadout,
)
from models.pac_training import (  # noqa: E402
    PACHeatmapCropDataset,
    direct_pac_loss,
)
from models.lidere_exact_readout import make_lidere_exact_from_payload  # noqa: E402
from repro.cryomae.reproduce import (  # noqa: E402
    PAPER_DIAMETERS,
    load_model_from_checkpoint,
)
from train_heatmap_head import write_rows  # noqa: E402
from train_lidere_exact_readout import dino_patch_tokens, parse_layers  # noqa: E402


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def forward_pac(
    head: LiDeRePACReadout,
    tokens: torch.Tensor,
    patch: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    result = head(tokens, patch, return_parts=True)
    if not isinstance(result, tuple):
        raise TypeError("PAC head did not return center logits and diagnostic parts")
    return result


@torch.no_grad()
def evaluate(
    backbone: torch.nn.Module,
    head: LiDeRePACReadout,
    loader: DataLoader,
    device: torch.device,
    *,
    num_register_tokens: int,
    layers: list[int],
    loss_kwargs: dict[str, float],
    max_batches: int = 16,
) -> dict[str, float]:
    head.eval()
    rows: list[dict[str, float]] = []
    for index, batch in enumerate(loader):
        if index >= int(max_batches):
            break
        patch, center, extent, radial = [
            value.to(device, non_blocking=True) for value in batch
        ]
        tokens = dino_patch_tokens(
            backbone,
            patch,
            num_register_tokens,
            layers,
        )
        logits, parts = forward_pac(head, tokens, patch)
        total, terms = direct_pac_loss(
            logits,
            parts,
            center,
            extent,
            radial,
            pos_weight=loss_kwargs["pos_weight"],
            focal_weight=loss_kwargs["focal_weight"],
            ranking_weight=loss_kwargs["ranking_weight"],
            residual_weight=loss_kwargs["residual_weight"],
            radial_weight=loss_kwargs["radial_weight"],
            bce_weight=loss_kwargs["bce_weight"],
        )
        rows.append(
            {
                "total": float(total.cpu()),
                **{key: float(value.cpu()) for key, value in terms.items()},
            }
        )
    head.train()
    if not rows:
        return {"total": float("nan")}
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--base-readout-checkpoint",
        type=Path,
        required=True,
        help="LiDeRe exact center-readout checkpoint trained on the five supports.",
    )
    parser.add_argument("--micrograph-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--support-stems-file", type=Path, required=True)
    parser.add_argument("--expected-support", type=int, default=5)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--appearance-dim", type=int, default=64)
    parser.add_argument("--calibration-blocks", type=int, default=2)
    parser.add_argument(
        "--drop-appearance-channels", default="",
        help="Comma-separated fixed appearance cues to zero after standardization.",
    )
    parser.add_argument("--disable-radial-branch", action="store_true")
    parser.add_argument("--positive-fraction", type=float, default=0.75)
    parser.add_argument("--jitter-fraction", type=float, default=0.35)
    parser.add_argument("--target-sigma", type=float, default=2.0)
    parser.add_argument("--pos-weight", type=float, default=35.0)
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--focal-weight", type=float, default=0.0005)
    parser.add_argument("--ranking-weight", type=float, default=0.05)
    parser.add_argument("--residual-weight", type=float, default=0.02)
    parser.add_argument("--radial-weight", type=float, default=0.15)
    parser.add_argument("--contrast-jitter", type=float, default=0.15)
    parser.add_argument("--noise-std", type=float, default=0.025)
    parser.add_argument("--seed", type=int, default=71)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dropped_channels = tuple(
        part.strip() for part in args.drop_appearance_channels.split(",") if part.strip()
    )
    unknown_channels = set(dropped_channels) - set(CryoAppearanceEncoder.CHANNEL_NAMES)
    if unknown_channels:
        raise ValueError(f"Unknown appearance channels: {sorted(unknown_channels)}")
    if args.disable_radial_branch and args.radial_weight != 0:
        raise ValueError("--disable-radial-branch requires --radial-weight 0")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.output_dir / "training_progress.json"

    checkpoint = resolve_checkpoint(args.baseline_checkpoint)
    cfg = runtime_config(
        load_config(args.config),
        checkpoint,
        args.output_dir / "runtime",
    )
    backbone, cfg, _ref, _coords = load_model_from_checkpoint(checkpoint, cfg)
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    device = next(backbone.parameters()).device

    base_payload = torch.load(
        require_path(args.base_readout_checkpoint, "LiDeRe base-readout checkpoint"),
        map_location="cpu",
        weights_only=False,
    )
    base_head = make_lidere_exact_from_payload(base_payload, device)
    base_cfg = dict(base_payload.get("head_config", {}))
    layers = parse_layers(
        base_cfg.get(
            "feature_concat_layers",
            base_cfg.get("concat_layers", "3,7,10"),
        )
    )
    num_register_tokens = int(base_cfg.get("num_register_tokens", 4))
    head = LiDeRePACReadout(
        base_head,
        appearance_dim=int(args.appearance_dim),
        calibration_blocks=int(args.calibration_blocks),
        dropped_appearance_channels=dropped_channels,
        radial_branch_enabled=not args.disable_radial_branch,
    ).to(device)

    support_stems = {
        line.strip()
        for line in require_path(
            args.support_stems_file,
            "support stems",
        ).read_text().splitlines()
        if line.strip()
    }
    if len(support_stems) != int(args.expected_support):
        raise RuntimeError(
            f"Expected {args.expected_support} support micrographs, "
            f"got {len(support_stems)}"
        )
    paths = [
        path
        for path in image_paths(require_path(args.micrograph_dir, "micrograph_dir"))
        if path.stem in support_stems
    ]
    if len(paths) != int(args.expected_support):
        raise RuntimeError(
            f"Found {len(paths)} support files for {len(support_stems)} stems"
        )
    gt_groups = load_gt_groups(
        require_path(args.gt_dir, "gt_dir"),
        str(args.dataset_id),
    )

    output_grid = int(base_cfg.get("output_grid", 56))
    diameter = float(PAPER_DIAMETERS[str(args.dataset_id)])
    window_size = int(round(4.0 * diameter))
    radius_grid = 0.5 * diameter / float(window_size) * output_grid
    common = dict(
        paths=paths,
        gt_groups=gt_groups,
        crop_size=int(cfg.crop_size),
        window_size=window_size,
        grid_size=output_grid,
        normalize_mode=str(cfg.normalize_mode),
        positive_fraction=float(args.positive_fraction),
        jitter_fraction=float(args.jitter_fraction),
        target_sigma=float(args.target_sigma),
        particle_radius_grid=radius_grid,
    )
    train_set = PACHeatmapCropDataset(
        **common,
        samples=max(int(args.steps) * int(args.batch_size), 4096),
        seed=int(args.seed) + 17011,
        augment=True,
        contrast_jitter=float(args.contrast_jitter),
        noise_std=float(args.noise_std),
    )
    val_set = PACHeatmapCropDataset(
        **common,
        samples=max(512, int(args.batch_size) * 24),
        seed=int(args.seed) + 1017011,
        augment=False,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=max(0, int(args.num_workers)),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=max(0, min(2, int(args.num_workers))),
        pin_memory=torch.cuda.is_available(),
    )
    optimizer = torch.optim.AdamW(
        list(head.trainable_parameters()),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    loss_kwargs = {
        "pos_weight": float(args.pos_weight),
        "bce_weight": float(args.bce_weight),
        "focal_weight": float(args.focal_weight),
        "ranking_weight": float(args.ranking_weight),
        "residual_weight": float(args.residual_weight),
        "radial_weight": float(args.radial_weight),
    }

    first_patch, _center, _extent, _radial = next(iter(val_loader))
    with torch.no_grad():
        first_patch = first_patch[:2].to(device)
        tokens = dino_patch_tokens(
            backbone,
            first_patch,
            num_register_tokens,
            layers,
        )
        calibrated0, parts0 = forward_pac(head, tokens, first_patch)
    identity_error = float(
        (calibrated0 - parts0["base_logits"]).abs().max().cpu()
    )
    if identity_error > 1e-7:
        raise RuntimeError(
            f"Zero-residual identity check failed: {identity_error}"
        )
    baseline_val = evaluate(
        backbone,
        head,
        val_loader,
        device,
        num_register_tokens=num_register_tokens,
        layers=layers,
        loss_kwargs=loss_kwargs,
    )
    atomic_json(
        progress_path,
        {
            "status": "running",
            "stage": "training",
            "step": 0,
            "total_steps": int(args.steps),
            "identity_error": identity_error,
            "baseline_val": baseline_val,
        },
    )

    rows: list[dict[str, Any]] = []
    best_val = float("inf")
    started = time.time()
    iterator = iter(train_loader)
    for step in tqdm(
        range(1, int(args.steps) + 1),
        desc="support PAC training",
    ):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        patch, center, extent, radial = [
            value.to(device, non_blocking=True) for value in batch
        ]
        optimizer.zero_grad(set_to_none=True)
        tokens = dino_patch_tokens(
            backbone,
            patch,
            num_register_tokens,
            layers,
        )
        logits, parts = forward_pac(head, tokens, patch)
        total, terms = direct_pac_loss(
            logits,
            parts,
            center,
            extent,
            radial,
            pos_weight=loss_kwargs["pos_weight"],
            focal_weight=loss_kwargs["focal_weight"],
            ranking_weight=loss_kwargs["ranking_weight"],
            residual_weight=loss_kwargs["residual_weight"],
            radial_weight=loss_kwargs["radial_weight"],
            bce_weight=loss_kwargs["bce_weight"],
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(
            list(head.trainable_parameters()),
            5.0,
        )
        optimizer.step()

        every = max(1, int(args.steps) // 20)
        if step == 1 or step % every == 0 or step == int(args.steps):
            validation = evaluate(
                backbone,
                head,
                val_loader,
                device,
                num_register_tokens=num_register_tokens,
                layers=layers,
                loss_kwargs=loss_kwargs,
            )
            elapsed = time.time() - started
            row = {
                "step": int(step),
                "train_total": float(total.detach().cpu()),
                **{
                    f"train_{key}": float(value.detach().cpu())
                    for key, value in terms.items()
                },
                **{f"val_{key}": value for key, value in validation.items()},
                "elapsed_seconds": elapsed,
            }
            rows.append(row)
            write_rows(args.output_dir / "training_log.csv", rows)
            if validation["total"] < best_val:
                best_val = float(validation["total"])
                torch.save(
                    {
                        "head_type": "lidere_pac_readout",
                        "head": head.state_dict(),
                        "base_payload": base_payload,
                        "head_config": {
                            "head_type": "lidere_pac_readout",
                            "token_dim": int(base_cfg["token_dim"]),
                            "output_grid": output_grid,
                            "num_register_tokens": num_register_tokens,
                            "feature_concat_layers": layers,
                            "appearance_dim": int(args.appearance_dim),
                            "calibration_blocks": int(args.calibration_blocks),
                            "dropped_appearance_channels": list(dropped_channels),
                            "radial_branch_enabled": not args.disable_radial_branch,
                        },
                        "train_config": {
                            "dataset_id": str(args.dataset_id),
                            "support_micrographs": sorted(support_stems),
                            "dino_frozen": True,
                            "lidere_center_readout_frozen": True,
                            "support_conditioned_semantic_reader": False,
                            "prototype_memory": False,
                            "query_gt_used_for_training": False,
                            "query_gt_used_for_selection": False,
                            "appearance_channels": [
                                "raw",
                                "low_small",
                                "low_large",
                                "high",
                                "band",
                                "laplacian",
                                "gradient",
                                "local_std",
                            ],
                            "dropped_appearance_channels": list(dropped_channels),
                            "radial_branch_enabled": not args.disable_radial_branch,
                            "particle_radius_grid": radius_grid,
                            "loss": "center+radial_proximity+residual_calibration",
                            **loss_kwargs,
                            "seed": int(args.seed),
                        },
                        "best_val_loss": best_val,
                        "baseline_val_loss": float(baseline_val["total"]),
                        "best_step": int(step),
                    },
                    args.output_dir / "best_lidere_pac.pt",
                )
            atomic_json(
                progress_path,
                {
                    "status": "running",
                    "stage": "training",
                    "step": int(step),
                    "total_steps": int(args.steps),
                    "percent": 100.0 * step / max(1, int(args.steps)),
                    "train_loss": float(total.detach().cpu()),
                    "val_loss": float(validation["total"]),
                    "best_val_loss": best_val,
                    "elapsed_seconds": elapsed,
                    "eta_seconds": elapsed
                    / step
                    * max(0, int(args.steps) - step),
                },
            )

    payload = torch.load(
        args.output_dir / "best_lidere_pac.pt",
        map_location="cpu",
        weights_only=False,
    )
    atomic_json(
        progress_path,
        {
            "status": "done",
            "stage": "complete",
            "step": int(args.steps),
            "total_steps": int(args.steps),
            "percent": 100.0,
            "best_val_loss": float(payload["best_val_loss"]),
            "baseline_val_loss": float(payload["baseline_val_loss"]),
            "best_step": int(payload["best_step"]),
            "checkpoint": str(
                args.output_dir / "best_lidere_pac.pt"
            ),
            "elapsed_seconds": time.time() - started,
        },
    )
    print(json.dumps(json.loads(progress_path.read_text()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
