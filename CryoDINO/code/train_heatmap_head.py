#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from hard_negative_utils import load_config, require_path, resolve_checkpoint, runtime_config  # noqa: E402
from mine_hard_negatives import image_paths, load_gt_groups  # noqa: E402
from models.heatmap_head import LightweightHeatmapHead, infer_token_grid, patch_tokens_from_features  # noqa: E402
from repro.cryomae.reproduce import (  # noqa: E402
    PAPER_DIAMETERS,
    load_gray,
    load_model_from_checkpoint,
    normalize_patch,
    resize_region,
)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}" if "os" in globals() else path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def crop_window_no_pad(image: np.ndarray, cx: float, cy: float, size: int) -> tuple[np.ndarray, float, float]:
    h, w = image.shape
    half = size / 2.0
    cx = float(np.clip(cx, half, max(half, w - half)))
    cy = float(np.clip(cy, half, max(half, h - half)))
    x0 = int(round(cx - half))
    y0 = int(round(cy - half))
    x0 = max(0, min(x0, max(0, w - size)))
    y0 = max(0, min(y0, max(0, h - size)))
    crop = image[y0 : y0 + size, x0 : x0 + size]
    if crop.shape != (size, size):
        padded = np.zeros((size, size), dtype=np.float32)
        padded[: crop.shape[0], : crop.shape[1]] = crop
        crop = padded
    return crop, float(x0), float(y0)


def make_target_heatmap(
    gt: np.ndarray,
    x0: float,
    y0: float,
    window_size: int,
    grid: int,
    sigma: float,
    quantize_centers: bool = False,
    target_mode: str = "gaussian",
    fidt_alpha: float = 0.02,
    fidt_beta: float = 0.75,
    fidt_cutoff: float = 0.01,
) -> np.ndarray:
    yy, xx = np.meshgrid(np.arange(grid, dtype=np.float32) + 0.5, np.arange(grid, dtype=np.float32) + 0.5, indexing="ij")
    target = np.zeros((grid, grid), dtype=np.float32)
    if gt is None or len(gt) == 0:
        return target
    inside = (
        (gt[:, 0] >= x0)
        & (gt[:, 0] < x0 + window_size)
        & (gt[:, 1] >= y0)
        & (gt[:, 1] < y0 + window_size)
    )
    centers: list[tuple[float, float]] = []
    for gx, gy in gt[inside]:
        tx = (float(gx) - x0) / float(window_size) * grid
        ty = (float(gy) - y0) / float(window_size) * grid
        if quantize_centers:
            tx = float(np.clip(math.floor(tx), 0, grid - 1)) + 0.5
            ty = float(np.clip(math.floor(ty), 0, grid - 1)) + 0.5
        centers.append((tx, ty))
        if target_mode == "fidt":
            continue
        heat = np.exp(-((xx - tx) ** 2 + (yy - ty) ** 2) / (2.0 * sigma * sigma))
        target = np.maximum(target, heat.astype(np.float32))
    if target_mode == "fidt" and centers:
        distance_squared = np.full((grid, grid), np.inf, dtype=np.float32)
        for tx, ty in centers:
            distance_squared = np.minimum(distance_squared, (xx - tx) ** 2 + (yy - ty) ** 2)
        distance = np.sqrt(distance_squared).astype(np.float32)
        target = 1.0 / (1.0 + np.power(distance, float(fidt_alpha) * distance + float(fidt_beta)))
        target[distance == 0] = 1.0
        target[target < float(fidt_cutoff)] = 0.0
    elif target_mode not in {"gaussian", "fidt"}:
        raise ValueError(f"Unsupported target_mode={target_mode}")
    return np.clip(target, 0.0, 1.0)


class HeatmapCropDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        gt_groups: dict[str, np.ndarray],
        crop_size: int,
        window_size: int,
        grid_size: int,
        normalize_mode: str,
        samples: int,
        positive_fraction: float,
        jitter_fraction: float,
        target_sigma: float,
        seed: int,
        quantize_target_centers: bool = False,
        target_mode: str = "gaussian",
        fidt_alpha: float = 0.02,
        fidt_beta: float = 0.75,
        fidt_cutoff: float = 0.01,
    ) -> None:
        self.paths = paths
        self.gt_groups = gt_groups
        self.crop_size = int(crop_size)
        self.window_size = int(window_size)
        self.grid_size = int(grid_size)
        self.normalize_mode = normalize_mode
        self.samples = int(samples)
        self.positive_fraction = float(positive_fraction)
        self.jitter_fraction = float(jitter_fraction)
        self.target_sigma = float(target_sigma)
        self.seed = int(seed)
        self.quantize_target_centers = bool(quantize_target_centers)
        self.target_mode = str(target_mode)
        self.fidt_alpha = float(fidt_alpha)
        self.fidt_beta = float(fidt_beta)
        self.fidt_cutoff = float(fidt_cutoff)
        self._cache: dict[Path, np.ndarray] = {}

    def __len__(self) -> int:
        return self.samples

    def _image(self, path: Path) -> np.ndarray:
        image = self._cache.get(path)
        if image is None:
            image = load_gray(path)
            if len(self._cache) >= 4:
                self._cache.pop(next(iter(self._cache)))
            self._cache[path] = image
        return image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + index * 104729)
        path = self.paths[int(rng.integers(0, len(self.paths)))]
        image = self._image(path)
        gt = self.gt_groups.get(path.stem)
        h, w = image.shape
        half = self.window_size / 2.0
        use_positive = gt is not None and len(gt) > 0 and rng.random() < self.positive_fraction
        if use_positive:
            px, py = gt[int(rng.integers(0, len(gt)))]
            jitter = self.window_size * self.jitter_fraction
            cx = float(px) + float(rng.uniform(-jitter, jitter))
            cy = float(py) + float(rng.uniform(-jitter, jitter))
        else:
            cx = float(rng.uniform(half, max(half + 1.0, w - half)))
            cy = float(rng.uniform(half, max(half + 1.0, h - half)))
        crop, x0, y0 = crop_window_no_pad(image, cx, cy, self.window_size)
        patch = normalize_patch(resize_region(crop, self.crop_size), self.normalize_mode)
        target = make_target_heatmap(
            gt if gt is not None else np.empty((0, 2), dtype=np.float32),
            x0,
            y0,
            self.window_size,
            self.grid_size,
            self.target_sigma,
            quantize_centers=self.quantize_target_centers,
            target_mode=self.target_mode,
            fidt_alpha=self.fidt_alpha,
            fidt_beta=self.fidt_beta,
            fidt_cutoff=self.fidt_cutoff,
        )
        return patch, torch.from_numpy(target)


class HardNegativeHeatmapCropDataset(HeatmapCropDataset):
    """Heatmap crops with an explicit out-of-fold hard-negative stream.

    ``positive_fraction`` and ``hard_negative_fraction`` are absolute mixture
    probabilities; the remaining probability samples an ordinary random crop.
    Targets are still generated from every GT center inside the crop, so a hard
    negative center never erases nearby real particles.
    """

    def __init__(
        self,
        *args,
        hard_negative_groups: dict[str, np.ndarray],
        hard_negative_fraction: float,
        hard_negative_jitter_fraction: float = 0.03,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.hard_negative_groups = {
            str(stem): np.asarray(coords, dtype=np.float32)
            for stem, coords in hard_negative_groups.items()
            if len(coords)
        }
        self.hard_negative_fraction = float(hard_negative_fraction)
        self.hard_negative_jitter_fraction = float(hard_negative_jitter_fraction)
        if self.hard_negative_fraction < 0.0:
            raise ValueError("hard_negative_fraction must be non-negative")
        if self.positive_fraction + self.hard_negative_fraction > 1.0 + 1e-8:
            raise ValueError(
                "positive_fraction + hard_negative_fraction must not exceed 1"
            )
        self._hard_paths = [
            path for path in self.paths if path.stem in self.hard_negative_groups
        ]
        if self.hard_negative_fraction > 0.0 and not self._hard_paths:
            raise ValueError("No training path has mined hard-negative coordinates")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + index * 104729)
        draw = float(rng.random())
        use_hard = (
            draw < self.hard_negative_fraction and bool(self._hard_paths)
        )
        if use_hard:
            path = self._hard_paths[int(rng.integers(0, len(self._hard_paths)))]
        else:
            path = self.paths[int(rng.integers(0, len(self.paths)))]
        image = self._image(path)
        gt = self.gt_groups.get(path.stem)
        h, w = image.shape
        half = self.window_size / 2.0

        if use_hard:
            hard = self.hard_negative_groups[path.stem]
            px, py = hard[int(rng.integers(0, len(hard)))]
            jitter = self.window_size * self.hard_negative_jitter_fraction
            cx = float(px) + float(rng.uniform(-jitter, jitter))
            cy = float(py) + float(rng.uniform(-jitter, jitter))
        else:
            positive_cutoff = self.hard_negative_fraction + self.positive_fraction
            use_positive = (
                gt is not None
                and len(gt) > 0
                and draw < positive_cutoff
            )
            if use_positive:
                px, py = gt[int(rng.integers(0, len(gt)))]
                jitter = self.window_size * self.jitter_fraction
                cx = float(px) + float(rng.uniform(-jitter, jitter))
                cy = float(py) + float(rng.uniform(-jitter, jitter))
            else:
                cx = float(rng.uniform(half, max(half + 1.0, w - half)))
                cy = float(rng.uniform(half, max(half + 1.0, h - half)))

        crop, x0, y0 = crop_window_no_pad(image, cx, cy, self.window_size)
        patch = normalize_patch(
            resize_region(crop, self.crop_size), self.normalize_mode
        )
        target = make_target_heatmap(
            gt if gt is not None else np.empty((0, 2), dtype=np.float32),
            x0,
            y0,
            self.window_size,
            self.grid_size,
            self.target_sigma,
            quantize_centers=self.quantize_target_centers,
            target_mode=self.target_mode,
            fidt_alpha=self.fidt_alpha,
            fidt_beta=self.fidt_beta,
            fidt_cutoff=self.fidt_cutoff,
        )
        return patch, torch.from_numpy(target)


@torch.no_grad()
def dino_patch_tokens(model: torch.nn.Module, batch: torch.Tensor, num_register_tokens: int) -> torch.Tensor:
    if not hasattr(model, "backbone") or not hasattr(model, "_prepare_input"):
        raise TypeError("Heatmap head currently expects the local FrozenDinoMLP baseline model")
    x = model._prepare_input(batch)  # noqa: SLF001 - local research wrapper exposes this helper.
    features = model.backbone.forward_features(x)
    return patch_tokens_from_features(features, num_register_tokens=num_register_tokens)


@torch.no_grad()
def evaluate_loss(
    backbone_model: torch.nn.Module,
    head: LightweightHeatmapHead,
    loader: DataLoader,
    device: torch.device,
    pos_weight: float,
    num_register_tokens: int,
    max_batches: int = 20,
) -> float:
    head.eval()
    losses = []
    for batch_i, (patch, target) in enumerate(loader):
        if batch_i >= max_batches:
            break
        patch = patch.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        tokens = dino_patch_tokens(backbone_model, patch, num_register_tokens)
        logits = head(tokens)
        weight = 1.0 + target * float(pos_weight)
        loss = F.binary_cross_entropy_with_logits(logits, target, weight=weight)
        losses.append(float(loss.detach().cpu()))
    head.train()
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def save_preview(
    backbone_model: torch.nn.Module,
    head: LightweightHeatmapHead,
    loader: DataLoader,
    device: torch.device,
    out_path: Path,
    num_register_tokens: int,
) -> None:
    head.eval()
    patch, target = next(iter(loader))
    patch = patch[:8].to(device)
    target = target[:8].numpy()
    pred = torch.sigmoid(head(dino_patch_tokens(backbone_model, patch, num_register_tokens))).cpu().numpy()
    patch_np = patch[:, 0].detach().cpu().numpy()
    fig, axes = plt.subplots(len(patch_np), 3, figsize=(8, 2.2 * len(patch_np)), constrained_layout=True)
    if len(patch_np) == 1:
        axes = axes[None, :]
    for i in range(len(patch_np)):
        axes[i, 0].imshow(patch_np[i], cmap="gray")
        axes[i, 0].set_title("crop")
        axes[i, 1].imshow(target[i], cmap="magma", vmin=0, vmax=1)
        axes[i, 1].set_title("target")
        axes[i, 2].imshow(pred[i], cmap="magma", vmin=0, vmax=1)
        axes[i, 2].set_title("pred")
        for ax in axes[i]:
            ax.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a lightweight DINO patch-token particle-center heatmap head.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline_checkpoint", type=Path, required=True)
    parser.add_argument("--micrograph_dir", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, required=True)
    parser.add_argument("--dataset_empiar", default=None, help="Dataset id used for GT loading and particle diameter.")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/heatmap_head"))
    parser.add_argument("--limit-micrographs", type=int, default=0)
    parser.add_argument("--exclude-stem", default="")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--heatmap-window-size", type=int, default=0)
    parser.add_argument("--positive-fraction", type=float, default=0.75)
    parser.add_argument("--jitter-fraction", type=float, default=0.35)
    parser.add_argument("--target-sigma", type=float, default=1.0)
    parser.add_argument("--pos-weight", type=float, default=25.0)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--num-register-tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inference-batch", type=int, default=0)
    args = parser.parse_args()

    import os  # local import keeps script startup simple.

    config = load_config(args.config)
    checkpoint = resolve_checkpoint(args.baseline_checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = runtime_config(config, checkpoint, args.output_dir)
    empiar = str(args.dataset_empiar or cfg.empiar)
    if args.inference_batch > 0:
        cfg.inference_batch = int(args.inference_batch)
    model, cfg, _ref, _exemplar_coords = load_model_from_checkpoint(checkpoint, cfg)
    model.eval()
    device = next(model.parameters()).device

    paths = image_paths(require_path(args.micrograph_dir, "micrograph_dir"))
    if args.exclude_stem:
        excluded = {item.strip() for item in args.exclude_stem.split(",") if item.strip()}
        paths = [path for path in paths if path.stem not in excluded]
    if args.limit_micrographs > 0:
        paths = paths[: args.limit_micrographs]
    gt_groups = load_gt_groups(require_path(args.gt_dir, "gt_dir"), empiar)
    paths = [path for path in paths if path.stem in gt_groups]
    if not paths:
        raise FileNotFoundError("No training micrographs with GT were found")

    heatmap_window = int(args.heatmap_window_size or round(PAPER_DIAMETERS.get(empiar, cfg.crop_size) * 4))
    with torch.no_grad():
        dummy = torch.zeros(1, 1, cfg.crop_size, cfg.crop_size, device=device)
        dummy_tokens = dino_patch_tokens(model, dummy, args.num_register_tokens)
    grid = infer_token_grid(dummy_tokens.shape[1])
    head = LightweightHeatmapHead(
        token_dim=int(dummy_tokens.shape[-1]),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(paths))
    val_count = max(1, min(len(paths) // 10, 24))
    val_paths = [paths[int(i)] for i in order[:val_count]]
    train_paths = [paths[int(i)] for i in order[val_count:]] or val_paths
    samples = max(args.steps * args.batch_size, args.batch_size)
    train_set = HeatmapCropDataset(
        train_paths,
        gt_groups,
        cfg.crop_size,
        heatmap_window,
        grid,
        cfg.normalize_mode,
        samples=samples,
        positive_fraction=args.positive_fraction,
        jitter_fraction=args.jitter_fraction,
        target_sigma=args.target_sigma,
        seed=args.seed,
    )
    val_set = HeatmapCropDataset(
        val_paths,
        gt_groups,
        cfg.crop_size,
        heatmap_window,
        grid,
        cfg.normalize_mode,
        samples=max(256, args.batch_size * 8),
        positive_fraction=args.positive_fraction,
        jitter_fraction=args.jitter_fraction,
        target_sigma=args.target_sigma,
        seed=args.seed + 99991,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(0, args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(0, min(args.num_workers, 2)),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    progress_path = args.output_dir / "heatmap_training_progress.json"
    rows: list[dict[str, Any]] = []
    best_val = float("inf")
    started = time.time()
    atomic_json(
        progress_path,
        {
            "status": "running",
            "step": 0,
            "total_steps": args.steps,
            "train_micrographs": len(train_paths),
            "val_micrographs": len(val_paths),
            "heatmap_window_size": heatmap_window,
            "token_grid": grid,
        },
    )
    iterator = iter(train_loader)
    for step in tqdm(range(1, args.steps + 1), desc="heatmap training"):
        try:
            patch, target = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            patch, target = next(iterator)
        patch = patch.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        tokens = dino_patch_tokens(model, patch, args.num_register_tokens)
        logits = head(tokens)
        weight = 1.0 + target * float(args.pos_weight)
        loss = F.binary_cross_entropy_with_logits(logits, target, weight=weight)
        loss.backward()
        optimizer.step()

        if step == 1 or step % max(1, args.steps // 20) == 0 or step == args.steps:
            val_loss = evaluate_loss(
                model,
                head,
                val_loader,
                device,
                args.pos_weight,
                args.num_register_tokens,
                max_batches=10,
            )
            row = {
                "step": step,
                "train_loss": float(loss.detach().cpu()),
                "val_loss": val_loss,
                "elapsed_seconds": time.time() - started,
            }
            rows.append(row)
            write_rows(args.output_dir / "training_log.csv", rows)
            is_best = val_loss < best_val
            if is_best:
                best_val = val_loss
                torch.save(
                    {
                        "head": head.state_dict(),
                        "head_config": {
                            "token_dim": int(dummy_tokens.shape[-1]),
                            "hidden_dim": args.hidden_dim,
                            "dropout": args.dropout,
                            "token_grid": grid,
                            "num_register_tokens": args.num_register_tokens,
                        },
                        "train_config": {
                            "baseline_checkpoint": str(checkpoint),
                            "config": str(args.config),
                            "empiar": empiar,
                            "data_root": cfg.data_root,
                            "crop_size": cfg.crop_size,
                            "normalize_mode": cfg.normalize_mode,
                            "heatmap_window_size": heatmap_window,
                            "target_sigma": args.target_sigma,
                            "pos_weight": args.pos_weight,
                            "positive_fraction": args.positive_fraction,
                            "jitter_fraction": args.jitter_fraction,
                        },
                        "best_val_loss": best_val,
                    },
                    args.output_dir / "best_heatmap_head.pt",
                )
            atomic_json(
                progress_path,
                {
                    "status": "running",
                    "step": step,
                    "total_steps": args.steps,
                    "percent": 100.0 * step / max(1, args.steps),
                    "train_loss": float(loss.detach().cpu()),
                    "val_loss": val_loss,
                    "best_val_loss": best_val,
                    "elapsed_seconds": time.time() - started,
                    "eta_seconds": (time.time() - started) / max(1, step) * max(0, args.steps - step),
                },
            )
    save_preview(model, head, val_loader, device, args.output_dir / "heatmap_preview.png", args.num_register_tokens)
    atomic_json(
        progress_path,
        {
            "status": "done",
            "step": args.steps,
            "total_steps": args.steps,
            "percent": 100.0,
            "best_val_loss": best_val,
            "elapsed_seconds": time.time() - started,
            "checkpoint": str(args.output_dir / "best_heatmap_head.pt"),
        },
    )
    print("Heatmap head training summary")
    print(f"- train micrographs: {len(train_paths)}")
    print(f"- val micrographs: {len(val_paths)}")
    print(f"- token grid: {grid}x{grid}")
    print(f"- heatmap window size: {heatmap_window}")
    print(f"- best val loss: {best_val:.6f}")
    print(f"- checkpoint: {args.output_dir / 'best_heatmap_head.pt'}")
    print(f"- outputs written to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
