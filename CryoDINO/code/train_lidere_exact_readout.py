#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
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
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from hard_negative_utils import load_config, require_path, resolve_checkpoint, runtime_config  # noqa: E402
from mine_hard_negatives import image_paths, load_gt_groups  # noqa: E402
from models.heatmap_head import infer_token_grid, patch_tokens_from_features  # noqa: E402
from models.lidere_exact_readout import LiDeReExactCenterReadout  # noqa: E402
from models.reviewer_ablation_readout import (  # noqa: E402
    LiDeReBiasVariant, LocalCNNReadout, install_qkv_lora, lora_state,
)
from repro.cryomae.reproduce import PAPER_DIAMETERS, load_model_from_checkpoint  # noqa: E402
from train_heatmap_head import HeatmapCropDataset, write_rows  # noqa: E402


def parse_layers(value: str | list[int] | tuple[int, ...] | None) -> list[int]:
    if value is None:
        return []
    if isinstance(value, str):
        if value.strip().lower() in {"", "none"}:
            return []
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    return [int(item) for item in value]


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def gaussian_focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> torch.Tensor:
    probability = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    positive = target.eq(1.0).float()
    negative = target.lt(1.0).float()
    negative_weight = (1.0 - target).pow(float(beta))
    positive_loss = -probability.log() * (1.0 - probability).pow(float(alpha)) * positive
    negative_loss = -(1.0 - probability).log() * probability.pow(float(alpha)) * negative_weight * negative
    num_positive = positive.sum()
    return (positive_loss.sum() + negative_loss.sum()) / num_positive.clamp_min(1.0)


def heatmap_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    loss_mode: str,
    pos_weight: float,
    focal_alpha: float,
    focal_beta: float,
) -> torch.Tensor:
    if loss_mode == "weighted_bce":
        weight = 1.0 + target * float(pos_weight)
        return F.binary_cross_entropy_with_logits(logits, target, weight=weight)
    if loss_mode == "gaussian_focal":
        return gaussian_focal_loss(logits, target, alpha=focal_alpha, beta=focal_beta)
    if loss_mode == "fidt_mse":
        return F.mse_loss(torch.sigmoid(logits), target)
    raise ValueError(f"Unsupported loss_mode={loss_mode}")


@torch.no_grad()
def dino_patch_tokens(
    model: torch.nn.Module,
    batch: torch.Tensor,
    num_register_tokens: int,
    feature_concat_layers: list[int],
) -> torch.Tensor:
    if not hasattr(model, "backbone") or not hasattr(model, "_prepare_input"):
        raise TypeError("LiDeRe exact readout expects the local FrozenDinoMLP baseline model")
    x = model._prepare_input(batch)  # noqa: SLF001
    activations: dict[int, torch.Tensor] = {}
    handles = []
    if feature_concat_layers:
        if not hasattr(model.backbone, "blocks"):
            raise TypeError("feature_concat_layers requires a DINO backbone with blocks")
        for layer_i in feature_concat_layers:
            if layer_i < 0 or layer_i >= len(model.backbone.blocks):
                raise ValueError(f"Invalid feature concat layer {layer_i}")
            handles.append(
                model.backbone.blocks[layer_i].register_forward_hook(
                    lambda module, inputs, output, layer_i=layer_i: activations.__setitem__(layer_i, output.detach())
                )
            )
    try:
        features = model.backbone.forward_features(x)
    finally:
        for handle in handles:
            handle.remove()
    parts = [patch_tokens_from_features(features, num_register_tokens=num_register_tokens)]
    for layer_i in feature_concat_layers:
        if layer_i not in activations:
            raise RuntimeError(f"Did not capture activation for DINO layer {layer_i}")
        parts.append(patch_tokens_from_features(activations[layer_i], num_register_tokens=num_register_tokens))
    return torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]


def dino_patch_tokens_with_grad(
    model: torch.nn.Module,
    batch: torch.Tensor,
    num_register_tokens: int,
    feature_concat_layers: list[int],
) -> torch.Tensor:
    """Feature extraction retaining the graph through attention LoRA weights."""
    x = model._prepare_input(batch)  # noqa: SLF001
    activations: dict[int, torch.Tensor] = {}
    handles = [
        model.backbone.blocks[layer_i].register_forward_hook(
            lambda _module, _inputs, output, layer_i=layer_i: activations.__setitem__(layer_i, output)
        )
        for layer_i in feature_concat_layers
    ]
    try:
        features = model.backbone.forward_features(x)
    finally:
        for handle in handles:
            handle.remove()
    parts = [patch_tokens_from_features(features, num_register_tokens=num_register_tokens)]
    parts.extend(patch_tokens_from_features(activations[i], num_register_tokens=num_register_tokens) for i in feature_concat_layers)
    return torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]


@torch.no_grad()
def evaluate_loss(
    backbone_model: torch.nn.Module,
    head: LiDeReExactCenterReadout,
    loader: DataLoader,
    device: torch.device,
    pos_weight: float,
    loss_mode: str,
    focal_alpha: float,
    focal_beta: float,
    num_register_tokens: int,
    feature_concat_layers: list[int],
    max_batches: int = 20,
) -> float:
    head.eval()
    losses = []
    for batch_i, (patch, target) in enumerate(loader):
        if batch_i >= max_batches:
            break
        patch = patch.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        logits = head(dino_patch_tokens(backbone_model, patch, num_register_tokens, feature_concat_layers))
        loss = heatmap_loss(logits, target, loss_mode, pos_weight, focal_alpha, focal_beta)
        losses.append(float(loss.detach().cpu()))
    head.train()
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def save_preview(
    backbone_model: torch.nn.Module,
    head: LiDeReExactCenterReadout,
    loader: DataLoader,
    device: torch.device,
    out_path: Path,
    num_register_tokens: int,
    feature_concat_layers: list[int],
) -> None:
    head.eval()
    patch, target = next(iter(loader))
    patch = patch[:8].to(device)
    target_np = target[:8].numpy()
    pred = torch.sigmoid(head(dino_patch_tokens(backbone_model, patch, num_register_tokens, feature_concat_layers))).cpu().numpy()
    patch_np = patch[:, 0].detach().cpu().numpy()
    fig, axes = plt.subplots(len(patch_np), 3, figsize=(8, 2.2 * len(patch_np)), constrained_layout=True)
    if len(patch_np) == 1:
        axes = axes[None, :]
    for idx in range(len(patch_np)):
        axes[idx, 0].imshow(patch_np[idx], cmap="gray")
        axes[idx, 0].set_title("crop")
        axes[idx, 1].imshow(target_np[idx], cmap="magma", vmin=0, vmax=1)
        axes[idx, 1].set_title("target")
        axes[idx, 2].imshow(pred[idx], cmap="magma", vmin=0, vmax=1)
        axes[idx, 2].set_title("pred")
        for ax in axes[idx]:
            ax.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train official-structure LiDeRe readout over frozen DINO patch tokens.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline_checkpoint", type=Path, required=True)
    parser.add_argument("--micrograph_dir", type=Path, required=True)
    parser.add_argument(
        "--validation_micrograph_dir",
        type=Path,
        default=None,
        help="Optional explicit validation directory. When set, training uses every image in --micrograph_dir.",
    )
    parser.add_argument(
        "--train-all-support",
        action="store_true",
        help=(
            "Train on every support micrograph and validate on a deterministic, independently sampled "
            "crop stream from the same support set. This preserves an exact N-support protocol instead "
            "of withholding one entire support micrograph from optimization."
        ),
    )
    parser.add_argument("--gt_dir", type=Path, required=True)
    parser.add_argument("--dataset_empiar", default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/lidere_exact_readout"))
    parser.add_argument("--limit-micrographs", type=int, default=0)
    parser.add_argument("--exclude-stem", default="")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--heatmap-window-size", type=int, default=0)
    parser.add_argument("--output-grid", type=int, default=56)
    parser.add_argument("--base-grid", type=int, default=14)
    parser.add_argument("--positive-fraction", type=float, default=0.75)
    parser.add_argument("--jitter-fraction", type=float, default=0.35)
    parser.add_argument("--target-sigma", type=float, default=2.0)
    parser.add_argument("--pos-weight", type=float, default=35.0)
    parser.add_argument("--loss-mode", choices=("weighted_bce", "gaussian_focal", "fidt_mse"), default="weighted_bce")
    parser.add_argument("--target-mode", choices=("gaussian", "fidt"), default="gaussian")
    parser.add_argument("--fidt-alpha", type=float, default=0.02)
    parser.add_argument("--fidt-beta", type=float, default=0.75)
    parser.add_argument("--fidt-cutoff", type=float, default=0.01)
    parser.add_argument("--focal-alpha", type=float, default=2.0)
    parser.add_argument("--focal-beta", type=float, default=4.0)
    parser.add_argument("--lidere-dim", type=int, default=192)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--out-bias", type=float, default=0.0)
    parser.add_argument("--feature-concat-layers", default="3,7,10")
    parser.add_argument("--num-register-tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inference-batch", type=int, default=0)
    parser.add_argument("--reviewer-variant", choices=list("ABCDEFG"), default=None,
                        help="Controlled A-G readout/LoRA comparison; omit for the original LiDeRe training path")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    args = parser.parse_args()
    if args.validation_micrograph_dir is not None and args.train_all_support:
        parser.error("--validation_micrograph_dir and --train-all-support are mutually exclusive")

    config = load_config(args.config)
    checkpoint = resolve_checkpoint(args.baseline_checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = runtime_config(config, checkpoint, args.output_dir)
    empiar = str(args.dataset_empiar or cfg.empiar)
    if args.inference_batch > 0:
        cfg.inference_batch = int(args.inference_batch)
    model, cfg, _ref, _coords = load_model_from_checkpoint(checkpoint, cfg)
    dino_model_name = str(getattr(cfg, "dino_model", ""))
    dino_version = "DINOv2" if "dinov2" in dino_model_name.lower() else "DINOv3" if "dinov3" in dino_model_name.lower() else "DINO"
    model.eval()
    device = next(model.parameters()).device
    for param in model.parameters():
        param.requires_grad_(False)
    use_lora = args.reviewer_variant in {"F", "G"}
    lora_adapters = install_qkv_lora(model.backbone, rank=args.lora_rank, alpha=args.lora_alpha) if use_lora else []

    paths = image_paths(require_path(args.micrograph_dir, "micrograph_dir"))
    if args.exclude_stem:
        excluded = {item.strip() for item in str(args.exclude_stem).split(",") if item.strip()}
        paths = [path for path in paths if path.stem not in excluded]
    if args.limit_micrographs > 0:
        paths = paths[: int(args.limit_micrographs)]
    gt_groups = load_gt_groups(require_path(args.gt_dir, "gt_dir"), empiar)
    paths = [path for path in paths if path.stem in gt_groups]
    if not paths:
        raise FileNotFoundError("No training micrographs with GT were found")

    feature_concat_layers = [] if args.reviewer_variant == "A" else parse_layers(args.feature_concat_layers)
    heatmap_window = int(args.heatmap_window_size or round(PAPER_DIAMETERS.get(empiar, cfg.crop_size) * 4))
    with torch.no_grad():
        dummy = torch.zeros(1, 1, cfg.crop_size, cfg.crop_size, device=device)
        dummy_tokens = dino_patch_tokens(model, dummy, int(args.num_register_tokens), feature_concat_layers)
    token_grid = infer_token_grid(int(dummy_tokens.shape[1]))
    output_grid = int(args.output_grid)
    if int(args.base_grid) * 4 != output_grid:
        raise ValueError("LiDeRe exact readout currently expects output_grid == base_grid * 4")
    if args.reviewer_variant in {"A", "B", "F"}:
        head = LocalCNNReadout(
            token_dim=int(dummy_tokens.shape[-1]), dim=int(args.lidere_dim),
            output_grid=output_grid, out_bias=float(args.out_bias),
        ).to(device)
    elif args.reviewer_variant in {"C", "D", "E", "G"}:
        bias_mode = {"C": "fixed_distance", "D": "implicit2d", "E": "implicit4d", "G": "implicit4d"}[args.reviewer_variant]
        head = LiDeReBiasVariant(
            token_dim=int(dummy_tokens.shape[-1]), dim=int(args.lidere_dim),
            output_grid=output_grid, base_grid=int(args.base_grid), token_grid=token_grid,
            n_heads=int(args.n_heads), out_bias=float(args.out_bias), bias_mode=bias_mode,
        ).to(device)
    else:
        head = LiDeReExactCenterReadout(
            token_dim=int(dummy_tokens.shape[-1]),
            dim=int(args.lidere_dim),
            output_grid=output_grid,
            base_grid=int(args.base_grid),
            token_grid=token_grid,
            n_heads=int(args.n_heads),
            out_bias=float(args.out_bias),
        ).to(device)
    head_parameters = [parameter for parameter in head.parameters() if parameter.requires_grad]
    lora_parameters = [p for adapter in lora_adapters for p in adapter.parameters() if p.requires_grad]
    trainable = head_parameters + lora_parameters
    optimizer = torch.optim.AdamW(
        [{"params": head_parameters, "lr": float(args.lr)},
         {"params": lora_parameters, "lr": float(args.lora_lr)}] if use_lora else head_parameters,
        lr=float(args.lr), weight_decay=float(args.weight_decay),
    )

    if args.validation_micrograph_dir is not None:
        val_paths = image_paths(require_path(args.validation_micrograph_dir, "validation_micrograph_dir"))
        val_paths = [path for path in val_paths if path.stem in gt_groups]
        if not val_paths:
            raise FileNotFoundError("No validation micrographs with GT were found")
        train_paths = paths
        validation_source = "explicit_external_micrographs"
    elif args.train_all_support:
        # The validation dataset below uses a disjoint RNG seed, so validation
        # crops are independent even though the five support micrographs are
        # shared. No extra annotated micrograph is consumed by this mode.
        train_paths = paths
        val_paths = paths
        validation_source = "independent_crops_from_all_support_micrographs"
    else:
        rng = np.random.default_rng(int(args.seed))
        order = rng.permutation(len(paths))
        val_count = max(1, min(len(paths) // 10, 8))
        val_paths = [paths[int(i)] for i in order[:val_count]]
        train_paths = [paths[int(i)] for i in order[val_count:]] or val_paths
        validation_source = "withheld_support_micrographs"
    samples = max(int(args.steps) * int(args.batch_size), int(args.batch_size))
    train_set = HeatmapCropDataset(
        train_paths,
        gt_groups,
        cfg.crop_size,
        heatmap_window,
        output_grid,
        cfg.normalize_mode,
        samples=samples,
        positive_fraction=float(args.positive_fraction),
        jitter_fraction=float(args.jitter_fraction),
        target_sigma=float(args.target_sigma),
        seed=int(args.seed),
        quantize_target_centers=args.loss_mode == "gaussian_focal" or args.target_mode == "fidt",
        target_mode=args.target_mode,
        fidt_alpha=float(args.fidt_alpha),
        fidt_beta=float(args.fidt_beta),
        fidt_cutoff=float(args.fidt_cutoff),
    )
    val_set = HeatmapCropDataset(
        val_paths,
        gt_groups,
        cfg.crop_size,
        heatmap_window,
        output_grid,
        cfg.normalize_mode,
        samples=max(256, int(args.batch_size) * 8),
        positive_fraction=float(args.positive_fraction),
        jitter_fraction=float(args.jitter_fraction),
        target_sigma=float(args.target_sigma),
        seed=int(args.seed) + 99991,
        quantize_target_centers=args.loss_mode == "gaussian_focal" or args.target_mode == "fidt",
        target_mode=args.target_mode,
        fidt_alpha=float(args.fidt_alpha),
        fidt_beta=float(args.fidt_beta),
        fidt_cutoff=float(args.fidt_cutoff),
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
        num_workers=max(0, min(int(args.num_workers), 2)),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    progress_path = args.output_dir / "lidere_exact_training_progress.json"
    rows: list[dict[str, Any]] = []
    best_val = float("inf")
    started = time.time()
    atomic_json(
        progress_path,
        {
            "status": "running",
            "step": 0,
            "total_steps": int(args.steps),
            "train_micrographs": len(train_paths),
            "val_micrographs": len(val_paths),
            "train_micrograph_stems": [path.stem for path in train_paths],
            "val_micrograph_stems": [path.stem for path in val_paths],
            "train_all_support": bool(args.train_all_support),
            "validation_source": validation_source,
            "heatmap_window_size": heatmap_window,
            "token_grid": token_grid,
            "output_grid": output_grid,
            "feature_concat_layers": feature_concat_layers,
            "loss_mode": args.loss_mode,
            "target_mode": args.target_mode,
            "reviewer_variant": args.reviewer_variant,
            "trainable_parameters": sum(p.numel() for p in trainable),
        },
    )
    iterator = iter(train_loader)
    for step in tqdm(range(1, int(args.steps) + 1), desc="LiDeRe exact readout training"):
        try:
            patch, target = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            patch, target = next(iterator)
        patch = patch.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        token_fn = dino_patch_tokens_with_grad if use_lora else dino_patch_tokens
        logits = head(token_fn(model, patch, int(args.num_register_tokens), feature_concat_layers))
        loss = heatmap_loss(
            logits,
            target,
            args.loss_mode,
            float(args.pos_weight),
            float(args.focal_alpha),
            float(args.focal_beta),
        )
        loss.backward()
        optimizer.step()

        if step == 1 or step % max(1, int(args.steps) // 20) == 0 or step == int(args.steps):
            val_loss = evaluate_loss(
                model,
                head,
                val_loader,
                device,
                float(args.pos_weight),
                args.loss_mode,
                float(args.focal_alpha),
                float(args.focal_beta),
                int(args.num_register_tokens),
                feature_concat_layers,
                max_batches=8,
            )
            row = {
                "step": int(step),
                "train_loss": float(loss.detach().cpu()),
                "val_loss": float(val_loss),
                "elapsed_seconds": time.time() - started,
            }
            rows.append(row)
            write_rows(args.output_dir / "training_log.csv", rows)
            if val_loss < best_val:
                best_val = float(val_loss)
                torch.save(
                    {
                        "head_type": "reviewer_ag_readout" if args.reviewer_variant else "lidere_exact_center_readout",
                        "head": head.state_dict(),
                        **({"lora": lora_state(model.backbone),
                            "lora_config": {"rank": args.lora_rank, "alpha": args.lora_alpha}} if use_lora else {}),
                        "head_config": {
                            "head_type": "reviewer_ag_readout" if args.reviewer_variant else "lidere_exact_center_readout",
                            "variant": args.reviewer_variant,
                            "token_dim": int(dummy_tokens.shape[-1]),
                            "dim": int(args.lidere_dim),
                            "output_grid": int(output_grid),
                            "base_grid": int(args.base_grid),
                            "token_grid": int(token_grid),
                            "n_heads": int(args.n_heads),
                            "out_bias": float(args.out_bias),
                            "num_register_tokens": int(args.num_register_tokens),
                            "feature_concat_layers": feature_concat_layers,
                        },
                        "train_config": {
                            "baseline_checkpoint": str(checkpoint),
                            "config": str(args.config),
                            "empiar": empiar,
                            "data_root": cfg.data_root,
                            "crop_size": cfg.crop_size,
                            "normalize_mode": cfg.normalize_mode,
                            "heatmap_window_size": heatmap_window,
                            "target_sigma": float(args.target_sigma),
                            "pos_weight": float(args.pos_weight),
                            "loss_mode": args.loss_mode,
                            "target_mode": args.target_mode,
                            "focal_alpha": float(args.focal_alpha),
                            "focal_beta": float(args.focal_beta),
                            "fidt_alpha": float(args.fidt_alpha),
                            "fidt_beta": float(args.fidt_beta),
                            "fidt_cutoff": float(args.fidt_cutoff),
                            "quantize_target_centers": args.loss_mode == "gaussian_focal" or args.target_mode == "fidt",
                            "positive_fraction": float(args.positive_fraction),
                            "seed": int(args.seed),
                            "trainable_parameters": sum(p.numel() for p in trainable),
                            "lora_lr": float(args.lora_lr) if use_lora else None,
                            "train_all_support": bool(args.train_all_support),
                            "validation_source": validation_source,
                            "train_micrograph_stems": [path.stem for path in train_paths],
                            "val_micrograph_stems": [path.stem for path in val_paths],
                            "jitter_fraction": float(args.jitter_fraction),
                            "trainable_component": "LoRA + readout" if use_lora else "readout only",
                            "dino_frozen": not use_lora,
                            "dino_version": dino_version,
                            "dino_model": dino_model_name,
                            "dinov3_frozen": dino_version == "DINOv3",
                            "dinov2_frozen": dino_version == "DINOv2",
                            "official_lidere_structure_port": True,
                        },
                        "best_val_loss": best_val,
                    },
                    args.output_dir / "best_lidere_exact_readout.pt",
                )
            elapsed = time.time() - started
            atomic_json(
                progress_path,
                {
                    "status": "running",
                    "step": int(step),
                    "total_steps": int(args.steps),
                    "percent": 100.0 * step / max(1, int(args.steps)),
                    "train_loss": float(loss.detach().cpu()),
                    "val_loss": float(val_loss),
                    "best_val_loss": float(best_val),
                    "elapsed_seconds": elapsed,
                    "eta_seconds": elapsed / max(1, step) * max(0, int(args.steps) - step),
                    "feature_concat_layers": feature_concat_layers,
                    "loss_mode": args.loss_mode,
                    "target_mode": args.target_mode,
                    "train_all_support": bool(args.train_all_support),
                    "validation_source": validation_source,
                },
            )

    save_preview(
        model,
        head,
        val_loader,
        device,
        args.output_dir / "lidere_exact_preview.png",
        int(args.num_register_tokens),
        feature_concat_layers,
    )
    atomic_json(
        progress_path,
        {
            "status": "done",
            "step": int(args.steps),
            "total_steps": int(args.steps),
            "percent": 100.0,
            "best_val_loss": float(best_val),
            "elapsed_seconds": time.time() - started,
            "checkpoint": str(args.output_dir / "best_lidere_exact_readout.pt"),
            "train_micrograph_stems": [path.stem for path in train_paths],
            "val_micrograph_stems": [path.stem for path in val_paths],
            "train_all_support": bool(args.train_all_support),
            "validation_source": validation_source,
            "feature_concat_layers": feature_concat_layers,
            "loss_mode": args.loss_mode,
            "target_mode": args.target_mode,
            "dino_version": dino_version,
            "dino_model": dino_model_name,
        },
    )
    print("LiDeRe exact readout training summary")
    print(f"- train micrographs: {len(train_paths)}")
    print(f"- val micrographs: {len(val_paths)}")
    print(f"- feature concat layers: {feature_concat_layers}")
    print(f"- loss mode: {args.loss_mode}")
    print(f"- target mode: {args.target_mode}")
    print(f"- DINO backbone: {dino_version} ({dino_model_name})")
    print(f"- DINO token dim: {int(dummy_tokens.shape[-1])}")
    print(f"- output grid: {output_grid}x{output_grid}")
    print(f"- best val loss: {best_val:.6f}")
    print(f"- checkpoint: {args.output_dir / 'best_lidere_exact_readout.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
