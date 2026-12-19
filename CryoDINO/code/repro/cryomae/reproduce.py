#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image, ImageSequence
from timm.models.vision_transformer import Block
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


PAPER_DIAMETERS = {
    "10017": 108,
    "10028": 224,
    "10075": 233,
    "10077": 216,
    "10081": 154,
    "10093": 172,
    "10096": 84,
    "10291": 130,
    "10345": 149,
    "10532": 174,
    "11051": 214,
    "11056": 164,
    "11057": 186,
    "11183": 159,
}

PRETRAIN_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".mrc", ".mrcs")


def has_pretrain_images(directory: Path) -> bool:
    return any(
        path.is_file() and path.suffix.lower() in PRETRAIN_IMAGE_EXTENSIONS
        for path in directory.rglob("*")
    )


@dataclass
class RunConfig:
    empiar: str
    data_root: str
    output_dir: str
    seed: int = 0
    reference_stem: str = ""
    exemplar_file: str = ""
    exemplars: int = 15
    unlabeled_regions: int = 512
    unlabeled_ratio: float = 0.0
    augment_exemplars: bool = False
    pretrain_unlabeled_regions: int = 0
    pretrain_empiars: str = ""
    pretrain_regions_per_micrograph: int = 50
    pretrain_max_micrographs: int = 200
    crop_size: int = 224
    window_size: int = 0
    patch_size: int = 16
    mask_ratio: float = 0.75
    stride: int = 28
    alpha: float = 0.7
    tau: float = 0.02
    beta: float = 5.0
    pi_hat: float = 0.018
    scs_denominator: str = "mass"
    steps: int = 200
    pretrain_steps: int = 0
    init_checkpoint: str = ""
    batch_pos: int = 15
    batch_unlabeled: int = 64
    lr: float = 1e-4
    weight_decay: float = 0.05
    optimizer: str = "adamw"
    freeze_encoder_blocks: int = 0
    backbone: str = "dino"
    dino_model: str = "vit_base_patch16_dinov3"
    dino_pretrained: bool = True
    dino_checkpoint: str = ""
    dino_rescale_input: bool = True
    mlp_hidden_dim: int = 512
    mlp_output_dim: int = 768
    embed_dim: int = 192
    depth: int = 4
    num_heads: int = 3
    decoder_dim: int = 128
    decoder_depth: int = 2
    decoder_heads: int = 4
    use_cls_token: bool = True
    feature_pool: str = "cls"
    scs_on_masked: bool = True
    normalize_mode: str = "patch"
    circular_mask: bool = False
    circular_mask_radius_factor: float = 0.5
    inference_batch: int = 256
    limit_micrographs: int | None = None
    threshold_method: str = "density"
    threshold_quantile: float = 0.985
    threshold_search_fraction: float = 1.0
    threshold_percentile: float = 99.5
    threshold_topk: int = 100
    fixed_threshold: float = 0.5
    local_maxima: bool = False
    suppression_method: str = "box"
    nms_iou: float = 0.5
    nms_distance_factor: float = 0.5
    device: str = "cuda"
    pick_only: bool = False
    pick_workers: int = 1
    hard_negative_dir: str = ""
    use_hard_negatives: bool = False
    hard_negative_per_batch: int = 64
    hard_negative_loss_weight: float = 1.0
    use_hard_negative_margin_loss: bool = False
    hard_negative_margin: float = 0.0
    use_hard_negative_penalty: bool = False
    lambda_hard: float = 0.5
    hard_negative_prototype_source: str = ""
    hard_negative_penalty_mode: str = "mean"
    hard_negative_prototypes_path: str = ""
    hard_negative_softmax_temperature: float = 0.1


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_float_image(arr: np.ndarray) -> np.ndarray:
    arr = np.array(arr, dtype=np.float32, copy=True)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        arr = arr[..., :3].mean(axis=-1)
    while arr.ndim > 2:
        arr = arr.mean(axis=0)
    arr = np.nan_to_num(arr, copy=False)
    lo = float(arr.min())
    hi = float(arr.max())
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32, copy=False)


def load_gray(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix in {".mrc", ".mrcs", ".map"}:
        import mrcfile

        with mrcfile.open(path, permissive=True) as handle:
            arr = np.asarray(handle.data)
            if arr.ndim == 3:
                arr = arr.mean(axis=0, dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(f"Expected a 2D micrograph or 3D movie stack, got {arr.shape} from {path}")
            return normalize_float_image(arr)
    if suffix in {".tif", ".tiff"}:
        import tifffile

        try:
            arr = tifffile.imread(path)
        except ValueError as exc:
            if "imagecodecs" not in str(exc):
                raise
            with Image.open(path) as image:
                arr = np.stack(
                    [np.asarray(frame, dtype=np.float32) for frame in ImageSequence.Iterator(image)],
                    axis=0,
                )
        if arr.ndim == 3:
            arr = arr.mean(axis=0, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2D micrograph or 3D movie stack, got {arr.shape} from {path}")
        return normalize_float_image(arr)
    with Image.open(path) as image:
        arr = np.asarray(image.convert("L"), dtype=np.float32)
    return arr / 255.0


def effective_window_size(cfg: RunConfig) -> int:
    return int(cfg.window_size or PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size))


def resize_region(region: np.ndarray, size: int) -> np.ndarray:
    if region.shape == (size, size):
        return region.astype(np.float32, copy=False)
    image = Image.fromarray(region.astype(np.float32, copy=False), mode="F")
    return np.asarray(image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)


def crop_center(image: np.ndarray, x: float, y: float, size: int) -> np.ndarray:
    half = size // 2
    cx, cy = int(round(x)), int(round(y))
    x0, x1 = cx - half, cx - half + size
    y0, y1 = cy - half, cy - half + size
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - image.shape[1]), max(0, y1 - image.shape[0])
    if pad_l or pad_t or pad_r or pad_b:
        image = np.pad(image, ((pad_t, pad_b), (pad_l, pad_r)), mode="edge")
        x0 += pad_l
        x1 += pad_l
        y0 += pad_t
        y1 += pad_t
    return image[y0:y1, x0:x1]


def prepare_region(
    image: np.ndarray,
    x: float,
    y: float,
    window_size: int,
    input_size: int,
    normalize_mode: str,
    circular_mask: bool = False,
    circular_mask_radius_factor: float = 0.5,
) -> torch.Tensor:
    patch = normalize_patch(resize_region(crop_center(image, x, y, window_size), input_size), normalize_mode)
    if circular_mask:
        patch = apply_circular_mask(patch, circular_mask_radius_factor)
    return patch


def normalize_patch(patch: np.ndarray, mode: str) -> torch.Tensor:
    patch = patch.astype(np.float32, copy=True)
    if mode == "patch":
        mean = float(patch.mean())
        std = float(patch.std())
        patch = (patch - mean) / (std + 1e-6)
    elif mode == "range":
        pass
    else:
        raise ValueError(f"Unsupported normalize mode: {mode}")
    return torch.from_numpy(patch[None, :, :])


def apply_circular_mask(patch: torch.Tensor, radius_factor: float = 0.5) -> torch.Tensor:
    if radius_factor <= 0:
        raise ValueError("Circular mask radius factor must be positive")
    _, h, w = patch.shape
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    radius = min(h, w) * radius_factor
    mask = ((xx.float() - cx) ** 2 + (yy.float() - cy) ** 2) <= radius**2
    return patch * mask.to(dtype=patch.dtype).unsqueeze(0)


class CryoPPP:
    def __init__(self, data_root: Path, empiar: str) -> None:
        self.data_root = data_root
        self.empiar = empiar
        self.root = data_root / empiar
        self.micrograph_dir = self.root / "micrographs"
        self.gt_csv = self.root / "ground_truth" / f"empiar-{empiar}_particles_selected.csv"
        if not self.gt_csv.exists():
            raise FileNotFoundError(self.gt_csv)
        self.coords = pd.read_csv(self.gt_csv)
        self.coords["stem"] = self.coords["Micrographs Filename"].map(lambda x: Path(str(x)).stem)
        self.image_paths = {
            p.stem: p
            for p in sorted(self.micrograph_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in PRETRAIN_IMAGE_EXTENSIONS
        }
        self.coords = self.coords[self.coords["stem"].isin(self.image_paths)].copy()
        self.grouped = {
            stem: group[["X-Coordinate", "Y-Coordinate"]].to_numpy(dtype=np.float32)
            for stem, group in self.coords.groupby("stem")
        }
        self.stems = sorted(self.grouped)

    def reference_stem(self, min_particles: int, seed: int, requested: str = "") -> str:
        if requested:
            if requested not in self.grouped:
                raise ValueError(f"Reference micrograph {requested!r} is not in EMPIAR-{self.empiar}")
            if len(self.grouped[requested]) < min_particles:
                raise ValueError(f"Reference micrograph {requested!r} has fewer than {min_particles} particles")
            return requested
        candidates = [s for s in self.stems if len(self.grouped[s]) >= min_particles]
        if not candidates:
            raise RuntimeError(f"No micrograph has {min_particles} particles")
        return str(np.random.default_rng(seed).choice(candidates))


def load_exemplar_coords(path: Path, exemplars: int) -> list[list[float]]:
    if not path.exists():
        raise FileNotFoundError(path)
    coords: list[list[float]] = []
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        raw = data.get("coords", data) if isinstance(data, dict) else data
        coords = [[float(row[0]), float(row[1])] for row in raw]
    else:
        with path.open(newline="") as handle:
            sample = handle.read(4096)
            handle.seek(0)
            has_header = csv.Sniffer().has_header(sample)
            if has_header:
                reader = csv.DictReader(handle)
                for row in reader:
                    x = row.get("x", row.get("X-Coordinate", row.get("CoordinateX")))
                    y = row.get("y", row.get("Y-Coordinate", row.get("CoordinateY")))
                    if x is None or y is None:
                        values = list(row.values())
                        x, y = values[0], values[1]
                    coords.append([float(x), float(y)])
            else:
                reader = csv.reader(handle)
                for row in reader:
                    if len(row) >= 2:
                        coords.append([float(row[0]), float(row[1])])
    if len(coords) < exemplars:
        raise ValueError(f"{path} contains {len(coords)} exemplar coordinates, fewer than requested {exemplars}")
    return coords[:exemplars]


def sample_unlabeled_regions(
    image: np.ndarray,
    input_size: int,
    window_size: int,
    normalize_mode: str,
    count: int,
    seed: int | np.random.Generator,
    circular_mask: bool = False,
    circular_mask_radius_factor: float = 0.5,
) -> list[torch.Tensor]:
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    regions = []
    h, w = image.shape
    half = window_size // 2
    for _ in range(count):
        x = rng.integers(half, max(half + 1, w - half))
        y = rng.integers(half, max(half + 1, h - half))
        regions.append(
            prepare_region(
                image,
                x,
                y,
                window_size,
                input_size,
                normalize_mode,
                circular_mask=circular_mask,
                circular_mask_radius_factor=circular_mask_radius_factor,
            )
        )
    return regions


def load_saved_patch(path: Path, expected_size: int) -> torch.Tensor:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path).astype(np.float32, copy=False)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
            arr = arr[..., 0]
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2D patch in {path}, got shape {arr.shape}")
        if arr.shape != (expected_size, expected_size):
            arr = resize_region(arr, expected_size)
        return torch.from_numpy(arr[None, :, :].astype(np.float32, copy=False))
    if suffix in {".pt", ".pth"}:
        tensor = torch.load(path, map_location="cpu")
        if isinstance(tensor, dict):
            tensor = tensor.get("patch", tensor.get("image"))
        if not torch.is_tensor(tensor):
            raise ValueError(f"Expected tensor or dict with patch/image tensor in {path}")
        tensor = tensor.detach().cpu().float()
        while tensor.ndim > 3:
            tensor = tensor.squeeze(0)
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 3:
            raise ValueError(f"Expected patch tensor with 2 or 3 dims in {path}, got {tuple(tensor.shape)}")
        if tensor.shape[0] != 1:
            tensor = tensor[:1]
        if tensor.shape[-2:] != (expected_size, expected_size):
            image = tensor.squeeze(0).numpy()
            tensor = torch.from_numpy(resize_region(image, expected_size)[None, :, :])
        return tensor
    image = load_gray(path)
    if image.shape != (expected_size, expected_size):
        image = resize_region(image, expected_size)
    return torch.from_numpy(image[None, :, :].astype(np.float32, copy=False))


def hard_negative_paths(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    metadata = directory / "hard_negative_metadata.csv"
    paths: list[Path] = []
    if metadata.exists():
        try:
            table = pd.read_csv(metadata)
            if "patch_path" in table.columns:
                for value in table["patch_path"].dropna():
                    path = Path(str(value)).expanduser()
                    if not path.is_absolute():
                        path = directory / path
                    if path.exists():
                        paths.append(path)
        except Exception as exc:
            print(f"Warning: failed to read hard negative metadata {metadata}: {exc}", flush=True)
    if not paths:
        for suffix in ("*.npy", "*.pt", "*.pth", "*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.mrc", "*.mrcs"):
            paths.extend(sorted(directory.rglob(suffix)))
    return sorted(set(paths))


def load_hard_negative_patches(directory: str | Path, expected_size: int) -> list[torch.Tensor]:
    if not directory:
        return []
    root = Path(directory).expanduser()
    if not root.exists():
        print(f"Warning: hard_negative_dir does not exist, skipping hard negatives: {root}", flush=True)
        return []
    patches: list[torch.Tensor] = []
    for path in hard_negative_paths(root):
        try:
            patches.append(load_saved_patch(path, expected_size))
        except Exception as exc:
            print(f"Warning: failed to load hard negative patch {path}: {exc}", flush=True)
    if not patches:
        print(f"Warning: no usable hard negative patches found under {root}", flush=True)
    return patches


def model_state_signature(model: nn.Module) -> str:
    hasher = hashlib.sha1()
    state = model.state_dict()
    keys = [key for key in state if key.startswith("projector.")]
    if not keys:
        keys = sorted(state)[:16]
    for key in sorted(keys):
        value = state[key].detach().cpu().contiguous()
        hasher.update(key.encode("utf-8"))
        hasher.update(str(tuple(value.shape)).encode("utf-8"))
        hasher.update(value.numpy().tobytes())
    return hasher.hexdigest()


@torch.no_grad()
def hard_negative_prototype(model: nn.Module, cfg: RunConfig) -> torch.Tensor | None:
    source = cfg.hard_negative_prototype_source or cfg.hard_negative_dir
    if source:
        source_root = Path(source).expanduser()
        cache_path = source_root / "hard_negative_prototype.pt" if source_root.is_dir() else None
    else:
        cache_path = None
    signature = model_state_signature(model)
    device = next(model.parameters()).device
    if cache_path is not None and cache_path.exists():
        try:
            cached = torch.load(cache_path, map_location="cpu")
            if isinstance(cached, dict) and cached.get("signature") == signature and torch.is_tensor(cached.get("prototype")):
                print(f"Loaded hard negative prototype cache: {cache_path}", flush=True)
                return F.normalize(cached["prototype"].to(device), dim=0)
        except Exception as exc:
            print(f"Warning: failed to load hard negative prototype cache {cache_path}: {exc}", flush=True)
    patches = load_hard_negative_patches(source, cfg.crop_size)
    if not patches:
        return None
    feats = []
    model.eval()
    for start in range(0, len(patches), max(1, cfg.inference_batch)):
        batch = torch.stack(patches[start : start + max(1, cfg.inference_batch)]).to(device)
        feats.append(model.features(batch))
    proto = torch.cat(feats, dim=0).mean(dim=0)
    proto = F.normalize(proto, dim=0)
    if cache_path is not None:
        try:
            tmp_path = cache_path.with_suffix(f".pt.tmp.{os.getpid()}")
            torch.save({"signature": signature, "count": len(patches), "prototype": proto.detach().cpu()}, tmp_path)
            tmp_path.replace(cache_path)
            print(f"Saved hard negative prototype cache: {cache_path}", flush=True)
        except Exception as exc:
            print(f"Warning: failed to save hard negative prototype cache {cache_path}: {exc}", flush=True)
    return proto


def load_hard_negative_prototypes(path: str | Path, device: torch.device | None = None) -> torch.Tensor | None:
    if not path:
        return None
    proto_path = Path(path).expanduser()
    if not proto_path.exists():
        print(f"Warning: hard_negative_prototypes_path does not exist: {proto_path}", flush=True)
        return None
    payload = torch.load(proto_path, map_location="cpu")
    if torch.is_tensor(payload):
        prototypes = payload
    elif isinstance(payload, dict):
        value = payload.get("prototypes", payload.get("prototype"))
        if value is None:
            print(f"Warning: no prototypes tensor found in {proto_path}", flush=True)
            return None
        prototypes = value
    else:
        print(f"Warning: unsupported hard negative prototype payload in {proto_path}", flush=True)
        return None
    prototypes = prototypes.detach().float()
    if prototypes.ndim == 1:
        prototypes = prototypes.unsqueeze(0)
    if prototypes.ndim != 2:
        raise ValueError(f"Hard negative prototypes must have shape [K,D], got {tuple(prototypes.shape)}")
    prototypes = F.normalize(prototypes, dim=-1)
    return prototypes.to(device) if device is not None else prototypes


def hard_negative_reference(model: nn.Module, cfg: RunConfig) -> torch.Tensor | None:
    device = next(model.parameters()).device
    multi = load_hard_negative_prototypes(cfg.hard_negative_prototypes_path, device=device)
    if multi is not None:
        return multi
    proto = hard_negative_prototype(model, cfg)
    if proto is None:
        return None
    if proto.ndim == 1:
        proto = proto.unsqueeze(0)
    return F.normalize(proto, dim=-1)


def hard_negative_penalty(feat: torch.Tensor, hard_reference: torch.Tensor, cfg: RunConfig) -> torch.Tensor:
    reference = hard_reference.to(device=feat.device, dtype=feat.dtype)
    if reference.ndim == 1:
        reference = reference.unsqueeze(0)
    sim_all = feat @ reference.T
    mode = cfg.hard_negative_penalty_mode
    if mode == "mean":
        return sim_all.mean(dim=1)
    if mode == "multi_max":
        return sim_all.max(dim=1).values
    if mode == "multi_softmax":
        temp = max(float(cfg.hard_negative_softmax_temperature), 1e-6)
        return temp * torch.logsumexp(sim_all / temp, dim=1)
    raise ValueError(f"Unknown hard_negative_penalty_mode: {mode}")


def augment_particle_patch(patch: torch.Tensor) -> list[torch.Tensor]:
    return [torch.rot90(patch, k, dims=(-2, -1)).contiguous() for k in range(4)]


class FewShotPatchDataset(Dataset):
    def __init__(
        self,
        image: np.ndarray,
        coords: np.ndarray,
        input_size: int,
        window_size: int,
        normalize_mode: str,
        exemplars: int,
        unlabeled_regions: int,
        unlabeled_ratio: float,
        seed: int,
        exemplar_file: str = "",
        augment_exemplars: bool = False,
        circular_mask: bool = False,
        circular_mask_radius_factor: float = 0.5,
        hard_negative_dir: str = "",
        use_hard_negatives: bool = False,
    ) -> None:
        self.image = image
        self.input_size = input_size
        self.window_size = window_size
        self.normalize_mode = normalize_mode
        rng = np.random.default_rng(seed)
        if exemplar_file:
            self.exemplar_coords = load_exemplar_coords(Path(exemplar_file), exemplars)
            base_positive = [
                prepare_region(
                    image,
                    x,
                    y,
                    window_size,
                    input_size,
                    normalize_mode,
                    circular_mask=circular_mask,
                    circular_mask_radius_factor=circular_mask_radius_factor,
                )
                for x, y in self.exemplar_coords
            ]
        else:
            chosen = rng.choice(len(coords), size=exemplars, replace=False)
            self.exemplar_coords = coords[chosen].astype(float).tolist()
            base_positive = [
                prepare_region(
                    image,
                    *coords[i],
                    window_size,
                    input_size,
                    normalize_mode,
                    circular_mask=circular_mask,
                    circular_mask_radius_factor=circular_mask_radius_factor,
                )
                for i in chosen
            ]
        if augment_exemplars:
            self.positive = [rot for patch in base_positive for rot in augment_particle_patch(patch)]
        else:
            self.positive = base_positive
        if unlabeled_ratio > 0:
            unlabeled_regions = max(1, int(round(len(self.positive) * unlabeled_ratio)))
        self.unlabeled = sample_unlabeled_regions(
            image,
            input_size,
            window_size,
            normalize_mode,
            unlabeled_regions,
            seed,
            circular_mask=circular_mask,
            circular_mask_radius_factor=circular_mask_radius_factor,
        )
        self.hard_negative = (
            load_hard_negative_patches(hard_negative_dir, input_size)
            if use_hard_negatives and hard_negative_dir
            else []
        )

    def __len__(self) -> int:
        lengths = [len(self.positive), len(self.unlabeled)]
        if self.hard_negative:
            lengths.append(len(self.hard_negative))
        return max(lengths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = self.positive[index % len(self.positive)]
        unlab = self.unlabeled[index % len(self.unlabeled)]
        if self.hard_negative:
            hard = self.hard_negative[index % len(self.hard_negative)]
            return pos, unlab, hard
        return pos, unlab


def get_1d_sincos_pos_embed(embed_dim: int, positions: np.ndarray) -> np.ndarray:
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= max(1, embed_dim // 2)
    omega = 1.0 / (10000**omega)
    out = np.einsum("m,d->md", positions.astype(np.float32), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int, cls_token: bool) -> np.ndarray:
    if embed_dim % 4 != 0:
        raise ValueError("2D sin-cos positional embedding requires embed_dim divisible by 4")
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape(2, 1, grid_size, grid_size)
    emb_h = get_1d_sincos_pos_embed(embed_dim // 2, grid[0].reshape(-1))
    emb_w = get_1d_sincos_pos_embed(embed_dim // 2, grid[1].reshape(-1))
    pos_embed = np.concatenate([emb_h, emb_w], axis=1)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim], dtype=np.float32), pos_embed], axis=0)
    return pos_embed


class CryoMAE(nn.Module):
    def __init__(
        self,
        img_size: int,
        patch_size: int,
        in_chans: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        decoder_dim: int,
        decoder_depth: int,
        decoder_heads: int,
        use_cls_token: bool = True,
        feature_pool: str = "cls",
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.use_cls_token = use_cls_token
        self.feature_pool = feature_pool
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_dim = in_chans * patch_size * patch_size
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        extra = 1 if use_cls_token else 0
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + extra, embed_dim), requires_grad=False)
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, qkv_bias=True, norm_layer=norm_layer) for _ in range(depth)])
        self.norm = norm_layer(embed_dim)
        self.decoder_embed = nn.Linear(embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + extra, decoder_dim), requires_grad=False)
        self.decoder_blocks = nn.ModuleList(
            [Block(decoder_dim, decoder_heads, qkv_bias=True, norm_layer=norm_layer) for _ in range(decoder_depth)]
        )
        self.decoder_norm = norm_layer(decoder_dim)
        self.decoder_pred = nn.Linear(decoder_dim, self.patch_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        grid_size = int(self.num_patches**0.5)
        self.pos_embed.data.copy_(
            torch.from_numpy(get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid_size, self.use_cls_token)).float().unsqueeze(0)
        )
        self.decoder_pos_embed.data.copy_(
            torch.from_numpy(get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], grid_size, self.use_cls_token)).float().unsqueeze(0)
        )
        if self.use_cls_token:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.xavier_uniform_(self.patch_embed.weight.view([self.patch_embed.weight.shape[0], -1]))
        if self.patch_embed.bias is not None:
            nn.init.zeros_(self.patch_embed.bias)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.zeros_(module.bias)
                nn.init.ones_(module.weight)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        b, c, h, w = x.shape
        x = x.reshape(b, c, h // p, p, w // p, p)
        x = torch.einsum("bchpwq->bhwpqc", x)
        return x.reshape(b, self.num_patches, p * p * c)

    def random_masking(self, x: torch.Tensor, mask_ratio: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, d = x.shape
        keep = int(n * (1.0 - mask_ratio))
        noise = torch.rand(b, n, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :keep]
        x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, d))
        mask = torch.ones([b, n], device=x.device)
        mask[:, :keep] = 0
        mask = torch.gather(mask, 1, ids_restore)
        return x_masked, mask, ids_restore

    def encode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)

    def pool_encoded(self, encoded: torch.Tensor) -> torch.Tensor:
        if self.use_cls_token and self.feature_pool == "cls":
            pooled = encoded[:, 0]
        else:
            pooled = encoded[:, 1:].mean(dim=1) if self.use_cls_token else encoded.mean(dim=1)
        return F.normalize(pooled, dim=-1)

    def forward(self, x: torch.Tensor, mask_ratio: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target = self.patchify(x)
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        pos_patches = self.pos_embed[:, 1:, :] if self.use_cls_token else self.pos_embed
        tokens = tokens + pos_patches
        tokens, mask, ids_restore = self.random_masking(tokens, mask_ratio)
        if self.use_cls_token:
            cls_token = self.cls_token + self.pos_embed[:, :1, :]
            tokens = torch.cat([cls_token.expand(tokens.shape[0], -1, -1), tokens], dim=1)
        encoded = self.encode_tokens(tokens)
        dec = self.decoder_embed(encoded)
        if self.use_cls_token:
            dec_cls, dec_patches = dec[:, :1, :], dec[:, 1:, :]
        else:
            dec_cls, dec_patches = None, dec
        mask_tokens = self.mask_token.repeat(dec_patches.shape[0], ids_restore.shape[1] - dec_patches.shape[1], 1)
        dec_patches = torch.cat([dec_patches, mask_tokens], dim=1)
        dec_patches = torch.gather(dec_patches, 1, ids_restore.unsqueeze(-1).expand(-1, -1, dec_patches.shape[2]))
        if self.use_cls_token:
            dec = torch.cat([dec_cls, dec_patches], dim=1) + self.decoder_pos_embed
        else:
            dec = dec_patches + self.decoder_pos_embed
        for block in self.decoder_blocks:
            dec = block(dec)
        dec = self.decoder_norm(dec)
        if self.use_cls_token:
            dec = dec[:, 1:, :]
        pred = self.decoder_pred(dec)
        mse = ((pred - target) ** 2).mean(dim=-1)
        loss = (mse * mask).sum() / mask.sum().clamp_min(1.0)
        return loss, pred, self.pool_encoded(encoded)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        pos_patches = self.pos_embed[:, 1:, :] if self.use_cls_token else self.pos_embed
        tokens = tokens + pos_patches
        if self.use_cls_token:
            cls_token = self.cls_token + self.pos_embed[:, :1, :]
            tokens = torch.cat([cls_token.expand(tokens.shape[0], -1, -1), tokens], dim=1)
        encoded = self.encode_tokens(tokens)
        return self.pool_encoded(encoded)


class FrozenDinoMLP(nn.Module):
    def __init__(
        self,
        model_name: str,
        pretrained: bool,
        checkpoint_path: str,
        feature_pool: str,
        hidden_dim: int,
        output_dim: int,
        rescale_input: bool = True,
        input_size: int = 224,
    ) -> None:
        super().__init__()
        if feature_pool not in {"cls", "mean"}:
            raise ValueError(f"Unsupported DINO feature pool: {feature_pool}")
        kwargs: dict[str, object] = {"num_classes": 0, "img_size": int(input_size)}
        if checkpoint_path:
            kwargs["checkpoint_path"] = checkpoint_path
        try:
            self.backbone = timm.create_model(model_name, pretrained=pretrained, **kwargs)
        except TypeError:
            kwargs.pop("img_size", None)
            self.backbone = timm.create_model(model_name, pretrained=pretrained, **kwargs)
        self.input_size = int(input_size)
        self.feature_pool = feature_pool
        self.rescale_input = rescale_input
        self.backbone_dim = int(getattr(self.backbone, "num_features", output_dim))
        self.projector = nn.Sequential(
            nn.Linear(self.backbone_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()
        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def train(self, mode: bool = True) -> "FrozenDinoMLP":
        super().train(mode)
        self.backbone.eval()
        return self

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            raise ValueError(f"DINO expects 1 or 3 input channels, got {x.shape[1]}")
        if self.rescale_input:
            flat = x.flatten(1)
            lo = flat.min(dim=1).values.view(-1, 1, 1, 1)
            hi = flat.max(dim=1).values.view(-1, 1, 1, 1)
            x = (x - lo) / (hi - lo).clamp_min(1e-6)
        return (x - self.image_mean.to(dtype=x.dtype)) / self.image_std.to(dtype=x.dtype)

    def _backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._prepare_input(x)
        with torch.no_grad():
            tokens = self.backbone.forward_features(x)
            if isinstance(tokens, dict):
                if self.feature_pool == "cls" and "x_norm_clstoken" in tokens:
                    feat = tokens["x_norm_clstoken"]
                elif self.feature_pool == "mean" and "x_norm_patchtokens" in tokens:
                    feat = tokens["x_norm_patchtokens"].mean(dim=1)
                elif "features" in tokens:
                    feat = tokens["features"]
                else:
                    values = [value for value in tokens.values() if torch.is_tensor(value)]
                    if not values:
                        raise RuntimeError("DINO forward_features returned no tensor values")
                    feat = values[0]
            elif tokens.ndim == 3:
                feat = tokens[:, 0] if self.feature_pool == "cls" else tokens[:, 1:].mean(dim=1)
            else:
                feat = tokens
        return feat

    def features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self._backbone_features(x)
        return F.normalize(self.projector(feat), dim=-1)

    def forward(self, x: torch.Tensor, mask_ratio: float) -> tuple[torch.Tensor, None, torch.Tensor]:
        feat = self.features(x)
        zero = feat.new_tensor(0.0)
        return zero, None, feat


def self_cross_loss(
    pos_feat: torch.Tensor,
    unlab_feat: torch.Tensor,
    alpha: float,
    tau: float,
    pi_hat: float,
    denominator: str,
) -> torch.Tensor:
    pos_feat = F.normalize(pos_feat, dim=-1)
    unlab_feat = F.normalize(unlab_feat, dim=-1)
    m = pos_feat.shape[0]
    n = unlab_feat.shape[0]
    s_ll = pos_feat @ pos_feat.T
    s_lu = pos_feat @ unlab_feat.T
    s_uu = unlab_feat @ unlab_feat.T
    self_num = s_ll.sum() + 2.0 * pi_hat * s_lu.sum() + (pi_hat**2) * s_uu.sum()
    cross_num = (1.0 - pi_hat) * s_lu.sum() + pi_hat * (1.0 - pi_hat) * s_uu.sum()
    if denominator == "unadjusted":
        self_hat = s_ll.sum() / (m**2)
        cross_hat = s_lu.sum() / (m * n)
    elif denominator == "paper":
        self_hat = self_num / ((m + n) ** 2)
        cross_hat = cross_num / ((m + n) * n)
    elif denominator == "mass":
        positive_mass = m + pi_hat * n
        negative_mass = (1.0 - pi_hat) * n
        self_hat = self_num / (positive_mass**2)
        cross_hat = cross_num / (positive_mass * negative_mass)
    else:
        raise ValueError(f"Unknown SCS denominator mode: {denominator}")
    raw = 1.0 + alpha * cross_hat - (1.0 - alpha) * self_hat
    return torch.clamp(raw, min=tau)


def config_from_dict(data: dict[str, object]) -> RunConfig:
    valid = {field.name for field in fields(RunConfig)}
    return RunConfig(**{key: value for key, value in data.items() if key in valid})


def infer_checkpoint_backbone(model_state: dict[str, torch.Tensor]) -> str:
    if any(key.startswith("backbone.") for key in model_state) and any(
        key.startswith("projector.") for key in model_state
    ):
        return "dino"
    if "mask_token" in model_state or "decoder_pred.weight" in model_state:
        return "mae"
    return "mae"


def checkpoint_config(ckpt: dict[str, object]) -> RunConfig:
    data = dict(ckpt.get("config", {}))
    model_state = ckpt.get("model", {})
    if "backbone" not in data and isinstance(model_state, dict):
        data["backbone"] = infer_checkpoint_backbone(model_state)
    return config_from_dict(data)


def resolve_device(device: str) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    return torch.device(device if torch.cuda.is_available() else "cpu")


def build_model(cfg: RunConfig) -> nn.Module:
    if cfg.backbone == "dino":
        return FrozenDinoMLP(
            model_name=cfg.dino_model,
            pretrained=cfg.dino_pretrained,
            checkpoint_path=cfg.dino_checkpoint,
            feature_pool=cfg.feature_pool,
            hidden_dim=cfg.mlp_hidden_dim,
            output_dim=cfg.mlp_output_dim,
            rescale_input=cfg.dino_rescale_input,
            input_size=cfg.crop_size,
        )
    if cfg.backbone != "mae":
        raise ValueError(f"Unknown backbone: {cfg.backbone}")
    return CryoMAE(
        img_size=cfg.crop_size,
        patch_size=cfg.patch_size,
        in_chans=1,
        embed_dim=cfg.embed_dim,
        depth=cfg.depth,
        num_heads=cfg.num_heads,
        decoder_dim=cfg.decoder_dim,
        decoder_depth=cfg.decoder_depth,
        decoder_heads=cfg.decoder_heads,
        use_cls_token=cfg.use_cls_token,
        feature_pool=cfg.feature_pool,
    )


def make_optimizer(model: nn.Module, cfg: RunConfig) -> torch.optim.Optimizer:
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters remain after freezing")
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(f"Unknown optimizer: {cfg.optimizer}")


def freeze_encoder_blocks(model: nn.Module, count: int) -> None:
    if not isinstance(model, CryoMAE):
        return
    for block in model.blocks[: max(0, count)]:
        for param in block.parameters():
            param.requires_grad = False


@torch.no_grad()
def feature_similarity_stats(
    model: nn.Module,
    positive: torch.Tensor,
    unlabeled: torch.Tensor,
) -> dict[str, float]:
    """Measure the feature separation that stage-1 training is meant to create."""
    model.eval()
    pos_feat = model.features(positive)
    unlab_feat = model.features(unlabeled)
    self_sim = pos_feat @ pos_feat.T
    cross_sim = pos_feat @ unlab_feat.T
    return {
        "positive_self_similarity": float(self_sim.mean().cpu()),
        "positive_unlabeled_similarity": float(cross_sim.mean().cpu()),
        "similarity_margin": float((self_sim.mean() - cross_sim.mean()).cpu()),
    }


def parse_empiar_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def pretrain_micrograph_dirs(data_root: Path, empiar: str) -> list[Path]:
    entry_root = data_root / empiar
    preferred_dirs = [
        candidate
        for candidate in [
            entry_root / "data" / "micrographs",
            entry_root / "data" / "Micrographs",
        ]
        if candidate.is_dir()
    ]
    preferred_dirs = [candidate for candidate in preferred_dirs if has_pretrain_images(candidate)]
    if preferred_dirs:
        return preferred_dirs
    data_dir = entry_root / "data"
    if data_dir.is_dir():
        return [data_dir]
    micrograph_dir = entry_root / "micrographs"
    return [micrograph_dir] if micrograph_dir.is_dir() and has_pretrain_images(micrograph_dir) else []


def pretrain_image_paths(data_root: Path, empiar: str) -> list[Path]:
    paths: list[Path] = []
    for micrograph_dir in pretrain_micrograph_dirs(data_root, empiar):
        paths.extend(
            path
            for path in micrograph_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in PRETRAIN_IMAGE_EXTENSIONS
        )
    return sorted(set(paths))


def selected_pretrain_path_count(cfg: RunConfig) -> int:
    rng = np.random.default_rng(cfg.seed + 15485863)
    total = 0
    for empiar in parse_empiar_list(cfg.pretrain_empiars):
        paths = pretrain_image_paths(Path(cfg.data_root), empiar)
        if cfg.pretrain_max_micrographs and len(paths) > cfg.pretrain_max_micrographs:
            rng.choice(len(paths), size=cfg.pretrain_max_micrographs, replace=False)
            total += cfg.pretrain_max_micrographs
        else:
            total += len(paths)
    return total


def write_pretrain_progress(
    out_dir: Path,
    *,
    status: str,
    current_file: str,
    completed_files: int,
    total_files: int,
    completed_crops: int,
    total_crops: int,
) -> None:
    payload = {
        "status": status,
        "current_file": current_file,
        "completed_files": completed_files,
        "total_files": total_files,
        "completed_crops": completed_crops,
        "total_crops": total_crops,
        "updated_unix": time.time(),
    }
    progress_path = out_dir / "pretrain_crop_progress.json"
    tmp_path = progress_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n")
    tmp_path.replace(progress_path)


def sample_external_pretrain_regions(cfg: RunConfig, out_dir: Path | None = None) -> list[torch.Tensor]:
    empiars = parse_empiar_list(cfg.pretrain_empiars)
    if not empiars:
        return []
    rng = np.random.default_rng(cfg.seed + 15485863)
    regions: list[torch.Tensor] = []
    missing: list[str] = []
    total_files = selected_pretrain_path_count(cfg)
    total_crops = total_files * cfg.pretrain_regions_per_micrograph
    completed_files = 0
    for empiar in empiars:
        paths = pretrain_image_paths(Path(cfg.data_root), empiar)
        if not paths:
            missing.append(empiar)
            continue
        if cfg.pretrain_max_micrographs and len(paths) > cfg.pretrain_max_micrographs:
            chosen = rng.choice(len(paths), size=cfg.pretrain_max_micrographs, replace=False)
            paths = [paths[int(index)] for index in sorted(chosen)]
        window_size = PAPER_DIAMETERS.get(empiar, cfg.crop_size)
        for path in paths:
            if out_dir is not None:
                write_pretrain_progress(
                    out_dir,
                    status="loading",
                    current_file=str(path),
                    completed_files=completed_files,
                    total_files=total_files,
                    completed_crops=completed_files * cfg.pretrain_regions_per_micrograph,
                    total_crops=total_crops,
                )
            try:
                image = load_gray(path)
            except Exception as exc:
                raise RuntimeError(f"Failed to load pre-training image: {path}") from exc
            regions.extend(
                sample_unlabeled_regions(
                    image=image,
                    input_size=cfg.crop_size,
                    window_size=window_size,
                    normalize_mode=cfg.normalize_mode,
                    count=cfg.pretrain_regions_per_micrograph,
                    seed=rng,
                    circular_mask=False,
                )
            )
            completed_files += 1
            if out_dir is not None:
                write_pretrain_progress(
                    out_dir,
                    status="sampled",
                    current_file=str(path),
                    completed_files=completed_files,
                    total_files=total_files,
                    completed_crops=completed_files * cfg.pretrain_regions_per_micrograph,
                    total_crops=total_crops,
                )
    if missing:
        raise FileNotFoundError(
            "Missing CryoMAE pre-training micrographs for EMPIAR IDs: "
            + ", ".join(missing)
            + f". Expected jpg/png/tif/tiff/mrc/mrcs files under {cfg.data_root}/<empiar>/micrographs "
            + "or the official EMPIAR data micrograph directories."
        )
    if not regions:
        raise RuntimeError("No external pre-training regions were sampled")
    return regions


def load_model_from_checkpoint(ckpt_path: Path, runtime_cfg: RunConfig) -> tuple[nn.Module, RunConfig, str, list[list[float]]]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = checkpoint_config(ckpt)
    if cfg.backbone == "mae" and "cls_token" not in ckpt["model"]:
        cfg.use_cls_token = False
        cfg.window_size = cfg.window_size or cfg.crop_size
    if cfg.empiar != runtime_cfg.empiar:
        raise ValueError(f"Checkpoint is for EMPIAR-{cfg.empiar}, not EMPIAR-{runtime_cfg.empiar}")
    for name in [
        "data_root",
        "output_dir",
        "device",
        "limit_micrographs",
        "stride",
        "inference_batch",
        "threshold_method",
        "threshold_quantile",
        "threshold_search_fraction",
        "threshold_percentile",
        "threshold_topk",
        "fixed_threshold",
        "local_maxima",
        "suppression_method",
        "nms_iou",
        "nms_distance_factor",
        "pick_only",
        "pick_workers",
        "window_size",
        "feature_pool",
        "normalize_mode",
        "circular_mask",
        "circular_mask_radius_factor",
        "scs_on_masked",
        "hard_negative_dir",
        "use_hard_negatives",
        "hard_negative_per_batch",
        "hard_negative_loss_weight",
        "use_hard_negative_margin_loss",
        "hard_negative_margin",
        "use_hard_negative_penalty",
        "lambda_hard",
        "hard_negative_prototype_source",
        "hard_negative_penalty_mode",
        "hard_negative_prototypes_path",
        "hard_negative_softmax_temperature",
    ]:
        setattr(cfg, name, getattr(runtime_cfg, name))
    if cfg.backbone == "dino":
        cfg.dino_pretrained = False
        cfg.dino_checkpoint = ""
    model = build_model(cfg).to(resolve_device(cfg.device))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, str(ckpt["reference_stem"]), ckpt["exemplar_coords"]


def train_model(cfg: RunConfig, dataset: CryoPPP, out_dir: Path) -> tuple[nn.Module, str, list[list[float]], list[dict[str, float]]]:
    device = resolve_device(cfg.device)
    ref = dataset.reference_stem(cfg.exemplars, cfg.seed, cfg.reference_stem)
    image = load_gray(dataset.image_paths[ref])
    window_size = effective_window_size(cfg)
    patch_data = FewShotPatchDataset(
        image=image,
        coords=dataset.grouped[ref],
        input_size=cfg.crop_size,
        window_size=window_size,
        normalize_mode=cfg.normalize_mode,
        exemplars=cfg.exemplars,
        unlabeled_regions=cfg.unlabeled_regions,
        unlabeled_ratio=cfg.unlabeled_ratio,
        seed=cfg.seed,
        exemplar_file=cfg.exemplar_file,
        augment_exemplars=cfg.augment_exemplars,
        circular_mask=cfg.circular_mask,
        circular_mask_radius_factor=cfg.circular_mask_radius_factor,
        hard_negative_dir=cfg.hard_negative_dir,
        use_hard_negatives=cfg.use_hard_negatives,
    )
    loader = DataLoader(patch_data, batch_size=1, shuffle=True, drop_last=True)
    init_state: dict[str, torch.Tensor] | None = None
    if cfg.init_checkpoint:
        init_path = Path(cfg.init_checkpoint)
        checkpoint = torch.load(init_path, map_location="cpu")
        checkpoint_cfg = checkpoint_config(checkpoint)
        if checkpoint_cfg.backbone != cfg.backbone:
            raise ValueError(
                f"Initialization checkpoint {init_path} uses backbone={checkpoint_cfg.backbone}, "
                f"but this run uses backbone={cfg.backbone}"
            )
        architecture_fields = ("crop_size", "feature_pool")
        if cfg.backbone == "mae":
            architecture_fields = (
                "crop_size",
                "patch_size",
                "embed_dim",
                "depth",
                "num_heads",
                "decoder_dim",
                "decoder_depth",
                "decoder_heads",
                "use_cls_token",
            )
        elif cfg.backbone == "dino":
            architecture_fields = (
                "crop_size",
                "dino_model",
                "mlp_hidden_dim",
                "mlp_output_dim",
                "feature_pool",
                "dino_rescale_input",
            )
        mismatches = [
            name
            for name in architecture_fields
            if getattr(cfg, name) != getattr(checkpoint_cfg, name)
        ]
        if mismatches:
            raise ValueError(
                f"Initialization checkpoint {init_path} has incompatible architecture fields: "
                + ", ".join(mismatches)
            )
        init_state = checkpoint["model"]
        if cfg.backbone == "dino":
            cfg.dino_pretrained = False
            cfg.dino_checkpoint = ""
    model = build_model(cfg).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    if cfg.pretrain_steps == 0 and cfg.freeze_encoder_blocks > 0:
        freeze_encoder_blocks(model, cfg.freeze_encoder_blocks)
    opt = make_optimizer(model, cfg)
    history = []
    pos_bank = torch.stack(patch_data.positive).to(device)
    unlab_bank = torch.stack(patch_data.unlabeled).to(device)
    hard_bank = torch.stack(patch_data.hard_negative).to(device) if patch_data.hard_negative else None
    if cfg.use_hard_negatives and hard_bank is None:
        print(
            "Warning: use_hard_negatives is true but no hard negative patches were loaded; "
            "training continues with the original self-cross loss.",
            flush=True,
        )
    pretrain_unlabeled_count = cfg.pretrain_unlabeled_regions or cfg.unlabeled_regions
    pretrain_steps = cfg.pretrain_steps if cfg.backbone == "mae" else 0
    if pretrain_steps > 0 and cfg.pretrain_empiars:
        pretrain_unlab_bank = torch.stack(sample_external_pretrain_regions(cfg, out_dir)).to(device)
    elif pretrain_steps > 0 and pretrain_unlabeled_count != cfg.unlabeled_regions:
        pretrain_unlabeled = sample_unlabeled_regions(
            image=image,
            input_size=cfg.crop_size,
            window_size=window_size,
            normalize_mode=cfg.normalize_mode,
            count=pretrain_unlabeled_count,
            seed=cfg.seed + 104729,
        )
        pretrain_unlab_bank = torch.stack(pretrain_unlabeled).to(device)
    else:
        pretrain_unlab_bank = unlab_bank
    rng = np.random.default_rng(cfg.seed)
    pretrain_order = rng.permutation(len(pretrain_unlab_bank))
    pretrain_cursor = 0
    iterator = iter(loader)
    total_steps = pretrain_steps + cfg.steps
    for step in tqdm(range(total_steps), desc="training"):
        if step == pretrain_steps and pretrain_steps > 0 and cfg.freeze_encoder_blocks > 0:
            pretrain_stats = feature_similarity_stats(model, pos_bank, unlab_bank)
            pretrain_row = {"step": float(step), "phase": "pretrain_complete", **pretrain_stats}
            history.append(pretrain_row)
            print(pretrain_row)
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "reference_stem": ref,
                    "exemplar_coords": patch_data.exemplar_coords,
                    "feature_stats": pretrain_stats,
                },
                out_dir / "model_pretrain.pt",
            )
            freeze_encoder_blocks(model, cfg.freeze_encoder_blocks)
            opt = make_optimizer(model, cfg)
        try:
            _batch_item = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            _batch_item = next(iterator)
        opt.zero_grad(set_to_none=True)
        hard_loss = torch.tensor(0.0, device=device)
        s_lh_mean = torch.tensor(0.0, device=device)
        num_hard_used = 0
        if step < pretrain_steps:
            if pretrain_cursor >= len(pretrain_order):
                pretrain_order = rng.permutation(len(pretrain_unlab_bank))
                pretrain_cursor = 0
            batch_indices = pretrain_order[
                pretrain_cursor : pretrain_cursor + min(cfg.batch_unlabeled, len(pretrain_unlab_bank))
            ]
            pretrain_cursor += len(batch_indices)
            batch = pretrain_unlab_bank[batch_indices]
            mse, _, _ = model(batch, cfg.mask_ratio)
            loss = mse
            scs = torch.tensor(0.0, device=device)
        else:
            pos_idx = rng.choice(len(pos_bank), size=min(cfg.batch_pos, len(pos_bank)), replace=True)
            unlab_idx = rng.choice(len(unlab_bank), size=min(cfg.batch_unlabeled, len(unlab_bank)), replace=False)
            pos = pos_bank[pos_idx]
            unlab = unlab_bank[unlab_idx]
            hard = None
            if hard_bank is not None and cfg.hard_negative_per_batch > 0:
                num_hard_used = min(cfg.hard_negative_per_batch, len(hard_bank))
                hard_idx = rng.choice(len(hard_bank), size=num_hard_used, replace=len(hard_bank) < num_hard_used)
                hard = hard_bank[hard_idx]
            batch_parts = [pos, unlab]
            if hard is not None:
                batch_parts.append(hard)
            batch = torch.cat(batch_parts, dim=0)
            if cfg.backbone == "dino":
                mse = torch.tensor(0.0, device=device)
                feat = model.features(batch)
            else:
                mse, _, masked_feat = model(batch, cfg.mask_ratio)
                feat = masked_feat if cfg.scs_on_masked else model.features(batch)
            pos_feat = feat[: len(pos)]
            unlab_end = len(pos) + len(unlab)
            unlab_feat = feat[len(pos) : unlab_end]
            scs = self_cross_loss(pos_feat, unlab_feat, cfg.alpha, cfg.tau, cfg.pi_hat, cfg.scs_denominator)
            if hard is not None:
                hard_feat = feat[unlab_end:]
                s_lh = F.normalize(pos_feat, dim=-1) @ F.normalize(hard_feat, dim=-1).T
                s_lh_mean = s_lh.mean()
                if cfg.use_hard_negative_margin_loss:
                    hard_loss = F.relu(s_lh - cfg.hard_negative_margin).mean()
                else:
                    hard_loss = s_lh_mean
            base_loss = cfg.beta * scs if cfg.backbone == "dino" else mse + cfg.beta * scs
            loss = base_loss + cfg.hard_negative_loss_weight * hard_loss
        loss.backward()
        opt.step()
        if step == 0 or (step + 1) % max(1, total_steps // 10) == 0:
            row = {
                "step": float(step + 1),
                "loss": float(loss.detach().cpu()),
                "mse": float(mse.detach().cpu()),
                "scs": float(scs.detach().cpu()),
                "hard_negative_loss": float(hard_loss.detach().cpu()),
                "S_lh_mean": float(s_lh_mean.detach().cpu()),
                "num_hard_negatives_used": float(num_hard_used),
                "hard_negative_margin_loss_enabled": float(cfg.use_hard_negative_margin_loss),
                "hard_negative_margin": float(cfg.hard_negative_margin),
            }
            history.append(row)
            print(row)
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(cfg),
            "reference_stem": ref,
            "exemplar_coords": patch_data.exemplar_coords,
        },
        out_dir / "model.pt",
    )
    with (out_dir / "exemplars.json").open("w") as handle:
        json.dump({"reference_stem": ref, "coords": patch_data.exemplar_coords}, handle, indent=2)
    return model, ref, patch_data.exemplar_coords, history


def exemplar_features(model: nn.Module, dataset: CryoPPP, ref: str, exemplar_coords: list[list[float]], cfg: RunConfig) -> torch.Tensor:
    device = next(model.parameters()).device
    image = load_gray(dataset.image_paths[ref])
    coords = np.asarray(exemplar_coords, dtype=np.float32)
    window_size = effective_window_size(cfg)
    patches = torch.stack(
        [
            prepare_region(
                image,
                x,
                y,
                window_size,
                cfg.crop_size,
                cfg.normalize_mode,
                circular_mask=cfg.circular_mask,
                circular_mask_radius_factor=cfg.circular_mask_radius_factor,
            )
            for x, y in coords
        ]
    ).to(device)
    model.eval()
    with torch.no_grad():
        return model.features(patches)


def sliding_patches(
    image: np.ndarray,
    window_size: int,
    input_size: int,
    stride: int,
    normalize_mode: str,
    circular_mask: bool = False,
    circular_mask_radius_factor: float = 0.5,
) -> tuple[list[tuple[int, int]], torch.Tensor]:
    h, w = image.shape
    xs = list(range(0, max(1, w - window_size + 1), stride))
    ys = list(range(0, max(1, h - window_size + 1), stride))
    if xs[-1] != w - window_size:
        xs.append(max(0, w - window_size))
    if ys[-1] != h - window_size:
        ys.append(max(0, h - window_size))
    coords = []
    patches = []
    for y0 in ys:
        for x0 in xs:
            patch = image[y0 : y0 + window_size, x0 : x0 + window_size]
            coords.append((x0 + window_size // 2, y0 + window_size // 2))
            tensor = normalize_patch(resize_region(patch, input_size), normalize_mode)
            if circular_mask:
                tensor = apply_circular_mask(tensor, circular_mask_radius_factor)
            patches.append(tensor)
    return coords, torch.stack(patches)


def auto_threshold(
    scores: np.ndarray,
    method: str,
    quantile: float,
    search_fraction: float,
    k: int = 5,
    *,
    percentile: float = 99.5,
    topk: int = 100,
    fixed_threshold: float = 0.5,
) -> float:
    if len(scores) == 0:
        return 1.0
    if method == "quantile":
        return float(np.quantile(scores, quantile))
    if method == "percentile":
        pct = percentile * 100.0 if percentile <= 1.0 else percentile
        return float(np.percentile(scores, np.clip(pct, 0.0, 100.0)))
    if method == "fixed":
        return float(fixed_threshold)
    if method == "topk":
        k_top = max(1, min(int(topk), len(scores)))
        return float(np.partition(scores, len(scores) - k_top)[len(scores) - k_top])
    if method == "knn":
        method = "density"
    if method != "density":
        raise ValueError(f"Unknown threshold method: {method}")
    ordered = np.sort(scores)[::-1]
    if len(ordered) <= k + 2:
        return float(np.quantile(scores, quantile))
    avg = np.zeros_like(ordered)
    for i in range(len(ordered)):
        left = i - 1
        right = i + 1
        total = 0.0
        count = 0
        neighbor_count = min(k, len(ordered) - 1)
        while count < neighbor_count:
            left_dist = ordered[left] - ordered[i] if left >= 0 else np.inf
            right_dist = ordered[i] - ordered[right] if right < len(ordered) else np.inf
            if left_dist <= right_dist:
                total += float(left_dist)
                left -= 1
            else:
                total += float(right_dist)
                right += 1
            count += 1
        avg[i] = total / max(1, neighbor_count)
    changes = np.abs(np.diff(avg))
    hi = max(k + 2, min(len(changes), int(len(changes) * search_fraction)))
    idx = int(np.argmax(changes[:hi]) + 1)
    threshold = float(ordered[idx])
    if not np.isfinite(threshold):
        threshold = float(np.quantile(scores, quantile))
    return threshold


def center_box_iou(a: np.ndarray, b: np.ndarray, diameter: float) -> np.ndarray:
    ax0, ay0 = a[:, 0] - diameter / 2, a[:, 1] - diameter / 2
    ax1, ay1 = a[:, 0] + diameter / 2, a[:, 1] + diameter / 2
    bx0, by0 = b[:, 0] - diameter / 2, b[:, 1] - diameter / 2
    bx1, by1 = b[:, 0] + diameter / 2, b[:, 1] + diameter / 2
    ix0 = np.maximum(ax0[:, None], bx0[None, :])
    iy0 = np.maximum(ay0[:, None], by0[None, :])
    ix1 = np.minimum(ax1[:, None], bx1[None, :])
    iy1 = np.minimum(ay1[:, None], by1[None, :])
    inter = np.maximum(0, ix1 - ix0) * np.maximum(0, iy1 - iy0)
    area = diameter * diameter
    return inter / (2 * area - inter + 1e-6)


def nms(coords: np.ndarray, scores: np.ndarray, diameter: float, iou_thr: float) -> np.ndarray:
    if len(coords) == 0:
        return np.array([], dtype=np.int64)
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = center_box_iou(coords[[i]], coords[order[1:]], diameter)[0]
        order = order[1:][ious < iou_thr]
    return np.array(keep, dtype=np.int64)


def distance_nms(coords: np.ndarray, scores: np.ndarray, min_distance: float) -> np.ndarray:
    if len(coords) == 0:
        return np.array([], dtype=np.int64)
    if min_distance <= 0:
        return np.argsort(-scores).astype(np.int64)
    order = np.argsort(-scores)
    keep: list[int] = []
    min_distance_sq = float(min_distance) ** 2
    cell_size = float(min_distance)
    cells: dict[tuple[int, int], list[int]] = {}
    for i in order:
        x, y = float(coords[i, 0]), float(coords[i, 1])
        cell = (int(math.floor(x / cell_size)), int(math.floor(y / cell_size)))
        accept = True
        for cy in range(cell[1] - 1, cell[1] + 2):
            for cx in range(cell[0] - 1, cell[0] + 2):
                for j in cells.get((cx, cy), []):
                    dx = x - float(coords[j, 0])
                    dy = y - float(coords[j, 1])
                    if dx * dx + dy * dy < min_distance_sq:
                        accept = False
                        break
                if not accept:
                    break
            if not accept:
                break
        if accept:
            keep.append(int(i))
            cells.setdefault(cell, []).append(int(i))
    return np.array(keep, dtype=np.int64)


def local_maxima_indices(coords: np.ndarray, scores: np.ndarray) -> np.ndarray:
    if len(coords) == 0:
        return np.array([], dtype=np.int64)
    xs = sorted({int(x) for x in coords[:, 0]})
    ys = sorted({int(y) for y in coords[:, 1]})
    x_index = {x: i for i, x in enumerate(xs)}
    y_index = {y: i for i, y in enumerate(ys)}
    grid = np.full((len(ys), len(xs)), -np.inf, dtype=np.float32)
    positions: list[tuple[int, int]] = []
    for x, y in coords:
        row = y_index[int(y)]
        col = x_index[int(x)]
        positions.append((row, col))
    for idx, (row, col) in enumerate(positions):
        grid[row, col] = max(grid[row, col], float(scores[idx]))
    keep = []
    for idx, (row, col) in enumerate(positions):
        y0, y1 = max(0, row - 1), min(grid.shape[0], row + 2)
        x0, x1 = max(0, col - 1), min(grid.shape[1], col + 2)
        if float(scores[idx]) >= float(grid[y0:y1, x0:x1].max()) - 1e-12:
            keep.append(idx)
    return np.array(keep, dtype=np.int64)


def pick_one_micrograph(
    stem: str,
    model: nn.Module,
    dataset: CryoPPP,
    ex_feat: torch.Tensor,
    cfg: RunConfig,
    hard_proto: torch.Tensor | None = None,
) -> list[dict[str, object]]:
    diameter = PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size)
    device = next(model.parameters()).device
    image = load_gray(dataset.image_paths[stem])
    coords, patches = sliding_patches(
        image,
        effective_window_size(cfg),
        cfg.crop_size,
        cfg.stride,
        cfg.normalize_mode,
        circular_mask=cfg.circular_mask,
        circular_mask_radius_factor=cfg.circular_mask_radius_factor,
    )
    scores = []
    with torch.no_grad():
        for start in range(0, len(patches), cfg.inference_batch):
            batch = patches[start : start + cfg.inference_batch].to(device)
            feat = model.features(batch)
            sim_particle = feat @ ex_feat.T
            score = sim_particle.max(dim=1).values
            if hard_proto is not None:
                sim_hard = hard_negative_penalty(feat, hard_proto, cfg)
                score = score - cfg.lambda_hard * sim_hard
            scores.append(score.cpu().numpy())
    scores_np = np.concatenate(scores)
    coords_np = np.asarray(coords, dtype=np.float32)
    threshold = auto_threshold(
        scores_np,
        cfg.threshold_method,
        cfg.threshold_quantile,
        cfg.threshold_search_fraction,
        percentile=cfg.threshold_percentile,
        topk=cfg.threshold_topk,
        fixed_threshold=cfg.fixed_threshold,
    )
    selected = np.where(scores_np >= threshold)[0]
    if cfg.local_maxima:
        local = set(local_maxima_indices(coords_np, scores_np).tolist())
        selected = np.array([idx for idx in selected if int(idx) in local], dtype=np.int64)
    if cfg.suppression_method == "box":
        keep = nms(coords_np[selected], scores_np[selected], diameter, cfg.nms_iou)
    elif cfg.suppression_method == "distance":
        keep = distance_nms(coords_np[selected], scores_np[selected], diameter * cfg.nms_distance_factor)
    elif cfg.suppression_method == "none":
        keep = np.arange(len(selected), dtype=np.int64)
    else:
        raise ValueError(f"Unknown suppression method: {cfg.suppression_method}")
    selected = selected[keep]
    return [
        {
            "micrograph": stem,
            "x": float(coords_np[idx, 0]),
            "y": float(coords_np[idx, 1]),
            "score": float(scores_np[idx]),
            "threshold": float(threshold),
        }
        for idx in selected
    ]


_PICK_MODEL: nn.Module | None = None
_PICK_DATASET: CryoPPP | None = None
_PICK_EX_FEAT: torch.Tensor | None = None
_PICK_CFG: RunConfig | None = None
_PICK_HARD_PROTO: torch.Tensor | None = None


def init_pick_worker(ckpt_path: str, cfg_dict: dict[str, object], device: str) -> None:
    global _PICK_MODEL, _PICK_DATASET, _PICK_EX_FEAT, _PICK_CFG, _PICK_HARD_PROTO
    torch.set_num_threads(1)
    cfg = config_from_dict(cfg_dict)
    cfg.device = device
    model, cfg, ref, exemplar_coords = load_model_from_checkpoint(Path(ckpt_path), cfg)
    dataset = CryoPPP(Path(cfg.data_root), cfg.empiar)
    _PICK_MODEL = model
    _PICK_DATASET = dataset
    _PICK_EX_FEAT = exemplar_features(model, dataset, ref, exemplar_coords, cfg)
    _PICK_CFG = cfg
    _PICK_HARD_PROTO = hard_negative_reference(model, cfg) if cfg.use_hard_negative_penalty else None


def pick_one_micrograph_worker(stem: str) -> list[dict[str, object]]:
    if _PICK_MODEL is None or _PICK_DATASET is None or _PICK_EX_FEAT is None or _PICK_CFG is None:
        raise RuntimeError("Picking worker was not initialized")
    return pick_one_micrograph(stem, _PICK_MODEL, _PICK_DATASET, _PICK_EX_FEAT, _PICK_CFG, _PICK_HARD_PROTO)


def pick_micrographs(model: nn.Module, dataset: CryoPPP, ex_feat: torch.Tensor, cfg: RunConfig, out_dir: Path) -> list[dict[str, object]]:
    stems = dataset.stems[: cfg.limit_micrographs] if cfg.limit_micrographs else dataset.stems
    predictions = []
    model.eval()
    hard_proto = hard_negative_reference(model, cfg) if cfg.use_hard_negative_penalty else None
    for stem in tqdm(stems, desc="picking"):
        predictions.extend(pick_one_micrograph(stem, model, dataset, ex_feat, cfg, hard_proto))
    write_predictions(predictions, out_dir)
    return predictions


def pick_micrographs_parallel(dataset: CryoPPP, cfg: RunConfig, out_dir: Path, ckpt_path: Path) -> list[dict[str, object]]:
    stems = dataset.stems[: cfg.limit_micrographs] if cfg.limit_micrographs else dataset.stems
    predictions = []
    device = str(resolve_device(cfg.device))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=max(1, cfg.pick_workers),
        mp_context=ctx,
        initializer=init_pick_worker,
        initargs=(str(ckpt_path), asdict(cfg), device),
    ) as pool:
        futures = {pool.submit(pick_one_micrograph_worker, stem): stem for stem in stems}
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"picking x{cfg.pick_workers}"):
            predictions.extend(future.result())
    predictions.sort(key=lambda row: (str(row["micrograph"]), -float(row["score"])))
    write_predictions(predictions, out_dir)
    return predictions


def write_predictions(predictions: list[dict[str, object]], out_dir: Path) -> None:
    csv_path = out_dir / "predictions.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["micrograph", "x", "y", "score", "threshold"])
        writer.writeheader()
        writer.writerows(predictions)
    with (out_dir / "predictions.star").open("w") as handle:
        handle.write("data_particles\n\nloop_\n")
        handle.write("_rlnMicrographName #1\n_rlnCoordinateX #2\n_rlnCoordinateY #3\n_rlnAutopickFigureOfMerit #4\n")
        for row in predictions:
            handle.write(f"{row['micrograph']}.mrc {row['x']:.3f} {row['y']:.3f} {row['score']:.6f}\n")


def evaluate(predictions: list[dict[str, object]], dataset: CryoPPP, cfg: RunConfig) -> dict[str, float]:
    diameter = PAPER_DIAMETERS.get(cfg.empiar, cfg.crop_size)
    pred_by_stem: dict[str, list[dict[str, object]]] = {}
    for row in predictions:
        pred_by_stem.setdefault(str(row["micrograph"]), []).append(row)
    stems = dataset.stems[: cfg.limit_micrographs] if cfg.limit_micrographs else dataset.stems
    tp = fp = fn = 0
    for stem in stems:
        gt = dataset.grouped.get(stem, np.empty((0, 2), dtype=np.float32))
        pred_rows = sorted(pred_by_stem.get(stem, []), key=lambda r: float(r["score"]), reverse=True)
        pred = np.asarray([[float(r["x"]), float(r["y"])] for r in pred_rows], dtype=np.float32)
        matched = np.zeros(len(gt), dtype=bool)
        if len(pred) and len(gt):
            ious = center_box_iou(pred, gt, diameter)
            for i in range(len(pred)):
                best = int(np.argmax(np.where(matched, -1.0, ious[i])))
                if not matched[best] and ious[i, best] >= 0.5:
                    matched[best] = True
                    tp += 1
                else:
                    fp += 1
        else:
            fp += len(pred)
        fn += int((~matched).sum())
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return {"tp": float(tp), "fp": float(fp), "fn": float(fn), "precision": precision, "recall": recall, "f1": f1}


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description="Reproduce CryoMAE particle picking.")
    parser.add_argument("--empiar", required=True)
    parser.add_argument("--data-root", default="/root/EMPIAR")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference-stem", default="")
    parser.add_argument("--exemplar-file", default="", help="JSON/CSV file with manually selected exemplar x,y coordinates.")
    parser.add_argument("--exemplars", type=int, default=15)
    parser.add_argument("--unlabeled-regions", type=int, default=512)
    parser.add_argument("--unlabeled-ratio", type=float, default=0.0, help="If >0, set unlabeled regions to ratio * positive patches after augmentation.")
    parser.add_argument("--augment-exemplars", action="store_true", help="Augment each exemplar by 90, 180, and 270 degree rotations.")
    parser.add_argument(
        "--pretrain-unlabeled-regions",
        type=int,
        default=0,
        help="Number of random unlabeled regions from the reference micrograph for MAE pre-training; 0 reuses --unlabeled-regions.",
    )
    parser.add_argument("--pretrain-empiars", default="", help="Comma-separated EMPIAR IDs used for MAE pre-training random crops.")
    parser.add_argument("--pretrain-regions-per-micrograph", type=int, default=50)
    parser.add_argument("--pretrain-max-micrographs", type=int, default=200, help="Limit micrographs per external pre-training EMPIAR ID; 0 uses all available.")
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--window-size", type=int, default=0, help="Micrograph crop/window size in pixels; 0 uses Table 1 particle diameter.")
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--mask-ratio", type=float, default=0.75)
    parser.add_argument("--stride", type=int, default=28)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--pi-hat", type=float, default=0.018)
    parser.add_argument(
        "--scs-denominator",
        choices=["paper", "mass", "unadjusted"],
        default="mass",
        help="SCS variant: 'paper' uses the main-text denominator; 'mass' uses the supplemental weighted-mass denominator; 'unadjusted' follows Eq. (1)(2).",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--pretrain-steps", type=int, default=0)
    parser.add_argument(
        "--init-checkpoint",
        default="",
        help="Initialize training from a saved model_pretrain.pt checkpoint.",
    )
    parser.add_argument("--batch-pos", type=int, default=15)
    parser.add_argument("--batch-unlabeled", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adamw")
    parser.add_argument("--freeze-encoder-blocks", type=int, default=0, help="Freeze the first N MAE encoder transformer blocks during SCS fine-tuning.")
    parser.add_argument(
        "--backbone",
        choices=["mae", "dino"],
        default="dino",
        help="Feature backbone. 'dino' uses frozen DINOv3 ViT features plus a trainable MLP; 'mae' keeps the original local MAE.",
    )
    parser.add_argument("--dino-model", default="vit_base_patch16_dinov3", help="timm DINOv3 model name, e.g. vit_base_patch16_dinov3.")
    parser.add_argument("--no-dino-pretrained", action="store_true", help="Do not download/load timm pretrained DINO weights.")
    parser.add_argument("--dino-checkpoint", default="", help="Optional local DINO backbone checkpoint path passed to timm.")
    parser.add_argument("--dino-no-rescale-input", action="store_true", help="Disable per-patch min-max rescaling before DINO ImageNet normalization.")
    parser.add_argument("--mlp-hidden-dim", type=int, default=512)
    parser.add_argument("--mlp-output-dim", type=int, default=768)
    parser.add_argument("--limit-micrographs", type=int)
    parser.add_argument("--inference-batch", type=int, default=256)
    parser.add_argument("--threshold-method", choices=["density", "knn", "quantile", "percentile", "fixed", "topk"], default="density")
    parser.add_argument("--threshold-quantile", type=float, default=0.985)
    parser.add_argument("--threshold-search-fraction", type=float, default=1.0)
    parser.add_argument("--threshold-percentile", type=float, default=99.5)
    parser.add_argument("--threshold-topk", type=int, default=100)
    parser.add_argument("--fixed-threshold", type=float, default=0.5)
    parser.add_argument("--local-maxima", action="store_true", help="Keep only 3x3 local maxima in the similarity score map before suppression.")
    parser.add_argument(
        "--suppression-method",
        choices=["box", "distance", "none"],
        default="box",
        help="Coordinate suppression after thresholding: box-IoU NMS, center-distance NMS, or no suppression.",
    )
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument(
        "--nms-distance-factor",
        type=float,
        default=0.5,
        help="Center-distance NMS radius as a fraction of the paper particle diameter.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pick-only", action="store_true", help="Skip training and run picking from output-dir/model.pt.")
    parser.add_argument("--pick-workers", type=int, default=1, help="Number of concurrent micrograph picking workers.")
    parser.add_argument("--hard-negative-dir", default="", help="Directory containing mined hard negative patches and metadata.")
    parser.add_argument("--use-hard-negatives", action="store_true", help="Include mined hard negatives in SCS fine-tuning.")
    parser.add_argument("--hard-negative-per-batch", type=int, default=64)
    parser.add_argument("--hard-negative-loss-weight", type=float, default=1.0)
    parser.add_argument("--use-hard-negative-margin-loss", action="store_true", help="Use relu(sim_positive_hard - margin) instead of mean similarity for hard negatives.")
    parser.add_argument("--hard-negative-margin", type=float, default=0.0)
    parser.add_argument("--use-hard-negative-penalty", action="store_true", help="Subtract hard-negative prototype similarity during picking.")
    parser.add_argument("--lambda-hard", type=float, default=0.5)
    parser.add_argument("--hard-negative-prototype-source", default="", help="Directory used to build the inference hard-negative prototype; defaults to --hard-negative-dir.")
    parser.add_argument("--hard-negative-penalty-mode", choices=["mean", "multi_max", "multi_softmax"], default="mean")
    parser.add_argument("--hard-negative-prototypes-path", default="", help="Optional .pt file containing multi hard-negative prototypes.")
    parser.add_argument("--hard-negative-softmax-temperature", type=float, default=0.1)
    parser.add_argument("--embed-dim", type=int, default=192)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=3)
    parser.add_argument("--decoder-dim", type=int, default=128)
    parser.add_argument("--decoder-depth", type=int, default=2)
    parser.add_argument("--decoder-heads", type=int, default=4)
    parser.add_argument("--no-cls-token", action="store_true", help="Use mean pooled patch tokens instead of a MAE CLS token.")
    parser.add_argument(
        "--feature-pool",
        choices=["cls", "mean"],
        default="cls",
        help="Encoder feature used for SCS and matching: CLS token or mean-pooled patch tokens.",
    )
    parser.add_argument("--scs-on-unmasked", action="store_true", help="Compute self-cross loss on unmasked encoder features.")
    parser.add_argument(
        "--normalize-mode",
        choices=["range", "patch"],
        default="patch",
        help="Input normalization: 'range' keeps 0-1 image values; 'patch' applies legacy per-crop z-score.",
    )
    parser.add_argument(
        "--circular-mask",
        action="store_true",
        help="Apply an inscribed circular mask to exemplar and target particle patches.",
    )
    parser.add_argument(
        "--circular-mask-radius-factor",
        type=float,
        default=0.5,
        help="Circular mask radius as a fraction of the resized patch width.",
    )
    args = parser.parse_args()
    out = args.output_dir or f"repro/runs/{args.empiar}_{time.strftime('%Y%m%d_%H%M%S')}"
    return RunConfig(
        empiar=args.empiar,
        data_root=args.data_root,
        output_dir=out,
        seed=args.seed,
        reference_stem=args.reference_stem,
        exemplar_file=args.exemplar_file,
        exemplars=args.exemplars,
        unlabeled_regions=args.unlabeled_regions,
        unlabeled_ratio=args.unlabeled_ratio,
        augment_exemplars=args.augment_exemplars,
        pretrain_unlabeled_regions=args.pretrain_unlabeled_regions,
        pretrain_empiars=args.pretrain_empiars,
        pretrain_regions_per_micrograph=args.pretrain_regions_per_micrograph,
        pretrain_max_micrographs=args.pretrain_max_micrographs,
        crop_size=args.crop_size,
        window_size=args.window_size,
        patch_size=args.patch_size,
        mask_ratio=args.mask_ratio,
        stride=args.stride,
        alpha=args.alpha,
        tau=args.tau,
        beta=args.beta,
        pi_hat=args.pi_hat,
        scs_denominator=args.scs_denominator,
        steps=args.steps,
        pretrain_steps=args.pretrain_steps,
        init_checkpoint=args.init_checkpoint,
        batch_pos=args.batch_pos,
        batch_unlabeled=args.batch_unlabeled,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        freeze_encoder_blocks=args.freeze_encoder_blocks,
        backbone=args.backbone,
        dino_model=args.dino_model,
        dino_pretrained=not args.no_dino_pretrained,
        dino_checkpoint=args.dino_checkpoint,
        dino_rescale_input=not args.dino_no_rescale_input,
        mlp_hidden_dim=args.mlp_hidden_dim,
        mlp_output_dim=args.mlp_output_dim,
        limit_micrographs=args.limit_micrographs,
        inference_batch=args.inference_batch,
        threshold_method=args.threshold_method,
        threshold_quantile=args.threshold_quantile,
        threshold_search_fraction=args.threshold_search_fraction,
        threshold_percentile=args.threshold_percentile,
        threshold_topk=args.threshold_topk,
        fixed_threshold=args.fixed_threshold,
        local_maxima=args.local_maxima,
        suppression_method=args.suppression_method,
        nms_iou=args.nms_iou,
        nms_distance_factor=args.nms_distance_factor,
        device=args.device,
        pick_only=args.pick_only,
        pick_workers=args.pick_workers,
        hard_negative_dir=args.hard_negative_dir,
        use_hard_negatives=args.use_hard_negatives,
        hard_negative_per_batch=args.hard_negative_per_batch,
        hard_negative_loss_weight=args.hard_negative_loss_weight,
        use_hard_negative_margin_loss=args.use_hard_negative_margin_loss,
        hard_negative_margin=args.hard_negative_margin,
        use_hard_negative_penalty=args.use_hard_negative_penalty,
        lambda_hard=args.lambda_hard,
        hard_negative_prototype_source=args.hard_negative_prototype_source,
        hard_negative_penalty_mode=args.hard_negative_penalty_mode,
        hard_negative_prototypes_path=args.hard_negative_prototypes_path,
        hard_negative_softmax_temperature=args.hard_negative_softmax_temperature,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        decoder_dim=args.decoder_dim,
        decoder_depth=args.decoder_depth,
        decoder_heads=args.decoder_heads,
        use_cls_token=not args.no_cls_token,
        feature_pool=args.feature_pool,
        scs_on_masked=not args.scs_on_unmasked,
        normalize_mode=args.normalize_mode,
        circular_mask=args.circular_mask,
        circular_mask_radius_factor=args.circular_mask_radius_factor,
    )


def normalize_backbone_config(cfg: RunConfig) -> None:
    if cfg.backbone == "dino":
        if cfg.pretrain_steps or cfg.pretrain_empiars or cfg.freeze_encoder_blocks:
            print(
                "DINO backbone uses frozen features plus MLP SCS training; "
                "MAE pretrain/freeze options are disabled for this run.",
                flush=True,
            )
        cfg.pretrain_steps = 0
        cfg.pretrain_empiars = ""
        cfg.pretrain_unlabeled_regions = 0
        cfg.freeze_encoder_blocks = 0
    elif cfg.backbone != "mae":
        raise ValueError(f"Unknown backbone: {cfg.backbone}")


def main() -> None:
    cfg = parse_args()
    normalize_backbone_config(cfg)
    set_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w") as handle:
        json.dump(asdict(cfg), handle, indent=2)
    dataset = CryoPPP(Path(cfg.data_root), cfg.empiar)
    ckpt_path = out_dir / "model.pt"
    if cfg.pick_only:
        model, cfg, ref, exemplar_coords = load_model_from_checkpoint(ckpt_path, cfg)
    else:
        model, ref, exemplar_coords, history = train_model(cfg, dataset, out_dir)
        with (out_dir / "history.json").open("w") as handle:
            json.dump(history, handle, indent=2)
    if cfg.pick_workers > 1:
        if cfg.use_hard_negative_penalty:
            _ = hard_negative_reference(model, cfg)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        predictions = pick_micrographs_parallel(dataset, cfg, out_dir, ckpt_path)
    else:
        ex_feat = exemplar_features(model, dataset, ref, exemplar_coords, cfg)
        predictions = pick_micrographs(model, dataset, ex_feat, cfg, out_dir)
    metrics = evaluate(predictions, dataset, cfg)
    metrics["reference_micrograph"] = ref
    metrics["num_predictions"] = float(len(predictions))
    with (out_dir / "metrics.json").open("w") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"Run written to {out_dir}")


if __name__ == "__main__":
    main()
