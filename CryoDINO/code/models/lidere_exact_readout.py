from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.heatmap_head import infer_token_grid


def pos_enc_sincos(x: torch.Tensor, dim: int = 10, flatten: bool = False, temperature: float = 10000.0) -> torch.Tensor:
    old_shape = x.shape
    x = x.flatten()
    div_vec = torch.exp(torch.arange(0, dim, 2, device=x.device).float() * (-math.log(temperature) / dim))
    pe = torch.cat([torch.sin(x[:, None] * div_vec[None, :]), torch.cos(x[:, None] * div_vec[None, :])], dim=1)
    pe = pe.view(old_shape + (dim,))
    return pe.flatten(-2, -1) if flatten else pe


def rect_meshgrid(sizes: tuple[int, int], device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.dstack(
        torch.meshgrid(
            torch.linspace(0, 1, sizes[0], device=device),
            torch.linspace(0, 1, sizes[1], device=device),
            indexing="xy",
        )
    )


def init_queries_sincos2(base_size: tuple[int, int], pe_dim: int, dim: int, fac: int = 1) -> torch.Tensor:
    pos = torch.dstack(torch.meshgrid(torch.arange(base_size[1]), torch.arange(base_size[0]), indexing="xy"))
    return torch.cat(
        [
            pos_enc_sincos(pos * fac, dim=pe_dim // 2, flatten=True),
            torch.randn(base_size[0], base_size[1], dim),
        ],
        dim=2,
    ).flatten(0, 1)


class LayerFeatureMLP(nn.Module):
    """Official LiDeRe 1x1 feature projection adapted to patch-token tensors."""

    def __init__(self, p: SimpleNamespace, hidden_dims: tuple[int, ...] = (), out_dim: int = 48, size: int | None = None) -> None:
        super().__init__()
        dims = [int(p.inp_dim), *[int(v) for v in hidden_dims], int(out_dim)]
        layers: list[nn.Module] = []
        for idx in range(len(dims) - 1):
            layers.append(nn.Conv2d(dims[idx], dims[idx + 1], kernel_size=1))
            if idx != len(dims) - 2:
                layers.append(nn.ReLU())
        self.proj = nn.Sequential(*layers)
        self.size = size

    def forward(self, x: torch.Tensor, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if feats.ndim != 5 or feats.shape[2] != 1:
            raise ValueError(f"Expected feats [B,C,1,H,W], got {tuple(feats.shape)}")
        feats2 = self.proj(feats[:, :, 0])
        if self.size is not None:
            feats2 = F.interpolate(feats2, (self.size, self.size), mode="bilinear", align_corners=False)
        return x, feats2[:, :, None]


class ImplicitNet(nn.Module):
    """Official LiDeRe implicit relative-position attention prior."""

    def __init__(
        self,
        exp: bool = True,
        n_hidden: int = 1,
        dim: int = 32,
        inputs: int = 4,
        n_heads: int = 8,
        only_rel: bool = False,
        rel_fac: float | None = 3,
    ) -> None:
        super().__init__()
        self.exp = bool(exp)
        self.n_inputs = int(inputs)
        self.only_rel = bool(only_rel)

        class Sine(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.sin(x)

        layers: list[nn.Module] = [nn.Linear(inputs, dim), Sine()]
        for _ in range(int(n_hidden)):
            layers += [nn.Linear(dim, dim), Sine()]
        layers += [nn.Linear(dim, n_heads)]
        self.net = nn.Sequential(*layers)
        self.skip = nn.Linear(inputs, n_heads, bias=False)
        if rel_fac is not None:
            skip_init = 0.01 * torch.rand(n_heads, self.n_inputs)
            skip_init[:, [2, 3]] = -float(rel_fac)
            self.skip.weight = nn.Parameter(skip_init, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x[:, :, : self.n_inputs]
        if self.only_rel:
            mask = torch.tensor([0, 0, 1, 1] + [0] * max(0, self.n_inputs - 4), device=x.device, dtype=x.dtype)
            x = x * mask
        out = self.skip(x) + self.net(x)
        return out.exp() if self.exp else out


class LayerImplicitAtt(nn.Module):
    """Official LiDeRe implicit attention layer, with local compatibility fixes."""

    def __init__(
        self,
        p: SimpleNamespace,
        n_heads: int = 8,
        vdim_fac: int = 2,
        dropout: float = 0.0,
        dim_out: int | None = None,
        content_dim: int = 2,
        implicit_net: nn.Module | str | None = None,
        content_pe: bool = True,
        inp_dim: int | None = None,
        ff_net: str = "mlp",
    ) -> None:
        super().__init__()
        self.implicit_net = implicit_net
        self.base_size = tuple(int(v) for v in p.base_size)
        self.feat_size = tuple(int(v) for v in p.feat_size)
        self.n_heads = int(n_heads)
        self.content_dim = int(content_dim)
        dim = int(p.dim) // self.n_heads
        inp_dim = int(p.inp_dim if inp_dim is None else inp_dim)

        self.proj_v = nn.Linear(inp_dim, self.n_heads * int(vdim_fac) * dim)
        content_pe_dim = 16 if content_pe else 0
        self.proj_k = nn.Linear(inp_dim + content_pe_dim, self.n_heads * self.content_dim)
        self.feats_pe = nn.Parameter(init_queries_sincos2(self.feat_size, 16, 0), requires_grad=False) if content_pe else None
        self.proj_q = nn.Linear(int(p.dim), self.n_heads * self.content_dim)

        m1 = rect_meshgrid((self.feat_size[1], self.feat_size[0])).flatten(0, 1)
        m2 = rect_meshgrid((self.base_size[1], self.base_size[0])).flatten(0, 1)
        inp = m1[:, None] - m2[None, :]
        m1_full = m1[:, None].repeat(1, m2.shape[0], 1)
        m2_full = m2[None, :].repeat(m1.shape[0], 1, 1)
        self.inp = nn.Parameter(torch.cat([inp, inp.pow(2), m1_full, m2_full], dim=2), requires_grad=False)
        self.att_fac = None
        if self.implicit_net is None:
            self.att_fac = nn.Parameter(11 * torch.ones(1), requires_grad=True)

        dim_out = int(dim_out if dim_out is not None else self.n_heads * dim)
        self.norm2 = nn.LayerNorm(dim_out, eps=1e-5)
        if ff_net == "mlp":
            dim_feedforward = int(vdim_fac) * 2 * self.n_heads * dim
            self.linear1 = nn.Linear(int(vdim_fac) * self.n_heads * dim, dim_feedforward, bias=True)
            self.dropout = nn.Dropout(float(dropout))
            self.linear2 = nn.Linear(dim_feedforward, dim_out, bias=False)
        elif ff_net == "linear":
            self.linear1 = nn.Linear(int(vdim_fac) * self.n_heads * dim, dim_out, bias=True)
            self.dropout = nn.Dropout(float(dropout))
            self.linear2 = None
        else:
            raise ValueError(f"Unsupported ff_net={ff_net}")

    def forward(self, x: torch.Tensor, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bs = int(feats.shape[0])
        feats_flat = feats.flatten(2).permute(0, 2, 1)
        if self.feats_pe is not None:
            feats_pe = self.feats_pe[None].repeat(bs, 1, 1, 1, 1).flatten(1, 3).to(feats_flat.device)
            feats_with_pe = torch.cat([feats_flat, feats_pe], dim=2)
        else:
            feats_with_pe = feats_flat

        feats_v = self.proj_v(feats_flat)
        feats_v = feats_v.view(bs, feats_v.shape[1], self.n_heads, feats_v.shape[2] // self.n_heads)
        q = self.proj_q(x)
        k = self.proj_k(feats_with_pe)
        q = q.view(*q.shape[:2], self.n_heads, q.shape[2] // self.n_heads)
        k = k.view(*k.shape[:2], self.n_heads, k.shape[2] // self.n_heads)
        content_att = torch.einsum("bnhd,bmhd->bhmn", q, k)

        if self.implicit_net is not None:
            prior = self.implicit_net(self.inp.to(feats.device)).permute(2, 0, 1)
            att = (prior[None].repeat(bs, 1, 1, 1) + content_att).softmax(2)
        else:
            inp = self.inp.to(feats.device)
            prior_mask = ((inp[:, :, 2] == 0) & (inp[:, :, 3] == 0)).float()
            att = (self.att_fac * prior_mask + content_att).softmax(2)

        out = torch.einsum("bnhd,bhnm->bmhd", feats_v, att).flatten(2)
        if self.linear2 is not None:
            out = self.norm2(self.linear2(self.dropout(F.relu(self.linear1(out)))))
        else:
            out = self.norm2(self.linear1(out))
        return x + out, feats


class InterpolateFac(nn.Module):
    def __init__(self, fac: int, bilinear: bool = False) -> None:
        super().__init__()
        self.fac = int(fac)
        self.interp_args = {"mode": "bilinear", "align_corners": False} if bilinear else {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[2] != 1:
            raise ValueError(f"Expected [B,C,1,H,W], got {tuple(x.shape)}")
        size = [int(s) * self.fac for s in x.shape[3:]]
        return F.interpolate(x[:, :, 0], size, **self.interp_args)[:, :, None]


class UpsampleCNN(nn.Module):
    """Official LiDeRe skip-plus-transposed-conv upsampler."""

    def __init__(
        self,
        p: SimpleNamespace,
        up: tuple[int, ...] = (2, 2),
        n_classes: int = 1,
        dim_interm: int | None = None,
        out_bias: float | None = None,
        out_div: float = 1.0,
    ) -> None:
        super().__init__()
        dim = int(p.dim)
        dim_interm = max(dim // 4, n_classes // 2) if dim_interm is None else int(dim_interm)
        layers: list[nn.Module] = []
        for idx, scale in enumerate(up):
            dim_in = dim if idx == 0 else dim_interm
            layers += [
                nn.Conv3d(dim_in, dim_interm, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
                nn.ReLU(),
                nn.ConvTranspose3d(dim_interm, dim_interm, kernel_size=(1, scale, scale), stride=(1, scale, scale)),
                nn.ReLU(),
            ]
        layers += [nn.Conv3d(dim_interm, n_classes, kernel_size=1)]
        self.out_mlp = nn.Sequential(*layers)
        self.skip_mlp = nn.Sequential(InterpolateFac(int(torch.prod(torch.tensor(up)).item()), bilinear=True), nn.Conv3d(dim, n_classes, kernel_size=1))
        self.out_mlp[-1].weight = nn.Parameter(self.out_mlp[-1].weight / float(out_div))
        self.skip_mlp[1].weight = nn.Parameter(self.skip_mlp[1].weight / float(out_div))
        self.skip_mlp[1].bias = nn.Parameter(self.skip_mlp[1].bias / float(out_div))
        self.out_mlp[-1].bias = nn.Parameter(self.out_mlp[-1].bias / float(out_div))
        if out_bias is not None:
            self.skip_mlp[1].bias = nn.Parameter(self.skip_mlp[1].bias + float(out_bias))
            self.out_mlp[-1].bias = nn.Parameter(self.out_mlp[-1].bias + float(out_bias))

    def forward(self, out: torch.Tensor) -> torch.Tensor:
        return self.skip_mlp(out) + self.out_mlp(out)


class LiDeReExactCenterReadout(nn.Module):
    """Official LiDeRe readout port for cryo-EM center heatmaps.

    Input is a DINO patch-token tensor [B, N, C]. C may be a concatenation of
    final and intermediate DINO layers, matching the official concat_layers
    backbone path. Output is a single center logit map [B, output_grid, output_grid].
    """

    def __init__(
        self,
        token_dim: int,
        dim: int = 192,
        output_grid: int = 56,
        base_grid: int | None = None,
        token_grid: int = 14,
        n_heads: int = 8,
        out_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.dim = int(dim)
        self.output_grid = int(output_grid)
        up_fac = 4
        self.base_grid = int(base_grid or max(1, self.output_grid // up_fac))
        self.token_grid = int(token_grid)
        self.n_heads = int(n_heads)
        self.p = SimpleNamespace(
            inp_dim=self.token_dim,
            dim=self.dim,
            base_size=(self.base_grid, self.base_grid),
            feat_size=(self.token_grid, self.token_grid),
        )
        self.feature_mlp = LayerFeatureMLP(self.p, hidden_dims=(), out_dim=self.dim, size=None)
        self.p.inp_dim = self.dim
        self.implicit_att = LayerImplicitAtt(
            self.p,
            n_heads=self.n_heads,
            vdim_fac=2,
            content_dim=2,
            inp_dim=self.dim,
            implicit_net=ImplicitNet(n_heads=self.n_heads),
        )
        self.upsample = UpsampleCNN(self.p, up=(2, 2), n_classes=1, out_bias=out_bias)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim != 3:
            raise ValueError(f"Expected patch_tokens [B,N,C], got {tuple(patch_tokens.shape)}")
        grid = infer_token_grid(int(patch_tokens.shape[1]))
        if int(patch_tokens.shape[-1]) != self.token_dim:
            raise ValueError(f"Expected token_dim={self.token_dim}, got {patch_tokens.shape[-1]}")
        if grid != self.token_grid:
            raise ValueError(f"Expected token grid {self.token_grid}x{self.token_grid}, got {grid}x{grid}")
        feats = patch_tokens.reshape(patch_tokens.shape[0], grid, grid, patch_tokens.shape[-1]).permute(0, 3, 1, 2)
        feats = feats[:, :, None].contiguous()
        x = torch.zeros(patch_tokens.shape[0], self.base_grid * self.base_grid, self.dim, device=patch_tokens.device, dtype=patch_tokens.dtype)
        x, feats = self.feature_mlp(x, feats)
        x, feats = self.implicit_att(x, feats)
        x = x.permute(0, 2, 1).view(patch_tokens.shape[0], self.dim, 1, self.base_grid, self.base_grid)
        logits = self.upsample(x)
        return logits[:, 0, 0]


class LiDeReCenterOffsetReadout(nn.Module):
    """LiDeRe center readout with CenterNet-style sub-cell offsets.

    Channel 0 is the center heatmap logit. Channels 1 and 2 are x/y offsets
    relative to the output-cell center, measured in output-grid cells.
    """

    def __init__(
        self,
        token_dim: int,
        dim: int = 192,
        output_grid: int = 56,
        base_grid: int | None = None,
        token_grid: int = 14,
        n_heads: int = 8,
        out_bias: float = -2.19,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.dim = int(dim)
        self.output_grid = int(output_grid)
        self.base_grid = int(base_grid or max(1, self.output_grid // 4))
        self.token_grid = int(token_grid)
        self.n_heads = int(n_heads)
        self.p = SimpleNamespace(
            inp_dim=self.token_dim,
            dim=self.dim,
            base_size=(self.base_grid, self.base_grid),
            feat_size=(self.token_grid, self.token_grid),
        )
        self.feature_mlp = LayerFeatureMLP(self.p, hidden_dims=(), out_dim=self.dim, size=None)
        self.p.inp_dim = self.dim
        self.implicit_att = LayerImplicitAtt(
            self.p,
            n_heads=self.n_heads,
            vdim_fac=2,
            content_dim=2,
            inp_dim=self.dim,
            implicit_net=ImplicitNet(n_heads=self.n_heads),
        )
        self.upsample = UpsampleCNN(self.p, up=(2, 2), n_classes=3, out_bias=None)
        # CenterNet initializes the heatmap branch toward a low prior while
        # offsets start at zero. This avoids an all-positive first iteration.
        with torch.no_grad():
            for module in (self.upsample.out_mlp[-1], self.upsample.skip_mlp[1]):
                module.bias.zero_()
                module.bias[0] = float(out_bias) / 2.0

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim != 3:
            raise ValueError(f"Expected patch_tokens [B,N,C], got {tuple(patch_tokens.shape)}")
        grid = infer_token_grid(int(patch_tokens.shape[1]))
        if int(patch_tokens.shape[-1]) != self.token_dim:
            raise ValueError(f"Expected token_dim={self.token_dim}, got {patch_tokens.shape[-1]}")
        if grid != self.token_grid:
            raise ValueError(f"Expected token grid {self.token_grid}x{self.token_grid}, got {grid}x{grid}")
        feats = patch_tokens.reshape(patch_tokens.shape[0], grid, grid, patch_tokens.shape[-1]).permute(0, 3, 1, 2)
        feats = feats[:, :, None].contiguous()
        x = torch.zeros(
            patch_tokens.shape[0],
            self.base_grid * self.base_grid,
            self.dim,
            device=patch_tokens.device,
            dtype=patch_tokens.dtype,
        )
        x, feats = self.feature_mlp(x, feats)
        x, feats = self.implicit_att(x, feats)
        x = x.permute(0, 2, 1).view(patch_tokens.shape[0], self.dim, 1, self.base_grid, self.base_grid)
        return self.upsample(x)[:, :, 0]


def make_lidere_exact_from_payload(payload: dict[str, Any], device: torch.device | str) -> LiDeReExactCenterReadout:
    cfg = dict(payload.get("head_config", {}))
    head = LiDeReExactCenterReadout(
        token_dim=int(cfg["token_dim"]),
        dim=int(cfg.get("dim", cfg.get("hidden_dim", 192))),
        output_grid=int(cfg.get("output_grid", 56)),
        base_grid=int(cfg.get("base_grid", max(1, int(cfg.get("output_grid", 56)) // 4))),
        token_grid=int(cfg.get("token_grid", 14)),
        n_heads=int(cfg.get("n_heads", 8)),
        out_bias=float(cfg.get("out_bias", 0.0)),
    ).to(device)
    head.load_state_dict(payload["head"])
    head.eval()
    return head


def make_lidere_center_offset_from_payload(payload: dict[str, Any], device: torch.device | str) -> LiDeReCenterOffsetReadout:
    cfg = dict(payload.get("head_config", {}))
    head = LiDeReCenterOffsetReadout(
        token_dim=int(cfg["token_dim"]),
        dim=int(cfg.get("dim", 192)),
        output_grid=int(cfg.get("output_grid", 56)),
        base_grid=int(cfg.get("base_grid", max(1, int(cfg.get("output_grid", 56)) // 4))),
        token_grid=int(cfg.get("token_grid", 14)),
        n_heads=int(cfg.get("n_heads", 8)),
        out_bias=float(cfg.get("out_bias", -2.19)),
    ).to(device)
    head.load_state_dict(payload["head"])
    head.eval()
    return head
