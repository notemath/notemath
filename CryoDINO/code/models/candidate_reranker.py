from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


DEFAULT_SCALAR_FEATURES = (
    "sim_particle_max",
    "sim_particle_mean",
    "score_percentile_rank",
    "local_score_mean",
    "local_score_max",
    "local_score_std",
)


@dataclass(frozen=True)
class RerankerConfig:
    feature_dim: int
    scalar_features: tuple[str, ...] = DEFAULT_SCALAR_FEATURES
    use_scalar_features: bool = True
    hidden_dim: int = 128
    dropout: float = 0.2

    @property
    def input_dim(self) -> int:
        scalar_dim = len(self.scalar_features) if self.use_scalar_features else 0
        return self.feature_dim + scalar_dim


class CandidateQualityReranker(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        num_scalar_features: int = 0,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        input_dim = int(feature_dim) + int(num_scalar_features)
        self.feature_dim = int(feature_dim)
        self.num_scalar_features = int(num_scalar_features)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, features: torch.Tensor, scalar_features: torch.Tensor | None = None) -> torch.Tensor:
        if self.num_scalar_features:
            if scalar_features is None:
                raise ValueError("scalar_features are required for this reranker")
            x = torch.cat([features, scalar_features], dim=-1)
        else:
            x = features
        return self.net(x).squeeze(-1)


def build_reranker_from_config(config: RerankerConfig) -> CandidateQualityReranker:
    return CandidateQualityReranker(
        feature_dim=config.feature_dim,
        num_scalar_features=len(config.scalar_features) if config.use_scalar_features else 0,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
    )
