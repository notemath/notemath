"""Scale-preserving dense-logit ensembles for frozen-backbone readouts."""

from __future__ import annotations

import torch
from torch import nn


class DenseLogitEnsemble(nn.Module):
    """Average logits, rather than sigmoid probabilities, across readouts.

    Every member receives the same frozen-DINO tokens and image crop.  Averaging
    before sigmoid avoids making one over-confident fold dominate merely because
    its probability scale is sharper.  The class is deliberately generic so it
    works for token-only LiDeRe heads and token-plus-image detail heads.
    """

    def __init__(self, members: list[nn.Module]) -> None:
        super().__init__()
        if not members:
            raise ValueError("DenseLogitEnsemble requires at least one member")
        self.members = nn.ModuleList(members)
        self.requires_image_input = any(
            bool(getattr(member, "requires_image_input", False))
            for member in self.members
        )

    def forward(
        self,
        patch_tokens: torch.Tensor,
        image_patch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits: list[torch.Tensor] = []
        for member in self.members:
            if bool(getattr(member, "requires_image_input", False)):
                if image_patch is None:
                    raise ValueError("This ensemble member requires the normalized image crop")
                logits.append(member(patch_tokens, image_patch))
            else:
                logits.append(member(patch_tokens))
        return torch.stack(logits, dim=0).mean(dim=0)
