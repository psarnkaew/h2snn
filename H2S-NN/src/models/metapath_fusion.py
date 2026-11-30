"""Win-plan card MPF: SeHGNN-like reader of the meta-path pre-propagated feature blocks.

Per block i: ``z_i = Linear_i(Dropout_in(X_i))`` (own Linear to d). Fusion over the K blocks of a node:
"mean" = the mean of z_i; "attention" = SeHGNN's semantic transformer (`vendor/SeHGNN/hgb/model.py`
`Transformer`: query/key at d / 4, value at d, softmax over the blocks, residual ``z + gamma * att``
with gamma initialised at 0), then the mean. Output: ``Dropout(GELU(LayerNorm(fused)))`` [n_target, d],
the same LayerNorm-GELU shape as the per-type input encoder, so it adds to h0 at a matching scale.
"""

from __future__ import annotations

import torch
from torch import nn


class MetaPathFeatureFusion(nn.Module):
    def __init__(self, block_dims: tuple[int, ...], d: int, fusion: str, dropout: float,
                 input_dropout: float = 0.0) -> None:
        super().__init__()
        if not block_dims:
            raise ValueError("MetaPathFeatureFusion needs at least one meta-path block.")
        if fusion not in ("mean", "attention"):
            raise ValueError(f"unknown metapath feature fusion {fusion!r}")
        self.fusion = fusion
        self.input_dropout = nn.Dropout(input_dropout)
        self.projections = nn.ModuleList(nn.Linear(w, d) for w in block_dims)
        if fusion == "attention":
            hidden = max(1, d // 4)
            self.query = nn.Linear(d, hidden)
            self.key = nn.Linear(d, hidden)
            self.value = nn.Linear(d, d)
            self.gamma = nn.Parameter(torch.zeros(1))
        self.norm = nn.LayerNorm(d)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, blocks: tuple[torch.Tensor, ...]) -> torch.Tensor:
        z = torch.stack([proj(self.input_dropout(b)) for proj, b in zip(self.projections, blocks)], dim=1)
        if self.fusion == "attention":  # [n, K, d]
            scores = torch.bmm(self.query(z), self.key(z).transpose(1, 2))  # [n, K, K]
            z = z + self.gamma * torch.bmm(torch.softmax(scores, dim=-1), self.value(z))
        return self.dropout(self.activation(self.norm(z.mean(dim=1))))
