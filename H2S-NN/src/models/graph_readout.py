from __future__ import annotations

import torch
from torch import nn

from src.configs.config import GRAPH_POOLINGS
from src.models.explicit_sheaf import SheafReadoutState

# HetSheaf's GraphClassifier builds AttentionPooling(hidden, heads=2) (graph_classifier.py:44-50).
ATTENTION_POOLING_HEADS = 2


def stalk_block_invariants(state: SheafReadoutState) -> torch.Tensor:
    """Closed-form per-node sheaf + WISP invariants for v7.2 `ExplicitPathSheafEncoder`.

    - For `ds == 2` (`ortho2` / `general2`, K = d/2 planes): exact SO(2)^K gauge-invariant
      descriptors `[N, 11 * K]` from `(u1, u2, u3) = (h0, z_edge, z_path)` in R^2 and the
      1-cell / WISP 2-cell coboundary energies `(e_edge, e_path)`:
        3 self energies `log1p(||u_i||^2)`,
        3 inner products `asinh(<u_i, u_j>)`,
        3 signed 2-D areas `asinh(u_i x u_j)`,
        2 coboundary energies `log1p(e_edge), log1p(e_path)`.
    - For `ds == 1` (`diag`, K = d scalar stalks): `[N, 5 * K]` from
      `asinh(h0), asinh(z_edge), asinh(z_path), log1p(e_edge), log1p(e_path)`.
    Zero SVD / eigendecomposition, zero rank deficiency.
    """
    n, d = state.h0.shape
    if state.ds == 2:
        if d % 2 != 0:
            raise ValueError(f"ds=2 gauge-invariant readout requires even d, got d={d}.")
        k = d // 2
        u1 = state.h0.view(n, k, 2)
        u2 = state.z_edge.view(n, k, 2)
        u3 = state.z_path.view(n, k, 2)

        e1 = torch.log1p(u1.square().sum(dim=-1))
        e2 = torch.log1p(u2.square().sum(dim=-1))
        e3 = torch.log1p(u3.square().sum(dim=-1))

        d12 = torch.asinh((u1 * u2).sum(dim=-1))
        d13 = torch.asinh((u1 * u3).sum(dim=-1))
        d23 = torch.asinh((u2 * u3).sum(dim=-1))

        c12 = torch.asinh(u1[..., 0] * u2[..., 1] - u1[..., 1] * u2[..., 0])
        c13 = torch.asinh(u1[..., 0] * u3[..., 1] - u1[..., 1] * u3[..., 0])
        c23 = torch.asinh(u2[..., 0] * u3[..., 1] - u2[..., 1] * u3[..., 0])

        ee = torch.log1p(state.e_edge.clamp(min=0.0))
        ep = torch.log1p(state.e_path.clamp(min=0.0))
        return torch.cat([e1, e2, e3, d12, d13, d23, c12, c13, c23, ee, ep], dim=-1)

    if state.ds == 1:
        return torch.cat([
            torch.asinh(state.h0),
            torch.asinh(state.z_edge),
            torch.asinh(state.z_path),
            torch.log1p(state.e_edge.clamp(min=0.0)),
            torch.log1p(state.e_path.clamp(min=0.0)),
        ], dim=-1)

    raise ValueError(f"Unsupported stalk block size ds={state.ds}; expected 1 or 2.")


class GaugeInvariantSheafReadout(nn.Module):
    """Exact gauge-invariant (for `ortho2`), permutation-invariant multi-moment graph readout for
    v7.2 `ExplicitPathSheafEncoder` + WISP.

    Pools per-node stalk invariants + 1-cell/WISP 2-cell coboundary energies + discrete node-type
    embeddings via multi-head attention mean, attention spread (std), global mean, and log-damped
    sum, followed by a LayerNorm-GELU MLP decoder (no BatchNorm, strictly batch-independent).
    """

    def __init__(
        self,
        d: int,
        ds: int,
        num_classes: int,
        num_node_types: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        heads: int = 4,
    ) -> None:
        super().__init__()
        if ds not in (1, 2):
            raise ValueError(f"GaugeInvariantSheafReadout requires ds in (1, 2), got ds={ds}.")
        if ds == 2 and d % 2 != 0:
            raise ValueError(f"GaugeInvariantSheafReadout with ds=2 requires even d, got d={d}.")
        self.d = int(d)
        self.ds = int(ds)
        self.k = self.d // self.ds
        self.heads = int(heads)
        self.pooling = "sheaf_gauge"

        inv_dim = (11 if self.ds == 2 else 5) * self.k
        type_dim = min(16, max(4, int(num_node_types)))
        self.node_type_emb = nn.Embedding(max(1, int(num_node_types)), type_dim)
        in_dim = inv_dim + type_dim

        self.node_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attn_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.heads, bias=False),
        )
        graph_dim = 4 * hidden_dim + 1
        self.decoder = nn.Sequential(
            nn.LayerNorm(graph_dim),
            nn.Linear(graph_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        readout_state: SheafReadoutState,
        node_type: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        from torch_geometric.utils import softmax

        inv = stalk_block_invariants(readout_state)
        psi = torch.cat([inv, self.node_type_emb(node_type)], dim=-1)
        u = self.node_proj(psi)  # [N, H]
        h = u.size(-1)

        alpha = softmax(self.attn_score(u), batch, num_nodes=num_graphs, dim=0)  # [N, M]
        u_exp = u.unsqueeze(1)
        a_exp = alpha.unsqueeze(-1)

        mu_heads = u.new_zeros((num_graphs, self.heads, h))
        mu_heads.index_add_(0, batch, a_exp * u_exp)
        mu_attn = mu_heads.mean(dim=1)

        diff_sq = (u_exp - mu_heads[batch]).square()
        var_heads = u.new_zeros((num_graphs, self.heads, h))
        var_heads.index_add_(0, batch, a_exp * diff_sq)
        std_attn = (var_heads.mean(dim=1) + 1e-6).sqrt()

        u_sum = u.new_zeros((num_graphs, h))
        u_sum.index_add_(0, batch, u)
        counts = u.new_zeros((num_graphs,))
        counts.index_add_(0, batch, u.new_ones((u.size(0),)))
        counts_col = counts.clamp(min=1.0).unsqueeze(-1)
        mu_mean = u_sum / counts_col
        sum_damped = u_sum / torch.log(counts_col + 2.0)
        log_size = torch.log1p(counts_col)

        g_repr = torch.cat([mu_attn, std_attn, mu_mean, sum_damped, log_size], dim=-1)
        return self.decoder(g_repr)


class AttentionPooling(nn.Module):
    """HetSheaf's attention pooling (`hetsheaf/graph_classification/pooling.py`, commit 6964e1e):
    scores Linear(h, h) -> Tanh -> Linear(h, heads, bias=False), softmax over each graph's nodes,
    weighted sum per head, heads averaged."""

    def __init__(self, hidden_channels: int, heads: int = ATTENTION_POOLING_HEADS) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.Tanh(),
            nn.Linear(hidden_channels, heads, bias=False),
        )
        self.heads = heads

    def forward(self, x: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        from torch_geometric.utils import softmax

        weights = softmax(self.attention(x), batch, num_nodes=num_graphs, dim=0)  # [N, heads]
        weighted = x.unsqueeze(1) * weights.unsqueeze(-1)                      # [N, heads, h]
        out = x.new_zeros((num_graphs, self.heads, x.size(-1)))
        out.index_add_(0, batch, weighted)
        return out.mean(dim=1)


def pool_nodes(x: torch.Tensor, batch: torch.Tensor, num_graphs: int, pooling: str) -> torch.Tensor:
    """Global mean / max / add pooling of node rows per graph (PyG's global_*_pool semantics)."""
    from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool

    pools = {"mean": global_mean_pool, "max": global_max_pool, "add": global_add_pool}
    return pools[pooling](x, batch, size=num_graphs)


class GraphReadout(nn.Module):
    """Graph classification head (spec v1.15 §3 readouts, §6 GC; J6): `x*` of every node (spec 1.25
    Z3; `[x*, h0]` only under `ablation.ego_head`) -> pooling over the graph's nodes (mean, max, add, or HetSheaf's attention pooling) -> one Linear
    layer. No BatchNorm and no MLP, as HetSheaf's GraphClassifier (pool, then `Linear(hidden,
    out)`, graph_classifier.py:24-50, 98-110) and every GC baseline there."""

    def __init__(self, input_dim: int, num_classes: int, pooling: str) -> None:
        super().__init__()
        if pooling not in GRAPH_POOLINGS:
            raise ValueError(f"graph pooling must be one of {GRAPH_POOLINGS}, got {pooling!r}.")
        self.pooling = pooling
        self.attention = AttentionPooling(input_dim) if pooling == "attention" else None
        self.decoder = nn.Linear(input_dim, num_classes)

    def forward(
        self, node_representation: torch.Tensor, batch: torch.Tensor, num_graphs: int
    ) -> torch.Tensor:
        if self.attention is not None:
            pooled = self.attention(node_representation, batch, num_graphs)
        else:
            pooled = pool_nodes(node_representation, batch, num_graphs, self.pooling)
        return self.decoder(pooled)
