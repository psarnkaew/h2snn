"""Principled Injective Unnormalized Cellular Sheaf + WISP 2-Cell Graph Classifier (`v7.2` GC).

Unifies `v7.2`'s cellular sheaf restriction maps and WISP 2-cell parallel transport with:
1. Injective unnormalized 1-cell sheaf transport + optional spectral (augmented-normalized)
   1-cell coboundary + vectorized WISP 2-cell path-face coboundary (strictly generalizes 1-WL/GINE
   when F=I and gamma=0, while adding signed/rotational transport and higher-order path holonomy).
2. Per-graph normalization (`GraphNorm` for `diag`, exact SO(2)^K-equivariant `EquivariantGraphRMSNorm`
   for `ortho2`): 100% batch-size invariant (zero BatchNorm) while preserving relative node degrees
   and valences within each graph.
3. Multi-scale 0/1/2-cell Cellular Sheaf Cochain Readout: pools all 0-cell diffusion scales
   X^0..X^L, 1-cell edge consensus/coboundary + relation embeddings, and per-length WISP 2-cell
   face consensus, disagreement, and endpoint holonomy via compact linear or shallow MLP heads.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.structures import FaceGroup
from src.models.explicit_sheaf import _rot2, _rot2_t

COCHAIN_HEADS: tuple[str, ...] = ("linear", "mlp")
COCHAIN_POOLS: tuple[str, ...] = ("sum", "sum_mean", "sum_mean_max")
COCHAIN_LAP_NORMS: tuple[str, ...] = ("unnorm", "aug_norm")


class GraphNorm(nn.Module):
    """Per-graph normalization (Cai et al., ICML 2021).

    Strictly batch-size invariant (`bs=1` == `bs=B`) and permutation invariant, while preserving
    relative node norms / valences within each graph (unlike per-node LayerNorm).
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))
        self.bias = nn.Parameter(torch.zeros(self.dim))
        self.mean_scale = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        if x.size(0) == 0:
            return x
        cnt = x.new_zeros((num_graphs,))
        cnt.index_add_(0, batch, x.new_ones((x.size(0),)))
        cnt = cnt.clamp_min(1.0).unsqueeze(-1)
        mean = x.new_zeros((num_graphs, self.dim))
        mean.index_add_(0, batch, x)
        mean = mean / cnt
        x_c = x - self.mean_scale * mean[batch]
        var = x.new_zeros((num_graphs, self.dim))
        var.index_add_(0, batch, x_c.square())
        var = var / cnt
        return self.weight * (x_c * torch.rsqrt(var[batch] + self.eps)) + self.bias


class EquivariantGraphRMSNorm(nn.Module):
    """Exact per-node, per-plane SO(2)^K-equivariant and batch-size-invariant graph RMS norm."""

    def __init__(self, k: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.k = int(k)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, self.k, 1))

    def forward(self, x: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        if x.size(0) == 0:
            return x
        sq = x.square().sum(dim=-1)  # [N, K]
        cnt = x.new_zeros((num_graphs,))
        cnt.index_add_(0, batch, x.new_ones((x.size(0),)))
        cnt = cnt.clamp_min(1.0).unsqueeze(-1)
        mean_sq = x.new_zeros((num_graphs, self.k))
        mean_sq.index_add_(0, batch, sq)
        mean_sq = mean_sq / cnt
        return self.weight * x * torch.rsqrt(mean_sq[batch].unsqueeze(-1) + self.eps)


def _pool_moments(
    x: torch.Tensor,
    batch_idx: torch.Tensor,
    num_graphs: int,
    pool_mode: str,
) -> torch.Tensor:
    """Batch-size-invariant, permutation-invariant multi-moment graph pooling."""
    feat_dim = x.size(-1)
    mult = {"sum": 1, "sum_mean": 2, "sum_mean_max": 3}[pool_mode]
    if x.size(0) == 0:
        return x.new_zeros((num_graphs, feat_dim * mult))
    s = x.new_zeros((num_graphs, feat_dim))
    s.index_add_(0, batch_idx, x)
    if pool_mode == "sum":
        return s / 3.16227766
    cnt = x.new_zeros((num_graphs,))
    cnt.index_add_(0, batch_idx, x.new_ones((x.size(0),)))
    has = cnt > 0
    m = s / cnt.clamp_min(1.0).unsqueeze(-1)
    if pool_mode == "sum_mean":
        return torch.cat([s / 3.16227766, m], dim=-1)
    mx = x.new_full((num_graphs, feat_dim), float("-inf"))
    mx.scatter_reduce_(0, batch_idx.unsqueeze(-1).expand(-1, feat_dim), x, reduce="amax", include_self=True)
    mx = torch.where(has.unsqueeze(-1), mx, torch.zeros_like(mx))
    return torch.cat([s / 3.16227766, m, mx], dim=-1)


class InjectiveCochainSheafGC(nn.Module):
    """Unified injective 1-cell sheaf + WISP 2-cell encoder and 0/1/2-cochain graph classifier.

    Supports both `diag` (`ds=1, K=d`) and `ortho2` (`ds=2, K=d/2`, exact per-node per-plane
    SO(2)^K gauge equivariance in propagation and exact SO(2)^K invariance in readout).
    """

    def __init__(
        self,
        d: int,
        num_layers: int,
        map_type: str,
        num_node_types: int,
        num_relations: int,
        num_classes: int,
        face_lengths: Sequence[int],
        self_inverse_relations: Sequence[int] = (),
        dropout: float = 0.2,
        head_dropout: float = 0.2,
        head_type: str = "linear",
        head_hidden_dim: int = 64,
        pool_mode: str = "sum_mean",
        lap_norm: str = "unnorm",
        use_cochain_12: bool = True,
        use_wisp: bool = True,
    ) -> None:
        super().__init__()
        if map_type not in ("diag", "ortho2"):
            raise ValueError(f"InjectiveCochainSheafGC supports 'diag' or 'ortho2', got {map_type!r}.")
        if head_type not in COCHAIN_HEADS:
            raise ValueError(f"gc_cochain_head must be in {COCHAIN_HEADS}, got {head_type!r}.")
        if pool_mode not in COCHAIN_POOLS:
            raise ValueError(f"gc_cochain_pool must be in {COCHAIN_POOLS}, got {pool_mode!r}.")
        if lap_norm not in COCHAIN_LAP_NORMS:
            raise ValueError(f"gc_cochain_lap_norm must be in {COCHAIN_LAP_NORMS}, got {lap_norm!r}.")

        self.d = int(d)
        self.ds = 1 if map_type == "diag" else 2
        if self.d % self.ds != 0:
            raise ValueError(f"map_type={map_type!r} requires even d, got d={d}.")
        self.k = self.d // self.ds
        self.num_layers = int(num_layers)
        self.map_type = map_type
        self.num_node_types = max(1, int(num_node_types))
        self.num_relations = max(1, int(num_relations))
        self.num_classes = int(num_classes)
        self.face_lengths = tuple(sorted(set(int(x) for x in face_lengths))) or (2, 3, 4)
        self.self_inverse_relations = tuple(int(r) for r in self_inverse_relations)
        self.head_type = head_type
        self.pool_mode = pool_mode
        self.lap_norm = lap_norm
        self.use_cochain_12 = bool(use_cochain_12)
        self.use_wisp = bool(use_wisp)

        type_dim = 16
        self.nt_emb = nn.Embedding(self.num_node_types, self.d)
        self.rel_emb = nn.Embedding(self.num_relations, self.d)
        self.nt_map_emb = nn.Embedding(self.num_node_types, type_dim)
        self.rel_map_emb = nn.Embedding(self.num_relations, type_dim)

        # Shared dynamic restriction map predictor with explicit endpoint type conditioning.
        map_in_node = self.d if self.ds == 1 else self.k
        map_out = 2 * self.k if self.ds == 2 else 2 * self.d
        self.map_norms = nn.ModuleList([nn.LayerNorm(map_in_node) for _ in range(self.num_layers)])
        mlp_h = min(128, max(32, self.d))
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * map_in_node + 3 * type_dim, mlp_h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_h, map_out),
        )
        nn.init.zeros_(self.edge_mlp[-1].weight)
        nn.init.zeros_(self.edge_mlp[-1].bias)

        # Per-length WISP 2-cell positive face weight learners w_{f,k}.
        self.face_enc = nn.ModuleDict({
            str(L): nn.Sequential(
                nn.Linear((L + 1) * self.k + L * type_dim, 32),
                nn.GELU(),
                nn.Linear(32, self.k),
            )
            for L in self.face_lengths
        })
        for mod in self.face_enc.values():
            nn.init.constant_(mod[-1].bias, math.log(math.expm1(0.5)))

        # Learnable diffusion / aggregation scalars (10x LR, 0 weight decay).
        self.eps_self = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in range(self.num_layers)])
        self.theta_lap = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in range(self.num_layers)])
        self.theta_wisp = nn.ParameterList(
            [nn.Parameter(torch.tensor(math.log(math.expm1(0.5)))) for _ in range(self.num_layers)]
        )
        self.drop = nn.Dropout(dropout)
        self.head_drop = nn.Dropout(head_dropout)

        if self.ds == 1:
            self.lin1 = nn.ModuleList([nn.Linear(self.d, self.d) for _ in range(self.num_layers)])
            self.gn1 = nn.ModuleList([GraphNorm(self.d) for _ in range(self.num_layers)])
            self.lin2 = nn.ModuleList([nn.Linear(self.d, self.d) for _ in range(self.num_layers)])
            self.gn2 = nn.ModuleList([GraphNorm(self.d) for _ in range(self.num_layers)])
        else:
            # Exact SO(2)^K-equivariant cross-plane norm-gated nonlinear update + EquivariantGraphRMSNorm.
            self.norm_gate = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(self.k, self.k),
                    nn.LayerNorm(self.k),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(self.k, self.k),
                )
                for _ in range(self.num_layers)
            ])
            self.gn_eq = nn.ModuleList([EquivariantGraphRMSNorm(self.k) for _ in range(self.num_layers)])

        # Multi-scale 0-cell, 1-cell, and per-length WISP 2-cell readout heads.
        mult = {"sum": 1, "sum_mean": 2, "sum_mean_max": 3}[pool_mode]
        v0_dim = self.d if self.ds == 1 else self.k
        vt_dim = self.d if self.ds == 1 else 3 * self.k
        e_dim = (2 * self.d + type_dim) if self.ds == 1 else (4 * self.k + type_dim)
        p_dim = 3 * self.k

        out_w = self.num_classes if head_type == "linear" else int(head_hidden_dim)
        self.heads_0 = nn.ModuleList(
            [nn.Linear(v0_dim * mult, out_w)]
            + [nn.Linear(vt_dim * mult, out_w) for _ in range(self.num_layers)]
        )
        if self.use_cochain_12:
            self.head_1: nn.Linear | None = nn.Linear(e_dim * mult, out_w)
            self.heads_2: nn.ModuleDict | None = nn.ModuleDict({
                str(L): nn.Linear(p_dim * mult, out_w) for L in self.face_lengths
            })
        else:
            self.head_1 = None
            self.heads_2 = None

        if head_type == "mlp":
            self.final_head: nn.Module | None = nn.Sequential(
                nn.LayerNorm(out_w),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(out_w, self.num_classes),
            )
        else:
            self.final_head = None

    def scalar_parameters(self) -> list[nn.Parameter]:
        return list(self.eps_self) + list(self.theta_lap) + list(self.theta_wisp)

    def _node_map_input(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if self.ds == 1:
            return self.map_norms[layer_idx](x)
        # SO(2)^K-invariant per-plane norms feed the map predictor so maps are gauge-covariant.
        n = x.size(0)
        norms = torch.sqrt(x.view(n, self.k, 2).square().sum(dim=-1) + 1e-6)
        return self.map_norms[layer_idx](norms)

    def _maps(
        self,
        x_in: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        nt: torch.Tensor,
        rel_m: torch.Tensor,
        self_inv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nt_e = self.nt_map_emb(nt)
        both = self.edge_mlp(torch.cat([x_in[u], x_in[v], nt_e[u], nt_e[v], rel_m], dim=-1))
        half = both.size(-1) // 2
        if self.ds == 2:
            fs = math.pi * torch.tanh(both[:, :half])
            ft = math.pi * torch.tanh(both[:, half:])
            if bool(self_inv.any()):
                idx = self_inv.nonzero(as_tuple=True)[0]
                sw = self.edge_mlp(
                    torch.cat([x_in[v[idx]], x_in[u[idx]], nt_e[v[idx]], nt_e[u[idx]], rel_m[idx]], dim=-1)
                )
                ft = ft.index_copy(0, idx, math.pi * torch.tanh(sw[:, :half]))
            return fs, ft
        fs = torch.tanh(1.0 + both[:, :half])
        ft = torch.tanh(1.0 + both[:, half:])
        if bool(self_inv.any()):
            idx = self_inv.nonzero(as_tuple=True)[0]
            sw = self.edge_mlp(
                torch.cat([x_in[v[idx]], x_in[u[idx]], nt_e[v[idx]], nt_e[u[idx]], rel_m[idx]], dim=-1)
            )
            ft = ft.index_copy(0, idx, torch.tanh(1.0 + sw[:, :half]))
        return fs, ft

    def _wisp_weights(self, h0: torch.Tensor, groups: tuple[FaceGroup, ...]) -> list[torch.Tensor]:
        n = h0.size(0)
        h_inv = torch.log1p(h0.view(n, self.k, 2).square().sum(dim=-1)) if self.ds == 2 else h0
        ws: list[torch.Tensor] = []
        for grp in groups:
            length = int(grp.face_node_index.size(1)) - 1
            key = str(length)
            if key not in self.face_enc:
                ws.append(h0.new_ones((grp.num_faces, self.k)))
                continue
            inp = torch.cat([
                h_inv[grp.face_node_index].reshape(grp.num_faces, -1),
                self.rel_map_emb(grp.relation_index).reshape(grp.num_faces, -1),
            ], dim=-1)
            w = F.softplus(self.face_enc[key](inp)).clamp(max=5.0)
            if grp.path_weight is not None:
                w = w * grp.path_weight.to(w.dtype).unsqueeze(-1)
            ws.append(w)
        return ws

    def _diag_transport(
        self, fs: torch.Tensor, ft: torch.Tensor, edges: torch.Tensor, sign: torch.Tensor
    ) -> torch.Tensor:
        """Vectorized diag path parallel transport `[P, L+1, K]` via `torch.cumprod` (no inner hop loop)."""
        fwd = (sign > 0).unsqueeze(-1)
        near = torch.where(fwd, fs[edges], ft[edges])
        far = torch.where(fwd, ft[edges], fs[edges])
        step = torch.tanh(2.0 * near * far)  # [P, L, K]
        ones = step.new_ones((step.size(0), 1, self.k))
        return torch.cat([ones, torch.cumprod(step, dim=1)], dim=1)

    def _ortho2_transport_angles(
        self, fs: torch.Tensor, ft: torch.Tensor, edges: torch.Tensor, sign: torch.Tensor
    ) -> torch.Tensor:
        """Vectorized SO(2) path transport angles `[P, L+1, K]` via `torch.cumsum`."""
        fwd = (sign > 0).unsqueeze(-1)
        step = torch.where(fwd, ft[edges], fs[edges]) - torch.where(fwd, fs[edges], ft[edges])
        zeros = step.new_zeros((step.size(0), 1, self.k))
        return torch.cat([zeros, torch.cumsum(step, dim=1)], dim=1)

    def _propagate_from_h0(
        self,
        h0: torch.Tensor,
        node_type: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        face_groups: tuple[FaceGroup, ...],
        batch: torch.Tensor,
        num_graphs: int,
        override_maps: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[list[torch.Tensor], tuple[torch.Tensor, torch.Tensor], tuple[FaceGroup, ...], list[torch.Tensor]]:
        n = h0.size(0)
        u, v = edge_index[0], edge_index[1]
        rel_full = self.rel_emb(edge_type)
        rel_m = self.rel_map_emb(edge_type)
        self_inv_tbl = torch.zeros(self.num_relations, dtype=torch.bool, device=h0.device)
        if self.self_inverse_relations:
            self_inv_tbl[list(self.self_inverse_relations)] = True
        self_inv = self_inv_tbl[edge_type]

        groups = tuple(g for g in face_groups if g.num_faces > 0) if self.use_wisp else ()
        f_weights = self._wisp_weights(h0, groups) if groups else []

        states = [h0]
        x = h0
        last_maps = (h0.new_zeros((0, self.k)), h0.new_zeros((0, self.k)))
        for t in range(self.num_layers):
            if override_maps is not None:
                fs, ft = override_maps[t]
            else:
                fs, ft = self._maps(self._node_map_input(x, t), u, v, node_type, rel_m, self_inv)
            last_maps = (fs, ft)
            eps = self.eps_self[t]
            lam = torch.tanh(self.theta_lap[t])
            gamma = F.softplus(self.theta_wisp[t])

            if self.ds == 1:
                agg = torch.zeros_like(x)
                lap = torch.zeros_like(x)
                if u.numel() > 0:
                    msg_u_to_v = F.gelu(ft * (fs * x[u]) + rel_full)
                    msg_v_to_u = F.gelu(fs * (ft * x[v]) + rel_full)
                    agg.index_add_(0, v, msg_u_to_v)
                    agg.index_add_(0, u, msg_v_to_u)
                    if self.lap_norm == "aug_norm":
                        deg = x.new_zeros((n, self.d))
                        deg.index_add_(0, u, fs.square())
                        deg.index_add_(0, v, ft.square())
                        inv_s = (deg + 1.0).rsqrt()
                        xt = inv_s * x
                        diff = fs * xt[u] - ft * xt[v]
                        lap.index_add_(0, u, fs * diff)
                        lap.index_add_(0, v, -ft * diff)
                        lap = inv_s * lap
                    else:
                        diff = fs * x[u] - ft * x[v]
                        lap.index_add_(0, u, fs * diff)
                        lap.index_add_(0, v, -ft * diff)

                wisp_out = torch.zeros_like(x)
                if groups:
                    w_cnt = x.new_zeros((n, self.k))
                    for grp, w_k in zip(groups, f_weights):
                        nodes = grp.face_node_index
                        t_mat = self._diag_transport(fs, ft, grp.face_edge_index, grp.face_edge_sign)
                        tx = t_mat * x[nodes]
                        rem = tx - tx.mean(dim=1, keepdim=True)
                        mult = w_k.unsqueeze(1)
                        wisp_out.index_add_(0, nodes.reshape(-1), (mult * t_mat * rem).reshape(-1, self.k))
                        w_cnt.index_add_(0, nodes.reshape(-1), mult.expand(-1, nodes.size(1), -1).reshape(-1, self.k))
                    wisp_out = wisp_out * torch.rsqrt(w_cnt.clamp_min(1.0))

                comb = (1.0 + eps) * x + agg - lam * lap - gamma * wisp_out
                h = F.gelu(self.gn1[t](self.lin1[t](comb), batch, num_graphs))
                h = self.drop(h)
                x = F.gelu(self.gn2[t](self.lin2[t](h), batch, num_graphs))
            else:
                xv = x.view(n, self.k, 2)
                cs, ss = torch.cos(fs), torch.sin(fs)
                ct, st = torch.cos(ft), torch.sin(ft)
                agg = torch.zeros_like(xv)
                lap = torch.zeros_like(xv)
                if u.numel() > 0:
                    fu = _rot2(cs, ss, xv[u])
                    fv = _rot2(ct, st, xv[v])
                    agg.index_add_(0, v, _rot2_t(ct, st, fu))
                    agg.index_add_(0, u, _rot2_t(cs, ss, fv))
                    if self.lap_norm == "aug_norm":
                        deg = x.new_zeros((n, self.k))
                        ones = x.new_ones((u.size(0), self.k))
                        deg.index_add_(0, u, ones)
                        deg.index_add_(0, v, ones)
                        inv_s = (deg + 1.0).rsqrt().unsqueeze(-1)
                        xt = inv_s * xv
                        diff = _rot2(cs, ss, xt[u]) - _rot2(ct, st, xt[v])
                        lap.index_add_(0, u, _rot2_t(cs, ss, diff))
                        lap.index_add_(0, v, -_rot2_t(ct, st, diff))
                        lap = inv_s * lap
                    else:
                        diff = fu - fv
                        lap.index_add_(0, u, _rot2_t(cs, ss, diff))
                        lap.index_add_(0, v, -_rot2_t(ct, st, diff))

                wisp_out = torch.zeros_like(xv)
                if groups:
                    w_cnt = x.new_zeros((n, self.k))
                    for grp, w_k in zip(groups, f_weights):
                        nodes = grp.face_node_index
                        t_th = self._ortho2_transport_angles(fs, ft, grp.face_edge_index, grp.face_edge_sign)
                        ct_p, st_p = torch.cos(t_th), torch.sin(t_th)
                        tx = _rot2(ct_p, st_p, xv[nodes])
                        rem = tx - tx.mean(dim=1, keepdim=True)
                        mult = w_k.unsqueeze(1)
                        wisp_out.index_add_(
                            0,
                            nodes.reshape(-1),
                            (mult.unsqueeze(-1) * _rot2_t(ct_p, st_p, rem)).reshape(-1, self.k, 2),
                        )
                        w_cnt.index_add_(0, nodes.reshape(-1), mult.expand(-1, nodes.size(1), -1).reshape(-1, self.k))
                    wisp_out = wisp_out * torch.rsqrt(w_cnt.clamp_min(1.0)).unsqueeze(-1)

                comb = (1.0 + eps) * xv + agg - lam * lap - gamma * wisp_out
                # Exact SO(2)^K-equivariant cross-plane norm-gated nonlinear update.
                norms = torch.sqrt(comb.square().sum(dim=-1) + 1e-6)  # [N, K]
                gate = F.gelu(norms + self.norm_gate[t](norms)) / norms  # [N, K]
                xv = self.gn_eq[t](comb * gate.unsqueeze(-1), batch, num_graphs)
                x = xv.reshape(n, self.d)
            states.append(x)

        return states, last_maps, groups, f_weights

    def readout_from_states(
        self,
        states: list[torch.Tensor],
        last_maps: tuple[torch.Tensor, torch.Tensor],
        groups: tuple[FaceGroup, ...],
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        n = states[0].size(0)
        u, v = edge_index[0], edge_index[1]
        rel_m = self.rel_map_emb(edge_type)

        # 0-cell multi-scale readout across layers 0..L.
        if self.ds == 1:
            acc = self.heads_0[0](_pool_moments(states[0], batch, num_graphs, self.pool_mode))
            for t in range(1, self.num_layers + 1):
                acc = acc + self.heads_0[t](
                    self.head_drop(_pool_moments(states[t], batch, num_graphs, self.pool_mode))
                )
        else:
            s0 = states[0].view(n, self.k, 2)
            inv0 = torch.log1p(s0.square().sum(dim=-1))
            acc = self.heads_0[0](_pool_moments(inv0, batch, num_graphs, self.pool_mode))
            for t in range(1, self.num_layers + 1):
                st = states[t].view(n, self.k, 2)
                invt = torch.cat([
                    torch.log1p(st.square().sum(dim=-1)),
                    torch.asinh((s0 * st).sum(dim=-1)),
                    torch.asinh(s0[..., 0] * st[..., 1] - s0[..., 1] * st[..., 0]),
                ], dim=-1)
                acc = acc + self.heads_0[t](
                    self.head_drop(_pool_moments(invt, batch, num_graphs, self.pool_mode))
                )

        # 1-cell (edge) + per-length 2-cell (WISP face/holonomy) cochain readout.
        if self.use_cochain_12 and self.head_1 is not None and self.heads_2 is not None:
            fs, ft = last_maps
            x_fin = states[-1]
            if u.numel() > 0:
                if self.ds == 1:
                    fu, fv = fs * x_fin[u], ft * x_fin[v]
                    m0 = 0.5 * (fu + fv)
                    d0 = (fu - fv).abs()
                    e_inv = torch.cat([m0, d0, rel_m], dim=-1)
                else:
                    xv = x_fin.view(n, self.k, 2)
                    fu = _rot2(torch.cos(fs), torch.sin(fs), xv[u])
                    fv = _rot2(torch.cos(ft), torch.sin(ft), xv[v])
                    m0, d0 = 0.5 * (fu + fv), fu - fv
                    e_inv = torch.cat([
                        torch.log1p(m0.square().sum(dim=-1)),
                        torch.log1p(d0.square().sum(dim=-1)),
                        torch.asinh((m0 * d0).sum(dim=-1)),
                        torch.asinh(m0[..., 0] * d0[..., 1] - m0[..., 1] * d0[..., 0]),
                        rel_m,
                    ], dim=-1)
                acc = acc + self.head_1(
                    self.head_drop(_pool_moments(e_inv, batch[u], num_graphs, self.pool_mode))
                )
            for grp in groups:
                length = int(grp.face_node_index.size(1)) - 1
                key = str(length)
                if key not in self.heads_2:
                    continue
                nodes = grp.face_node_index
                if self.ds == 1:
                    t_mat = self._diag_transport(fs, ft, grp.face_edge_index, grp.face_edge_sign)
                    tx = (t_mat * x_fin[nodes]).unsqueeze(-1)
                else:
                    xv = x_fin.view(n, self.k, 2)
                    t_th = self._ortho2_transport_angles(fs, ft, grp.face_edge_index, grp.face_edge_sign)
                    tx = _rot2(torch.cos(t_th), torch.sin(t_th), xv[nodes])
                zb = tx.mean(dim=1)
                dis = (tx - zb.unsqueeze(1)).square().sum(dim=-1).mean(dim=1)
                cons = zb.square().sum(dim=-1)
                hol = (tx[:, 0] - tx[:, -1]).square().sum(dim=-1)
                p_inv = torch.cat([torch.log1p(cons), torch.log1p(dis), torch.log1p(hol)], dim=-1)
                p_batch = batch[nodes[:, 0]]
                acc = acc + self.heads_2[key](
                    self.head_drop(_pool_moments(p_inv, p_batch, num_graphs, self.pool_mode))
                )

        if self.final_head is not None:
            return self.final_head(acc)
        return acc

    def forward(
        self,
        node_type: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        face_groups: tuple[FaceGroup, ...],
        batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        h0 = self.nt_emb(node_type)
        states, last_maps, groups, _ = self._propagate_from_h0(
            h0, node_type, edge_index, edge_type, face_groups, batch, num_graphs
        )
        return self.readout_from_states(states, last_maps, groups, edge_index, edge_type, batch, num_graphs)
