"""Win-plan v5-unified: explicit multi-layer anchored path-sheaf encoder (`model.propagation:
explicit_anchored`). L layers of Pre-Norm signed residual diffusion:

    op_t   = Operator(LN_t(X^t))
    X^{t+1} = (1 - alpha) X^t + alpha H0 - eta_t Dropout(Delta_hat_t (X^t W_t)),
    Z      = sum_{t=0}^L beta_t * X^t,     beta_{t,c} = 1/(L+1) + B_{t,c}  (raw Z, no final LN)

with Delta_hat_t = D_t^{-1/2} (Delta_edge_t + gamma_t L_path_t) D_t^{-1/2} built from a shared
edge-map MLP reading LN_t(X^t) (dynamic per-layer maps with 1/L map parameters) and positive
channel-wise WISP face weights w_{f,c} applied identically to L_path_t and D_t.

One block algebra for both map types: a map of one channel group is a `[ds, ds]` block, `K` groups
per node (`diag`: ds = 1, K = d; `general2`: ds = 2, K = d / 2). States are `[N, K, ds]`, maps
`[E, K, ds, ds]`, face weights `[P, K]` (or `[P]` broadcast to `[P, K]`).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

_EPS = 1e-4
_MAP_TYPES = ("diag", "general2", "ortho2")
_MAP_LEARNERS = ("edge_mlp", "relation_only")
_PATH_TRANSPORTS = ("tanh", "unit")
_PATH_MODES = ("full", "type_weighted", "holonomy")
_READOUT_MODES = ("sum", "multi_view")


def block_size(map_type: str) -> int:
    if map_type not in _MAP_TYPES:
        raise ValueError(f"explicit_map_type must be one of {_MAP_TYPES}, got {map_type!r}.")
    return 1 if map_type == "diag" else 2


def inverse_sqrt_spd2(a: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    """Closed-form `A^{-1/2}` of symmetric `[..., 2, 2]` blocks (no eigendecomposition): with
    `s = sqrt(max(ac - b^2, eps^2))`, `t = sqrt(max(a + c + 2 s, eps))`,
    `A^{-1/2} = [[c + s, -b], [-b, a + s]] / (s t)`."""
    p, b, c = a[..., 0, 0], a[..., 0, 1], a[..., 1, 1]
    s = torch.sqrt(torch.clamp(p * c - b * b, min=eps * eps))
    t = torch.sqrt(torch.clamp(p + c + 2.0 * s, min=eps))
    inv = torch.stack([torch.stack([c + s, -b], dim=-1), torch.stack([-b, p + s], dim=-1)], dim=-2)
    return inv / (s * t)[..., None, None]


def _mv(m: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """`[..., K, a, b] @ [..., K, b] -> [..., K, a]`."""
    return torch.einsum("...kab,...kb->...ka", m, x)


def _mtv(m: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """`m^T x`."""
    return torch.einsum("...kab,...ka->...kb", m, x)


def _gram(m: torch.Tensor) -> torch.Tensor:
    """`m^T m` of `[..., K, ds, ds]` blocks."""
    return torch.einsum("...kab,...kac->...kbc", m, m)


def _rot2(c: torch.Tensor, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact 2x2 SO(2) matrix-vector multiply R(theta) x without allocating [..., 2, 2] blocks."""
    x0, x1 = x[..., 0], x[..., 1]
    return torch.stack([c * x0 - s * x1, s * x0 + c * x1], dim=-1)


def _rot2_t(c: torch.Tensor, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact 2x2 SO(2) transpose multiply R(theta)^T x."""
    x0, x1 = x[..., 0], x[..., 1]
    return torch.stack([c * x0 + s * x1, -s * x0 + c * x1], dim=-1)


class SheafReadoutState(NamedTuple):
    """Exact sheaf co-frame stalks and gauge-invariant 1-cell / WISP 2-cell energies exposed by
    `ExplicitPathSheafEncoder` (v7.2) for graph-level readout."""

    h0: torch.Tensor      # [N, d] initial stalk
    z_edge: torch.Tensor  # [N, d] edge-sheaf diffused stalk
    z_path: torch.Tensor  # [N, d] WISP path-face residual / branch state
    e_edge: torch.Tensor  # [N, K] per-node, per-block 1-cell coboundary energy (>= 0)
    e_path: torch.Tensor  # [N, K] per-node, per-block WISP 2-cell disagreement energy (>= 0)
    ds: int               # 2 for ortho2/general2, 1 for diag


def soft_rms(x: torch.Tensor) -> torch.Tensor:
    """Parameter-free zero-preserving Soft-RMS scaling: `x / sqrt(1 + mean_c(x^2))`.
    Maps 0 -> 0 with identity Jacobian at the origin, does not amplify tiny residuals,
    and bounds output RMS <= 1."""
    rms_sq = x.float().square().mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(1.0 + rms_sq).to(x.dtype)


class ResidualLowRankLinear(nn.Module):
    """Residual low-rank map `W(x) = x + (x V) U^T`, zero-initialized on `U` so `W = I` at init."""

    def __init__(self, d: int, rank: int) -> None:
        super().__init__()
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, d, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.down(x))


def _make_layer_weight(d: int, w_rank: int, no_weight: bool = False) -> nn.Module:
    if no_weight:
        return nn.Identity()
    if w_rank > 0:
        return ResidualLowRankLinear(d, w_rank)
    w = nn.Linear(d, d, bias=False)
    nn.init.eye_(w.weight)
    return w


class ExplicitLayer(nn.Module):
    """Per-layer transform `W_t` (or shared `W`, or Identity `no_weight`), pre-norm `LN_t`, dropout, and diffusion scalars `eta_t`, `gamma_t`.
    Restriction maps are predicted by the encoder's shared `edge_mlp` from `LN_t(X^t)` (M3)."""

    def __init__(self, d: int, dropout: float, shared_weight: nn.Module | None = None,
                 w_rank: int = 0, has_gamma: bool = True, no_weight: bool = False) -> None:
        super().__init__()
        self.d = d
        self.weight = shared_weight if shared_weight is not None else _make_layer_weight(d, w_rank, no_weight=no_weight)
        self.norm = nn.LayerNorm(d)                             # pre-norm LN_t for map prediction
        self.dropout = nn.Dropout(dropout)
        self.theta_eta = nn.Parameter(torch.zeros(()))          # eta = sigmoid(0) = 0.5
        self.theta_gamma: nn.Parameter | None = (
            nn.Parameter(torch.tensor(math.log(math.expm1(0.5)))) if has_gamma else None
        )


class ExplicitPathSheafEncoder(nn.Module):
    """The L-layer unified encoder. `forward(h0, edge_index, rel, self_inverse, groups, weights, num_nodes)`:
    `groups` the non-empty WISP face groups, `weights` their positive `[P, K]` (or `[P]`) face weights
    `w_{f,c} m_f`, or empty (no path term)."""

    def __init__(self, d: int, d_r: int, layers: int, map_type: str, alpha_init: float,
                 dropout: float, checkpointing: bool = True, final_norm: bool = False,
                 share_weight: bool = False, rel_1hop: bool = False, num_relations: int = 0,
                 disable_anchor: bool = False, w_rank: int = 0, edge_mlp_hidden_dim: int = 0,
                 two_branch: bool = False, path_layers: int = 1,
                 rel_attn: bool = False, rel_attn_dim: int = 0,
                 aug_degree: bool = False, static_maps: bool = False, fixed_lphp: bool = False,
                 path_transport: str = "tanh", path_mode: str = "full",
                 num_node_types: int = 0, readout_mode: str = "sum",
                 rel_norm: bool = False, rel_norm_mode: str = "scalar",
                 no_weight: bool = False, free_beta: bool = False,
                 path_residual: bool = False, path_res_gate: bool = False,
                 path_res_gate_init: float = 0.25, map_learner: str = "edge_mlp") -> None:
        super().__init__()
        if layers < 1:
            raise ValueError(f"explicit_layers must be >= 1, got {layers}.")
        if path_layers < 1:
            raise ValueError(f"explicit_path_layers must be >= 1, got {path_layers}.")
        if not 0.0 < alpha_init < 1.0:
            raise ValueError(f"explicit_alpha_init must be in (0, 1), got {alpha_init}.")
        if path_transport not in _PATH_TRANSPORTS:
            raise ValueError(f"explicit_path_transport must be one of {_PATH_TRANSPORTS}, got {path_transport!r}.")
        if path_mode not in _PATH_MODES:
            raise ValueError(f"explicit_path_mode must be one of {_PATH_MODES}, got {path_mode!r}.")
        if path_mode == "type_weighted" and int(num_node_types) < 1:
            raise ValueError("explicit_path_mode 'type_weighted' requires num_node_types >= 1.")
        if readout_mode not in _READOUT_MODES:
            raise ValueError(f"explicit_readout_mode must be one of {_READOUT_MODES}, got {readout_mode!r}.")
        self.ds = block_size(map_type)
        if d % self.ds:
            raise ValueError(f"explicit_map_type {map_type!r} needs d divisible by {self.ds}, got {d}.")
        self.d, self.k, self.num_layers, self.map_type = d, d // self.ds, layers, map_type
        self.num_path_layers = int(path_layers)
        self.checkpointing = checkpointing
        self.use_final_norm = bool(final_norm)
        self.use_share_weight = bool(share_weight)
        self.use_rel_1hop = bool(rel_1hop)
        self.disable_anchor = bool(disable_anchor)
        self.use_two_branch = bool(two_branch)
        self.use_rel_attn = bool(rel_attn)
        self.num_relations = int(num_relations)
        self.aug_degree = bool(aug_degree)
        self.use_static_maps = bool(static_maps)
        self.use_fixed_lphp = bool(fixed_lphp)
        self.path_transport = str(path_transport)
        self.path_mode = str(path_mode)
        self.readout_mode = str(readout_mode)
        self.use_rel_norm = bool(rel_norm)
        self.rel_norm_mode = str(rel_norm_mode)
        self.no_weight = bool(no_weight)
        self.free_beta = bool(free_beta)
        self.use_path_residual = bool(path_residual)
        self.use_path_res_gate = bool(path_res_gate)
        self.path_res_gate_init = float(path_res_gate_init)
        self.map_learner = str(map_learner)
        if self.map_learner not in _MAP_LEARNERS:
            raise ValueError(f"explicit_map_learner must be one of {_MAP_LEARNERS}, got {self.map_learner!r}.")
        if self.map_learner == "relation_only":
            if self.map_type != "diag":
                raise ValueError(
                    f"explicit_map_learner='relation_only' currently supports map_type='diag' only, got {self.map_type!r}."
                )
            if self.num_relations < 1:
                raise ValueError(f"explicit_map_learner='relation_only' requires num_relations >= 1, got {self.num_relations}.")
        if self.use_path_residual and not self.use_two_branch:
            raise ValueError("explicit_path_residual=True requires explicit_two_branch=True.")
        if self.use_path_res_gate and not self.use_path_residual:
            raise ValueError("explicit_path_res_gate=True requires explicit_path_residual=True.")
        if not 0.0 < self.path_res_gate_init < 1.0:
            raise ValueError(f"explicit_path_res_gate_init must be in (0, 1), got {self.path_res_gate_init!r}.")
        self.num_node_types = int(num_node_types)
        if self.rel_norm_mode not in ("scalar", "channel"):
            raise ValueError(f"explicit_rel_norm_mode must be 'scalar' or 'channel', got {self.rel_norm_mode!r}.")
        if self.use_rel_norm and self.num_relations < 1:
            raise ValueError(f"explicit_rel_norm requires num_relations >= 1, got {self.num_relations}.")
        rel_shape = (self.num_relations, self.k) if self.rel_norm_mode == "channel" else (self.num_relations,)
        self.rel_norm_logits: nn.Parameter | None = (
            nn.Parameter(torch.full(rel_shape, math.log(math.expm1(1.0))))
            if self.use_rel_norm else None
        )
        self.path_node_type_logits: nn.Parameter | None = (
            nn.Parameter(torch.full((self.num_node_types,), math.log(math.expm1(1.0))))
            if self.path_mode == "type_weighted" else None
        )
        # M3: shared edge-map MLP or pure relation-only restriction map table.
        hidden = int(edge_mlp_hidden_dim) if int(edge_mlp_hidden_dim) > 0 else min(128, d)
        if self.map_type == "ortho2":
            out = 2 * self.k                                    # one SO(2) angle per side per 2x2 block
        elif self.ds == 1:
            out = 2 * d
        else:
            out = 8 * self.k                                    # two full 2x2 blocks per fact
        self.edge_mlp: nn.Sequential | None = None
        self.rel_map_raw: nn.Parameter | None = None
        if self.map_learner == "relation_only":
            # Raw = 0 at init -> tanh(1.0 + 0) = 0.762 I, matching edge_mlp initialization.
            self.rel_map_raw = nn.Parameter(torch.zeros(self.num_relations, out))
        else:
            self.edge_mlp = nn.Sequential(nn.Linear(2 * d + d_r, hidden), nn.GELU(), nn.Dropout(dropout),
                                          nn.Linear(hidden, out))
            nn.init.zeros_(self.edge_mlp[-1].weight)            # raw = 0 at init -> tanh(1 I) = 0.762 I
            nn.init.zeros_(self.edge_mlp[-1].bias)
        shared_w = _make_layer_weight(d, w_rank, no_weight=self.no_weight) if (self.use_share_weight or self.no_weight) else None
        self.layers = nn.ModuleList([
            ExplicitLayer(d, dropout, shared_weight=shared_w, w_rank=w_rank,
                          has_gamma=not self.use_two_branch, no_weight=self.no_weight)
            for _ in range(layers)
        ])
        self.theta_alpha = nn.Parameter(torch.tensor(math.log(alpha_init / (1.0 - alpha_init))))
        # M2: unconstrained signed per-channel depth offsets B_{t,c}, beta_{t,c} = 1/(L+1) + B_{t,c}.
        # Deliberately NOT in scalar_parameters(): lives in base-LR + weight-decay group so decay pulls
        # beta toward the uniform mean 1/(L+1).
        self.layer_weights = nn.Parameter(torch.zeros(layers + 1, d))
        self.path_layers_list: nn.ModuleList | None = None
        self.theta_alpha_path: nn.Parameter | None = None
        self.path_layer_weights: nn.Parameter | None = None
        self.branch_norm_edge: nn.LayerNorm | None = None
        self.branch_norm_path: nn.LayerNorm | None = None
        self.branch_gate: nn.Sequential | None = None
        if self.use_two_branch:
            shared_w_path = _make_layer_weight(d, w_rank, no_weight=self.no_weight) if (self.use_share_weight or self.no_weight) else None
            self.path_layers_list = nn.ModuleList([
                ExplicitLayer(d, dropout, shared_weight=shared_w_path, w_rank=w_rank,
                              has_gamma=False, no_weight=self.no_weight)
                for _ in range(self.num_path_layers)
            ])
            self.theta_alpha_path = nn.Parameter(torch.tensor(math.log(alpha_init / (1.0 - alpha_init))))
            path_beta_rows = self.num_path_layers if self.use_path_residual else (self.num_path_layers + 1)
            self.path_layer_weights = nn.Parameter(torch.zeros(path_beta_rows, d))
            self.theta_res_gate: nn.Parameter | None = (
                nn.Parameter(torch.tensor(math.log(self.path_res_gate_init / (1.0 - self.path_res_gate_init))))
                if (self.use_path_res_gate and self.readout_mode != "multi_view") else None
            )
            if not (self.use_path_residual and self.readout_mode == "multi_view"):
                self.branch_norm_edge = nn.LayerNorm(d)
                self.branch_norm_path = nn.LayerNorm(d)
                gate_hidden = min(64, d)
                self.branch_gate = nn.Sequential(nn.Linear(2 * d, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 2))
                nn.init.zeros_(self.branch_gate[-1].weight)
                nn.init.zeros_(self.branch_gate[-1].bias)
        self.mv_norm_self: nn.LayerNorm | None = None
        self.mv_norm_edge: nn.LayerNorm | None = None
        self.mv_norm_path: nn.LayerNorm | None = None
        self.mv_drop: nn.Dropout | None = None
        self.mv_proj: nn.Linear | None = None
        if self.readout_mode == "multi_view":
            n_views = 3 if self.use_two_branch else 2
            self.mv_norm_self = nn.LayerNorm(d)
            self.mv_norm_edge = nn.LayerNorm(d)
            if self.use_two_branch and not self.use_path_residual:
                self.mv_norm_path = nn.LayerNorm(d)
            self.mv_drop = nn.Dropout(dropout)
            self.mv_proj = nn.Linear(n_views * d, d)
            with torch.no_grad():
                eye_d = torch.eye(d) / float(n_views)
                self.mv_proj.weight.copy_(torch.cat([eye_d] * n_views, dim=1))
                self.mv_proj.bias.zero_()
        self.final_norm: nn.LayerNorm | None = nn.LayerNorm(d) if self.use_final_norm else None
        self.rel_1hop_weights: nn.Parameter | None = None
        if self.use_rel_1hop:
            if self.num_relations < 1:
                raise ValueError(f"explicit_rel_1hop requires num_relations >= 1, got {self.num_relations}.")
            self.rel_1hop_weights = nn.Parameter(torch.zeros(2 * self.num_relations))
        self.rel_attn_norm: nn.LayerNorm | None = None
        self.rel_attn_q: nn.Linear | None = None
        self.rel_attn_k: nn.Linear | None = None
        self.rel_attn_v: nn.Linear | None = None
        self.rel_attn_out: nn.Linear | None = None
        self.rel_attn_drop: nn.Dropout | None = None
        self.rel_attn_token_emb: nn.Parameter | None = None
        self.rel_attn_dim: int = 0
        if self.use_rel_attn:
            if self.num_relations < 1:
                raise ValueError(f"explicit_rel_attn requires num_relations >= 1, got {self.num_relations}.")
            attn_dim = int(rel_attn_dim) if int(rel_attn_dim) > 0 else min(64, d)
            num_branches = 3 if self.use_two_branch else 2
            num_tokens = num_branches + 2 * self.num_relations
            self.rel_attn_dim = attn_dim
            self.rel_attn_norm = nn.LayerNorm(d)
            self.rel_attn_q = nn.Linear(d, attn_dim, bias=False)
            self.rel_attn_k = nn.Linear(d, attn_dim, bias=False)
            self.rel_attn_v = nn.Linear(d, attn_dim)
            self.rel_attn_out = nn.Linear(attn_dim, d)
            nn.init.normal_(self.rel_attn_out.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.rel_attn_out.bias)
            self.rel_attn_drop = nn.Dropout(dropout)
            self.rel_attn_token_emb = nn.Parameter(torch.zeros(num_tokens, attn_dim))
        self.record_activity = False                            # analysis hook (not used in training)
        self.last_activity: list[float] = []
        self.last_diag_stats: dict[str, float] = {}
        self.last_branch_gate: torch.Tensor | None = None
        self.last_ego_gate: torch.Tensor | None = None
        self.last_structural_gate: float | None = None
        self.last_readout_state: SheafReadoutState | None = None
        self._transport_norms: dict[int, float] = {}
        self._layer_diag: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 0.0)] * layers
        self._path_diag: list[tuple[float, float]] = [(0.0, 0.0)] * self.num_path_layers

    def scalar_parameters(self) -> list[nn.Parameter]:
        """Diffusion scalars `theta_alpha`, `theta_eta`, `theta_gamma` (10x LR, no weight decay).
        `layer_weights` is intentionally excluded so it receives base LR and weight decay (M2)."""
        scalars = [self.theta_alpha]
        for layer in self.layers:
            scalars.append(layer.theta_eta)
            if layer.theta_gamma is not None:
                scalars.append(layer.theta_gamma)
        if self.theta_alpha_path is not None and self.path_layers_list is not None:
            scalars.append(self.theta_alpha_path)
            for layer in self.path_layers_list:
                scalars.append(layer.theta_eta)
                if layer.theta_gamma is not None:
                    scalars.append(layer.theta_gamma)
        if self.path_node_type_logits is not None:
            scalars.append(self.path_node_type_logits)
        if self.rel_norm_logits is not None:
            scalars.append(self.rel_norm_logits)
        if self.free_beta:
            scalars.append(self.layer_weights)
            if self.path_layer_weights is not None:
                scalars.append(self.path_layer_weights)
        return scalars

    def layer_betas(self) -> torch.Tensor:
        """Signed per-channel depth weights `[L+1, d]`: `1/(L+1) + B`."""
        return (1.0 / float(self.num_layers + 1)) + self.layer_weights

    def path_layer_betas(self) -> torch.Tensor | None:
        if self.path_layer_weights is None:
            return None
        denom = float(self.num_path_layers if self.use_path_residual else (self.num_path_layers + 1))
        return (1.0 / denom) + self.path_layer_weights

    @staticmethod
    def _weight_matrix_stats(layers_list: nn.ModuleList, d: int) -> tuple[float, float]:
        """Mean `||W_l - I||_F / sqrt(d)` and mean `||W_l||_F` across layers."""
        eye: torch.Tensor | None = None
        devs: list[float] = []
        frobs: list[float] = []
        denom = math.sqrt(float(d))
        for layer in layers_list:
            mod = layer.weight
            if isinstance(mod, nn.Identity):
                devs.append(0.0)
                frobs.append(denom)
            elif isinstance(mod, ResidualLowRankLinear):
                delta = mod.up.weight @ mod.down.weight
                if eye is None:
                    eye = torch.eye(d, dtype=delta.dtype, device=delta.device)
                devs.append(float(delta.norm("fro") / denom))
                frobs.append(float((eye + delta).norm("fro")))
            elif isinstance(mod, nn.Linear):
                w = mod.weight
                if eye is None:
                    eye = torch.eye(d, dtype=w.dtype, device=w.device)
                devs.append(float((w - eye).norm("fro") / denom))
                frobs.append(float(w.norm("fro")))
        if not devs:
            return 0.0, 0.0
        return sum(devs) / len(devs), sum(frobs) / len(frobs)

    def learned_scalars(self) -> dict[str, object]:
        """alpha, eta_t, gamma_t, per-depth mean beta_t, and per-channel L1 gain `beta_abs_sum_mean`."""
        with torch.no_grad():
            betas = self.layer_betas()
            out: dict[str, object] = {
                "alpha": float(torch.sigmoid(self.theta_alpha)),
                "eta": [float(torch.sigmoid(l.theta_eta)) for l in self.layers],
                "gamma": [float(nn.functional.softplus(l.theta_gamma)) if l.theta_gamma is not None else 0.0
                          for l in self.layers],
                "beta": betas.mean(dim=-1).tolist(),
                "beta_abs_sum_mean": float(betas.abs().sum(dim=0).mean()),
            }
            if self.theta_alpha_path is not None and self.path_layers_list is not None:
                out["alpha_path"] = float(torch.sigmoid(self.theta_alpha_path))
                out["eta_path"] = [float(torch.sigmoid(l.theta_eta)) for l in self.path_layers_list]
            if self.rel_1hop_weights is not None:
                out["rel_1hop_weights"] = self.rel_1hop_weights.tolist()
            if self.rel_norm_logits is not None:
                out["rel_norm_weights"] = nn.functional.softplus(self.rel_norm_logits).tolist()
            return out

    # ---- shared restriction maps (M3) -------------------------------------------------------------
    def _angles(self, x_norm: torch.Tensor, edge_index: torch.Tensor, rel: torch.Tensor,
                self_inverse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """SO(2) angles `[E, K]` in [-pi, pi] for `map_type == 'ortho2'`."""
        u, v = edge_index[0], edge_index[1]
        both = self.edge_mlp(torch.cat([x_norm[u], x_norm[v], rel], dim=-1))
        half = both.size(-1) // 2
        th_src = math.pi * torch.tanh(both[:, :half].reshape(-1, self.k))
        th_tgt = math.pi * torch.tanh(both[:, half:].reshape(-1, self.k))
        if bool(self_inverse.any()):
            idx = self_inverse.nonzero(as_tuple=True)[0]
            swapped = self.edge_mlp(torch.cat([x_norm[v[idx]], x_norm[u[idx]], rel[idx]], dim=-1))
            th_tgt = th_tgt.index_copy(0, idx, math.pi * torch.tanh(swapped[:, :half].reshape(-1, self.k)))
        if self.use_fixed_lphp and self.k >= 1:
            th_src = th_src.clone()
            th_tgt = th_tgt.clone()
            th_src[:, 0] = 0.0
            th_tgt[:, 0] = 0.0
            if self.k >= 2:
                th_src[:, 1] = 0.0
                th_tgt[:, 1] = math.pi
        return th_src, th_tgt

    def maps(self, x_norm: torch.Tensor, edge_index: torch.Tensor, rel: torch.Tensor,
             self_inverse: torch.Tensor,
             edge_type: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """`F_src, F_tgt` of every fact, `[E, K, ds, ds]`."""
        if self.map_type == "ortho2":
            th_src, th_tgt = self._angles(x_norm, edge_index, rel, self_inverse)
            def to_mat(th: torch.Tensor) -> torch.Tensor:
                c, s = torch.cos(th), torch.sin(th)
                return torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2)
            return to_mat(th_src), to_mat(th_tgt)
        shape = (-1, self.k, self.ds, self.ds)
        eye = torch.eye(self.ds, dtype=x_norm.dtype, device=x_norm.device)

        def blocks(raw: torch.Tensor) -> torch.Tensor:
            return torch.tanh(1.0 * eye + raw.reshape(shape))

        if self.map_learner == "relation_only":
            assert self.rel_map_raw is not None
            if edge_type is None:
                raise ValueError("explicit_map_learner='relation_only' requires edge_type in forward().")
            both = self.rel_map_raw[edge_type]
            half = both.size(-1) // 2
            f_src, f_tgt = blocks(both[:, :half]), blocks(both[:, half:])
            if bool(self_inverse.any()):
                # Self-inverse relations share one symmetric diagonal map on both endpoints (orientation-invariant).
                f_tgt = torch.where(self_inverse.view(-1, 1, 1, 1), f_src, f_tgt)
        else:
            assert self.edge_mlp is not None
            u, v = edge_index[0], edge_index[1]
            both = self.edge_mlp(torch.cat([x_norm[u], x_norm[v], rel], dim=-1))
            half = both.size(-1) // 2
            f_src, f_tgt = blocks(both[:, :half]), blocks(both[:, half:])
            if bool(self_inverse.any()):
                idx = self_inverse.nonzero(as_tuple=True)[0]
                swapped = self.edge_mlp(torch.cat([x_norm[v[idx]], x_norm[u[idx]], rel[idx]], dim=-1))
                f_tgt = f_tgt.index_copy(0, idx, blocks(swapped[:, :half]))
        if self.use_fixed_lphp and self.k >= 1:
            eye_e = eye.expand(f_src.size(0), self.ds, self.ds)
            f_src = f_src.clone()
            f_tgt = f_tgt.clone()
            f_src[:, 0] = eye_e
            f_tgt[:, 0] = eye_e
            if self.k >= 2:
                f_src[:, 1] = eye_e
                f_tgt[:, 1] = -eye_e
        return f_src, f_tgt

    # ---- one layer's operator ---------------------------------------------------------------------
    def _build_path_terms_ortho2(self, th_src: torch.Tensor, th_tgt: torch.Tensor, groups, weights,
                                 degree_scalar: torch.Tensor, scale: torch.Tensor | float,
                                 node_type: torch.Tensor | None = None):
        """Angle-only SO(2) path transport: R(theta_1)^T R(theta_2) = R(theta_2 - theta_1) and R^T R = I_2."""
        k = self.k
        type_w = (nn.functional.softplus(self.path_node_type_logits)
                  if self.path_node_type_logits is not None else None)
        paths = []
        for group, w in zip(groups, weights):
            nodes, edges, sign = group.face_node_index, group.face_edge_index, group.face_edge_sign
            w_k = w.unsqueeze(-1).expand(-1, k) if w.ndim == 1 else w  # [P, K]
            forward = (sign > 0).unsqueeze(-1)                         # [P, L, 1]
            a, b = th_src[edges], th_tgt[edges]                        # [P, L, K]
            near, far = torch.where(forward, a, b), torch.where(forward, b, a)
            step_th = far - near                                       # [P, L, K]
            if self.path_mode == "holonomy":
                t_end_th = step_th.sum(dim=1)                          # [P, K]
                v0, vL = nodes[:, 0], nodes[:, -1]
                paths.append(((v0, vL), (torch.cos(t_end_th), torch.sin(t_end_th)), w_k, None, None))
                sc_w = scale * w_k
                degree_scalar.index_add_(0, v0, sc_w)
                degree_scalar.index_add_(0, vL, sc_w)
                continue
            zero_th = step_th.new_zeros((nodes.size(0), 1, k))
            t_th = torch.cat([zero_th, torch.cumsum(step_th, dim=1)], dim=1)  # [P, L+1, K]
            c_t, s_t = torch.cos(t_th), torch.sin(t_th)
            alpha_v = None
            alpha_share = None
            if type_w is not None:
                if node_type is None:
                    raise ValueError("explicit_path_mode 'type_weighted' requires node_type.")
                alpha_v = type_w[node_type[nodes]]                     # [P, L+1]
                alpha_share = alpha_v / alpha_v.sum(dim=1, keepdim=True).clamp_min(1e-6)
                diag_mult = (alpha_v * (1.0 - alpha_share) if self.aug_degree else alpha_v).unsqueeze(-1)
            else:
                diag_mult = 1.0 - (1.0 / float(nodes.size(1))) if self.aug_degree else 1.0
            paths.append((nodes, (c_t, s_t), w_k, alpha_v, alpha_share))
            with torch.no_grad():
                self._transport_norms[int(edges.size(1))] = float(
                    torch.sqrt(c_t[:, -1].pow(2) + s_t[:, -1].pow(2)).mean()
                )
            wt = (scale * diag_mult) * w_k.unsqueeze(1).expand(-1, nodes.size(1), -1)  # [P, L+1, K]
            degree_scalar.index_add_(0, nodes.reshape(-1), wt.flatten(0, 1))
        return paths

    def _build_path_terms(self, f_src: torch.Tensor, f_tgt: torch.Tensor, groups, weights,
                          degree: torch.Tensor, scale: torch.Tensor | float,
                          node_type: torch.Tensor | None = None):
        k, ds = self.k, self.ds
        eye = torch.eye(ds, dtype=f_src.dtype, device=f_src.device)
        type_w = (nn.functional.softplus(self.path_node_type_logits)
                  if self.path_node_type_logits is not None else None)
        paths = []
        for group, w in zip(groups, weights):
            nodes, edges, sign = group.face_node_index, group.face_edge_index, group.face_edge_sign
            w_k = w.unsqueeze(-1).expand(-1, k) if w.ndim == 1 else w  # [P, K]
            transport = [eye.expand(nodes.size(0), k, ds, ds)]
            for j in range(edges.size(1)):
                forward = (sign[:, j] > 0).view(-1, 1, 1, 1)
                a, b = f_src[edges[:, j]], f_tgt[edges[:, j]]
                near, far = torch.where(forward, a, b), torch.where(forward, b, a)
                step = near.transpose(-1, -2) @ far                    # M_j = F_near^T F_far
                if self.map_type == "ortho2":
                    q = step                                           # exact SO(2) rotation, ||q||_2 = 1
                elif ds == 1:
                    if self.path_transport == "unit":
                        q = step / torch.sqrt(step * step + 1e-2)
                    else:
                        q = torch.tanh(2.0 * step)                     # signed step in (-1, 1)
                else:
                    norm = step.flatten(-2).norm(dim=-1)[..., None, None]
                    q = step / (norm / math.sqrt(2.0) + _EPS)          # Frobenius scale O(1)
                transport.append(transport[-1] @ q)
            if self.path_mode == "holonomy":
                t_end = transport[-1]                                  # [P, K, ds, ds]
                v0, vL = nodes[:, 0], nodes[:, -1]
                paths.append(((v0, vL), t_end, w_k, None, None))
                w_mat = w_k.view(-1, k, 1, 1)
                degree.index_add_(0, v0, scale * w_mat * eye)
                degree.index_add_(0, vL, scale * w_mat * _gram(t_end))
                continue
            t = torch.stack(transport, dim=1)                          # [P, L+1, K, ds, ds]
            alpha_v = None
            alpha_share = None
            if type_w is not None:
                if node_type is None:
                    raise ValueError("explicit_path_mode 'type_weighted' requires node_type.")
                alpha_v = type_w[node_type[nodes]]                     # [P, L+1]
                alpha_share = alpha_v / alpha_v.sum(dim=1, keepdim=True).clamp_min(1e-6)
                diag_mult = (alpha_v * (1.0 - alpha_share) if self.aug_degree else alpha_v).reshape(-1, 1, 1, 1)
            else:
                diag_mult = 1.0 - (1.0 / float(nodes.size(1))) if self.aug_degree else 1.0
            paths.append((nodes, t, w_k, alpha_v, alpha_share))
            with torch.no_grad():
                t_last = t[:, -1]
                if ds == 1:
                    tn = float(t_last.abs().mean())
                else:
                    tn = float((t_last.flatten(-2).norm(dim=-1) / math.sqrt(float(ds))).mean())
                self._transport_norms[int(edges.size(1))] = tn
            wt = (w_k.view(-1, 1, k, 1, 1) * _gram(t)).flatten(0, 1)   # [P*(L+1), K, ds, ds]
            degree.index_add_(0, nodes.reshape(-1), scale * diag_mult * wt)
        return paths

    def _inv_sqrt_degree(self, degree: torch.Tensor) -> torch.Tensor:
        ds = self.ds
        if self.map_type == "ortho2":
            # Scalar degree [N, K] (when fast path) or [N, K, 2, 2] (when called from matrix path in tests).
            diag_val = degree if degree.ndim == 2 else degree[..., 0, 0]
            if self.aug_degree:
                inv_s = (diag_val + 1.0).clamp_min(1.0).rsqrt()
            else:
                inv_s = (diag_val + _EPS).clamp_min(_EPS).rsqrt()
            if degree.ndim == 2:
                return inv_s
            return inv_s[..., None, None] * torch.eye(ds, dtype=degree.dtype, device=degree.device)
        eye = torch.eye(ds, dtype=degree.dtype, device=degree.device)
        if self.aug_degree:
            degree = degree + eye
            return degree.clamp_min(1.0).rsqrt() if ds == 1 else inverse_sqrt_spd2(degree, eps=1.0)
        degree = degree + _EPS * eye
        return degree.clamp_min(_EPS).rsqrt() if ds == 1 else inverse_sqrt_spd2(degree)

    def _operator(self, layer: ExplicitLayer, x_norm, edge_index, rel, self_inverse, groups, weights,
                  num_nodes, node_type: torch.Tensor | None = None,
                  static_maps: tuple[torch.Tensor, torch.Tensor] | None = None,
                  edge_type: torch.Tensor | None = None):
        """`(F_src, F_tgt, path terms, gamma, D^{-1/2})` of one layer from `LN_t(X^t)`."""
        gamma = nn.functional.softplus(layer.theta_gamma) if layer.theta_gamma is not None else x_norm.new_ones(())
        u, v = edge_index[0], edge_index[1]
        k, ds = self.k, self.ds
        if self.map_type == "ortho2":
            th_src, th_tgt = static_maps if static_maps is not None else self._angles(x_norm, edge_index, rel, self_inverse)
            c_src, s_src = torch.cos(th_src), torch.sin(th_src)
            c_tgt, s_tgt = torch.cos(th_tgt), torch.sin(th_tgt)
            if self.record_activity:
                self.last_activity.append(float(
                    ((c_src - 1.0).abs().mean() + s_src.abs().mean()
                     + (c_tgt - 1.0).abs().mean() + s_tgt.abs().mean()) / 4.0
                ))
            degree_sc = x_norm.new_zeros((num_nodes, k))
            ones = x_norm.new_ones((u.size(0), k))
            degree_sc.index_add_(0, u, ones)
            degree_sc.index_add_(0, v, ones)
            paths = self._build_path_terms_ortho2(th_src, th_tgt, groups, weights, degree_sc, gamma, node_type=node_type)
            return (c_src, s_src), (c_tgt, s_tgt), paths, gamma, self._inv_sqrt_degree(degree_sc)
        f_src, f_tgt = static_maps if static_maps is not None else self.maps(x_norm, edge_index, rel, self_inverse, edge_type=edge_type)
        if self.record_activity:  # read-only: mean |F - I| over facts, channels and both sides
            eye = torch.eye(self.ds, dtype=x_norm.dtype, device=x_norm.device)
            self.last_activity.append(float(((f_src - eye).abs().mean() + (f_tgt - eye).abs().mean()) / 2))
        degree = x_norm.new_zeros((num_nodes, k, ds, ds))
        degree.index_add_(0, u, _gram(f_src))
        degree.index_add_(0, v, _gram(f_tgt))
        paths = self._build_path_terms(f_src, f_tgt, groups, weights, degree, gamma, node_type=node_type)
        return f_src, f_tgt, paths, gamma, self._inv_sqrt_degree(degree)

    def _operator_path(self, x_norm, edge_index, rel, self_inverse, groups, weights, num_nodes,
                       node_type: torch.Tensor | None = None,
                       static_maps: tuple[torch.Tensor, torch.Tensor] | None = None,
                       edge_type: torch.Tensor | None = None):
        """Pure 2-cell path operator normalized by `D_path^{-1/2}` (decoupled 2-branch mode)."""
        if self.map_type == "ortho2":
            th_src, th_tgt = static_maps if static_maps is not None else self._angles(x_norm, edge_index, rel, self_inverse)
            degree_sc = x_norm.new_zeros((num_nodes, self.k))
            paths = self._build_path_terms_ortho2(th_src, th_tgt, groups, weights, degree_sc, 1.0, node_type=node_type)
            return paths, self._inv_sqrt_degree(degree_sc)
        f_src, f_tgt = static_maps if static_maps is not None else self.maps(x_norm, edge_index, rel, self_inverse, edge_type=edge_type)
        degree = x_norm.new_zeros((num_nodes, self.k, self.ds, self.ds))
        paths = self._build_path_terms(f_src, f_tgt, groups, weights, degree, 1.0, node_type=node_type)
        return paths, self._inv_sqrt_degree(degree)

    def _accumulate_path_energy(self, paths, xt: torch.Tensor, scale: torch.Tensor | float = 1.0) -> torch.Tensor:
        path_out = torch.zeros_like(xt)
        is_ortho2 = (self.map_type == "ortho2")
        for nodes, t, w_k, alpha_v, alpha_share in paths:
            if self.path_mode == "holonomy":
                v0, vL = nodes
                diff = xt[v0] - (_rot2(t[0], t[1], xt[vL]) if is_ortho2 else _mv(t, xt[vL]))
                w_sc = scale * w_k.unsqueeze(-1)
                path_out.index_add_(0, v0, w_sc * diff)
                path_out.index_add_(0, vL, -w_sc * (_rot2_t(t[0], t[1], diff) if is_ortho2 else _mtv(t, diff)))
            else:
                tx = _rot2(t[0], t[1], xt[nodes]) if is_ortho2 else _mv(t, xt[nodes])  # [P, L+1, K, ds]
                if alpha_share is not None and alpha_v is not None:
                    z = (alpha_share[:, :, None, None] * tx).sum(dim=1, keepdim=True)
                    mult = w_k.view(-1, 1, self.k, 1) * alpha_v[:, :, None, None]
                else:
                    z = tx.mean(dim=1, keepdim=True)
                    mult = w_k.view(-1, 1, self.k, 1)
                rem = tx - z
                rot_rem = _rot2_t(t[0], t[1], rem) if is_ortho2 else _mtv(t, rem)
                contrib = mult * rot_rem
                path_out.index_add_(0, nodes.reshape(-1), scale * contrib.flatten(0, 1))
        return path_out

    def _delta_path_hat(self, op_path, x: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """`D_path^{-1/2} L_path D_path^{-1/2} x` for pure 2-cell path diffusion."""
        paths, inv_sqrt = op_path
        xt = self._apply_inv_sqrt(inv_sqrt, x)
        path_out = self._accumulate_path_energy(paths, xt, 1.0)
        return self._apply_inv_sqrt(inv_sqrt, path_out)

    @staticmethod
    def _apply_inv_sqrt(inv_sqrt: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if inv_sqrt.ndim == 2:
            return inv_sqrt.unsqueeze(-1) * x
        return _mv(inv_sqrt, x)

    def _operator_rel_norm(self, layer: ExplicitLayer, x_norm, edge_index, edge_type, rel, self_inverse,
                           groups, weights, num_nodes, node_type: torch.Tensor | None = None,
                           static_maps: tuple[torch.Tensor, torch.Tensor] | None = None):
        """Relation-normalized symmetric PSD sheaf operator:
        `M^{-1/2} (sum_r w_r D_r^{-1/2} Delta_r D_r^{-1/2}) M^{-1/2}`, spectrum in [0, 2]."""
        assert self.rel_norm_logits is not None
        if edge_type is None:
            raise ValueError("explicit_rel_norm requires edge_type in forward().")
        gamma = nn.functional.softplus(layer.theta_gamma) if layer.theta_gamma is not None else x_norm.new_ones(())
        u, v = edge_index[0], edge_index[1]
        k, ds = self.k, self.ds
        w_rel = nn.functional.softplus(self.rel_norm_logits)
        is_ortho2 = (self.map_type == "ortho2")
        if is_ortho2:
            th_src, th_tgt = static_maps if static_maps is not None else self._angles(x_norm, edge_index, rel, self_inverse)
            c_src, s_src = torch.cos(th_src), torch.sin(th_src)
            c_tgt, s_tgt = torch.cos(th_tgt), torch.sin(th_tgt)
            if self.record_activity:
                self.last_activity.append(float(
                    ((c_src - 1.0).abs().mean() + s_src.abs().mean()
                     + (c_tgt - 1.0).abs().mean() + s_tgt.abs().mean()) / 4.0
                ))
        else:
            f_src, f_tgt = static_maps if static_maps is not None else self.maps(x_norm, edge_index, rel, self_inverse, edge_type=edge_type)
            if self.record_activity:
                eye = torch.eye(self.ds, dtype=x_norm.dtype, device=x_norm.device)
                self.last_activity.append(float(((f_src - eye).abs().mean() + (f_tgt - eye).abs().mean()) / 2))
        rel_terms = []
        is_channel_rel = (self.rel_norm_mode == "channel")
        mass = x_norm.new_zeros((num_nodes, k)) if is_channel_rel else x_norm.new_zeros((num_nodes, 1))
        for r in range(self.num_relations):
            mask = edge_type == r
            if not bool(mask.any()):
                continue
            ur, vr = u[mask], v[mask]
            active = torch.zeros(num_nodes, dtype=torch.bool, device=x_norm.device)
            active[ur] = True
            active[vr] = True
            wr = w_rel[r]
            if is_channel_rel:
                mass = mass + active.to(x_norm.dtype).unsqueeze(-1) * wr.unsqueeze(0)
            else:
                mass = mass + active.to(x_norm.dtype).unsqueeze(-1) * wr
            if is_ortho2:
                deg_r = x_norm.new_zeros((num_nodes, k))
                ones = x_norm.new_ones((ur.size(0), k))
                deg_r.index_add_(0, ur, ones)
                deg_r.index_add_(0, vr, ones)
                inv_r = self._inv_sqrt_degree(deg_r)
                rel_terms.append((ur, vr, (c_src[mask], s_src[mask]), (c_tgt[mask], s_tgt[mask]), inv_r, wr))
            else:
                fs_r, ft_r = f_src[mask], f_tgt[mask]
                deg_r = x_norm.new_zeros((num_nodes, k, ds, ds))
                deg_r.index_add_(0, ur, _gram(fs_r))
                deg_r.index_add_(0, vr, _gram(ft_r))
                inv_r = self._inv_sqrt_degree(deg_r)
                rel_terms.append((ur, vr, fs_r, ft_r, inv_r, wr))
        inv_sqrt_m = mass.clamp_min(_EPS).rsqrt()
        paths = []
        inv_sqrt_path = None
        if groups:
            if is_ortho2:
                deg_p = x_norm.new_zeros((num_nodes, k))
                paths = self._build_path_terms_ortho2(th_src, th_tgt, groups, weights, deg_p, 1.0, node_type=node_type)
                inv_sqrt_path = self._inv_sqrt_degree(deg_p)
            else:
                deg_p = x_norm.new_zeros((num_nodes, k, ds, ds))
                paths = self._build_path_terms(f_src, f_tgt, groups, weights, deg_p, 1.0, node_type=node_type)
                inv_sqrt_path = self._inv_sqrt_degree(deg_p)
        return ("rel_norm", rel_terms, inv_sqrt_m, paths, inv_sqrt_path, gamma)

    def _delta_hat_parts(self, op, edge_index, x: torch.Tensor,
                         num_nodes: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`D^{-1/2} (Delta_edge + gamma L_path) D^{-1/2} x` plus separate normalized edge/path
        terms for diagnostics, x `[N, K, ds]`."""
        if isinstance(op[0], str) and op[0] == "rel_norm":
            _, rel_terms, inv_sqrt_m, paths, inv_sqrt_path, gamma = op
            xm = inv_sqrt_m.unsqueeze(-1) * x
            edge_sum = torch.zeros_like(x)
            is_ortho2 = (self.map_type == "ortho2")
            for ur, vr, fs_r, ft_r, inv_r, wr in rel_terms:
                xt = self._apply_inv_sqrt(inv_r, xm)
                out_r = torch.zeros_like(xt)
                if is_ortho2:
                    diff = _rot2(fs_r[0], fs_r[1], xt[ur]) - _rot2(ft_r[0], ft_r[1], xt[vr])
                    out_r.index_add_(0, ur, _rot2_t(fs_r[0], fs_r[1], diff))
                    out_r.index_add_(0, vr, -_rot2_t(ft_r[0], ft_r[1], diff))
                else:
                    diff = _mv(fs_r, xt[ur]) - _mv(ft_r, xt[vr])
                    out_r.index_add_(0, ur, _mtv(fs_r, diff))
                    out_r.index_add_(0, vr, -_mtv(ft_r, diff))
                wr_b = wr.view(1, -1, 1) if wr.ndim == 1 else wr
                edge_sum = edge_sum + wr_b * self._apply_inv_sqrt(inv_r, out_r)
            edge_normed = inv_sqrt_m.unsqueeze(-1) * edge_sum
            if paths and inv_sqrt_path is not None:
                xt_p = self._apply_inv_sqrt(inv_sqrt_path, x)
                p_out = self._accumulate_path_energy(paths, xt_p, gamma)
                path_normed = self._apply_inv_sqrt(inv_sqrt_path, p_out)
                return edge_normed + path_normed, edge_normed.detach(), path_normed.detach()
            return edge_normed, edge_normed.detach(), torch.zeros_like(edge_normed)
        f_src, f_tgt, paths, gamma, inv_sqrt = op
        xt = self._apply_inv_sqrt(inv_sqrt, x)
        u, v = edge_index[0], edge_index[1]
        edge_out = torch.zeros_like(xt)
        if self.map_type == "ortho2":
            diff = _rot2(f_src[0], f_src[1], xt[u]) - _rot2(f_tgt[0], f_tgt[1], xt[v])
            edge_out.index_add_(0, u, _rot2_t(f_src[0], f_src[1], diff))
            edge_out.index_add_(0, v, -_rot2_t(f_tgt[0], f_tgt[1], diff))
        else:
            diff = _mv(f_src, xt[u]) - _mv(f_tgt, xt[v])
            edge_out.index_add_(0, u, _mtv(f_src, diff))
            edge_out.index_add_(0, v, -_mtv(f_tgt, diff))
        if paths:
            path_out = self._accumulate_path_energy(paths, xt, gamma)
            total = self._apply_inv_sqrt(inv_sqrt, edge_out + path_out)
            with torch.no_grad():
                edge_normed = self._apply_inv_sqrt(inv_sqrt, edge_out)
                path_normed = self._apply_inv_sqrt(inv_sqrt, path_out)
            return total, edge_normed, path_normed
        total = self._apply_inv_sqrt(inv_sqrt, edge_out)
        return total, total.detach(), torch.zeros_like(total)

    def _delta_hat(self, op, edge_index, x: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """`D^{-1/2} (Delta_edge + gamma L_path) D^{-1/2} x`, x `[N, K, ds]`."""
        total, _, _ = self._delta_hat_parts(op, edge_index, x, num_nodes)
        return total

    def _layer(self, index: int, x: torch.Tensor, h0, edge_index, rel, self_inverse, groups, weights,
               num_nodes: int, alpha: torch.Tensor, node_type: torch.Tensor | None = None,
               static_f_src: torch.Tensor | None = None,
               static_f_tgt: torch.Tensor | None = None,
               edge_type: torch.Tensor | None = None) -> torch.Tensor:
        # M1: Pre-Norm maps from LN_t(X^t); raw X^t through W_t and signed linear residual (no GELU).
        layer = self.layers[index]
        static_maps = None if static_f_src is None else (static_f_src, static_f_tgt)
        if self.use_rel_norm:
            op = self._operator_rel_norm(layer, layer.norm(x), edge_index, edge_type, rel, self_inverse,
                                         groups, weights, num_nodes, node_type=node_type, static_maps=static_maps)
        else:
            op = self._operator(layer, layer.norm(x), edge_index, rel, self_inverse, groups, weights,
                                num_nodes, node_type=node_type, static_maps=static_maps, edge_type=edge_type)
        xw = layer.weight(x).reshape(num_nodes, self.k, self.ds)
        delta, edge_normed, path_normed = self._delta_hat_parts(op, edge_index, xw, num_nodes)
        delta_flat = delta.reshape(num_nodes, self.d)
        eta = torch.sigmoid(layer.theta_eta)
        eff_delta = eta * layer.dropout(delta_flat)
        out = (1.0 - alpha) * x + alpha * h0 - eff_delta
        with torch.no_grad():
            e_rms = float(edge_normed.pow(2).mean().sqrt())
            p_rms = float(path_normed.pow(2).mean().sqrt())
            s_rms = float(out.pow(2).mean().sqrt())
            eff_e_rms = float(eff_delta.pow(2).mean().sqrt())
            self._layer_diag[index] = (e_rms, p_rms, s_rms, eff_e_rms)
        return out

    def _rel_1hop_term(self, h0: torch.Tensor, edge_index: torch.Tensor,
                       edge_type: torch.Tensor, self_inverse: torch.Tensor,
                       num_nodes: int) -> torch.Tensor:
        """Relation-wise 1-hop neighbor average of `h0`.
        Self-inverse relations pool both endpoints symmetrically (invariant to edge orientation)
        under `rel_1hop_weights[r]`; directed relations keep separate forward/backward weights."""
        assert self.rel_1hop_weights is not None
        out = torch.zeros_like(h0)
        u, v = edge_index[0], edge_index[1]
        for r in range(self.num_relations):
            mask = edge_type == r
            if not bool(mask.any()):
                continue
            ur, vr = u[mask], v[mask]
            ones = torch.ones(ur.size(0), dtype=h0.dtype, device=h0.device)
            if bool(self_inverse[mask].any()):
                deg = torch.zeros(num_nodes, dtype=h0.dtype, device=h0.device)
                agg = torch.zeros_like(h0)
                deg.index_add_(0, ur, ones)
                deg.index_add_(0, vr, ones)
                agg.index_add_(0, ur, h0[vr])
                agg.index_add_(0, vr, h0[ur])
                out = out + self.rel_1hop_weights[r] * (agg / deg.clamp_min(1.0).unsqueeze(-1))
            else:
                deg_u = torch.zeros(num_nodes, dtype=h0.dtype, device=h0.device)
                deg_u.index_add_(0, ur, ones)
                agg_u = torch.zeros_like(h0)
                agg_u.index_add_(0, ur, h0[vr])
                out = out + self.rel_1hop_weights[r] * (agg_u / deg_u.clamp_min(1.0).unsqueeze(-1))
                deg_v = torch.zeros(num_nodes, dtype=h0.dtype, device=h0.device)
                deg_v.index_add_(0, vr, ones)
                agg_v = torch.zeros_like(h0)
                agg_v.index_add_(0, vr, h0[ur])
                out = out + self.rel_1hop_weights[self.num_relations + r] * (agg_v / deg_v.clamp_min(1.0).unsqueeze(-1))
        return out

    def _path_layer(self, index: int, y: torch.Tensor, h0: torch.Tensor, edge_index: torch.Tensor,
                    rel: torch.Tensor, self_inverse: torch.Tensor, groups, weights,
                    num_nodes: int, alpha_path: torch.Tensor, node_type: torch.Tensor | None = None,
                    static_f_src: torch.Tensor | None = None,
                    static_f_tgt: torch.Tensor | None = None,
                    edge_type: torch.Tensor | None = None) -> torch.Tensor:
        assert self.path_layers_list is not None
        layer = self.path_layers_list[index]
        static_maps = None if static_f_src is None else (static_f_src, static_f_tgt)
        op_path = self._operator_path(layer.norm(y), edge_index, rel, self_inverse, groups, weights,
                                      num_nodes, node_type=node_type, static_maps=static_maps, edge_type=edge_type)
        yw = layer.weight(y).reshape(num_nodes, self.k, self.ds)
        delta_path = self._delta_path_hat(op_path, yw, num_nodes)
        delta_flat = delta_path.reshape(num_nodes, self.d)
        eta = torch.sigmoid(layer.theta_eta)
        eff_delta = eta * layer.dropout(delta_flat)
        out = (1.0 - alpha_path) * y + alpha_path * h0 - eff_delta
        with torch.no_grad():
            self._path_diag[index] = (
                float(delta_path.pow(2).mean().sqrt()),
                float(eff_delta.pow(2).mean().sqrt()),
            )
        return out

    def _rel_1hop_tokens(self, h0: torch.Tensor, edge_index: torch.Tensor,
                         edge_type: torch.Tensor, self_inverse: torch.Tensor,
                         num_nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Directed per-relation 1-hop neighbor averages `[N, 2R, d]` and presence mask `[N, 2R]`.
        Self-inverse relations pool both endpoints symmetrically into slot `r`, masking slot `R + r`."""
        u, v = edge_index[0], edge_index[1]
        num_slots = 2 * self.num_relations
        tokens = h0.new_zeros((num_nodes, num_slots, self.d))
        present = torch.zeros((num_nodes, num_slots), dtype=torch.bool, device=h0.device)
        for r in range(self.num_relations):
            mask = edge_type == r
            if not bool(mask.any()):
                continue
            ur, vr = u[mask], v[mask]
            ones = h0.new_ones((ur.size(0),))
            if bool(self_inverse[mask].any()):
                deg = h0.new_zeros((num_nodes,))
                agg = h0.new_zeros((num_nodes, self.d))
                deg.index_add_(0, ur, ones)
                deg.index_add_(0, vr, ones)
                agg.index_add_(0, ur, h0[vr])
                agg.index_add_(0, vr, h0[ur])
                present[:, r] = deg > 0
                tokens[:, r] = agg / deg.clamp_min(1.0).unsqueeze(-1)
            else:
                deg_u = h0.new_zeros((num_nodes,))
                agg_u = h0.new_zeros((num_nodes, self.d))
                deg_u.index_add_(0, ur, ones)
                agg_u.index_add_(0, ur, h0[vr])
                present[:, r] = deg_u > 0
                tokens[:, r] = agg_u / deg_u.clamp_min(1.0).unsqueeze(-1)
                deg_v = h0.new_zeros((num_nodes,))
                agg_v = h0.new_zeros((num_nodes, self.d))
                deg_v.index_add_(0, vr, ones)
                agg_v.index_add_(0, vr, h0[ur])
                present[:, self.num_relations + r] = deg_v > 0
                tokens[:, self.num_relations + r] = agg_v / deg_v.clamp_min(1.0).unsqueeze(-1)
        return tokens, present

    def _apply_rel_attn(self, z_base: torch.Tensor, branch_tokens: list[tuple[torch.Tensor, bool]],
                        h0: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor,
                        self_inverse: torch.Tensor, num_nodes: int
                        ) -> tuple[torch.Tensor, float, float]:
        assert (self.rel_attn_norm is not None and self.rel_attn_q is not None
                and self.rel_attn_k is not None and self.rel_attn_v is not None
                and self.rel_attn_out is not None and self.rel_attn_drop is not None
                and self.rel_attn_token_emb is not None)
        rel_tokens, rel_present = self._rel_1hop_tokens(h0, edge_index, edge_type, self_inverse, num_nodes)
        b_tensors = torch.stack([t for t, _ in branch_tokens], dim=1)
        b_present = torch.stack([
            torch.full((num_nodes,), flag, dtype=torch.bool, device=h0.device)
            for _, flag in branch_tokens
        ], dim=1)
        all_tokens = torch.cat([b_tensors, rel_tokens], dim=1)        # [N, S, d]
        present = torch.cat([b_present, rel_present], dim=1)           # [N, S]
        t_norm = self.rel_attn_norm(all_tokens)
        q = self.rel_attn_q(self.rel_attn_norm(z_base))                # [N, A]
        k = self.rel_attn_k(t_norm) + self.rel_attn_token_emb.unsqueeze(0)
        scores = (q.unsqueeze(1) * k).sum(dim=-1) / math.sqrt(float(self.rel_attn_dim))
        scores = scores.masked_fill(~present, -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = (attn.unsqueeze(-1) * self.rel_attn_v(t_norm)).sum(dim=1)
        delta = self.rel_attn_out(ctx)
        z = z_base + self.rel_attn_drop(delta)
        with torch.no_grad():
            ctx_rms = float(delta.pow(2).mean().sqrt())
            onehop_mass = float(attn[:, len(branch_tokens):].sum(dim=-1).mean())
        return z, ctx_rms, onehop_mass

    def _edge_and_path_energies(
        self,
        h_ref: torch.Tensor,
        edge_index: torch.Tensor,
        rel: torch.Tensor,
        self_inverse: torch.Tensor,
        groups,
        weights,
        num_nodes: int,
        edge_type: torch.Tensor | None,
        node_type: torch.Tensor | None,
        static_f_src: torch.Tensor | None,
        static_f_tgt: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact per-node, per-block 1-cell coboundary energy and WISP 2-cell face disagreement
        energy `[N, K]`, using v7.2's exact restriction maps and WISP path transport."""
        k, ds = self.k, self.ds
        x = h_ref.view(num_nodes, k, ds)
        is_ortho2 = self.map_type == "ortho2"
        if static_f_src is not None and static_f_tgt is not None:
            f_src, f_tgt = static_f_src, static_f_tgt
        else:
            x_norm = self.layers[-1].norm(h_ref)
            if is_ortho2:
                f_src, f_tgt = self._angles(x_norm, edge_index, rel, self_inverse)
            else:
                f_src, f_tgt = self.maps(x_norm, edge_index, rel, self_inverse, edge_type=edge_type)

        # 1-cell coboundary energy: mean ||F_src x_u - F_tgt x_v||_2^2 per incident edge.
        e_edge = h_ref.new_zeros((num_nodes, k))
        if edge_index.size(1) > 0:
            u, v = edge_index[0], edge_index[1]
            if is_ortho2:
                diff = (
                    _rot2(torch.cos(f_src), torch.sin(f_src), x[u])
                    - _rot2(torch.cos(f_tgt), torch.sin(f_tgt), x[v])
                )
            else:
                diff = _mv(f_src, x[u]) - _mv(f_tgt, x[v])
            e_sq = diff.square().sum(dim=-1)  # [E, K]
            deg_e = h_ref.new_zeros((num_nodes,))
            ones = h_ref.new_ones((edge_index.size(1),))
            e_edge.index_add_(0, u, e_sq)
            e_edge.index_add_(0, v, e_sq)
            deg_e.index_add_(0, u, ones)
            deg_e.index_add_(0, v, ones)
            e_edge = e_edge / deg_e.clamp(min=1.0).unsqueeze(-1)

        # WISP 2-cell face disagreement energy weighted by learned path weights w_{f,k}.
        e_path = h_ref.new_zeros((num_nodes, k))
        if groups:
            if is_ortho2:
                deg_p = h_ref.new_zeros((num_nodes, k))
                paths = self._build_path_terms_ortho2(
                    f_src, f_tgt, groups, weights, deg_p, 1.0, node_type=node_type
                )
            else:
                deg_p = h_ref.new_zeros((num_nodes, k, ds, ds))
                paths = self._build_path_terms(
                    f_src, f_tgt, groups, weights, deg_p, 1.0, node_type=node_type
                )
            w_sum = h_ref.new_zeros((num_nodes, k))
            for nodes, t, w_k, alpha_v, alpha_share in paths:
                if self.path_mode == "holonomy":
                    v0, vL = nodes
                    diff = x[v0] - (_rot2(t[0], t[1], x[vL]) if is_ortho2 else _mv(t, x[vL]))
                    e_sq = w_k * diff.square().sum(dim=-1)
                    e_path.index_add_(0, v0, e_sq)
                    e_path.index_add_(0, vL, e_sq)
                    w_sum.index_add_(0, v0, w_k)
                    w_sum.index_add_(0, vL, w_k)
                else:
                    tx = _rot2(t[0], t[1], x[nodes]) if is_ortho2 else _mv(t, x[nodes])  # [P, L+1, K, ds]
                    if alpha_share is not None and alpha_v is not None:
                        z_bar = (alpha_share[:, :, None, None] * tx).sum(dim=1, keepdim=True)
                        mult = w_k.unsqueeze(1) * alpha_v.unsqueeze(-1)
                    else:
                        z_bar = tx.mean(dim=1, keepdim=True)
                        mult = w_k.unsqueeze(1).expand(-1, nodes.size(1), -1)
                    e_sq = mult * (tx - z_bar).square().sum(dim=-1)  # [P, L+1, K]
                    flat_n = nodes.reshape(-1)
                    e_path.index_add_(0, flat_n, e_sq.reshape(-1, k))
                    w_sum.index_add_(0, flat_n, mult.reshape(-1, k))
            e_path = e_path / w_sum.clamp(min=1e-6)
        return e_edge, e_path

    def forward(self, h0: torch.Tensor, edge_index: torch.Tensor, rel: torch.Tensor,
                self_inverse: torch.Tensor, groups, weights, num_nodes: int,
                edge_type: torch.Tensor | None = None,
                node_type: torch.Tensor | None = None,
                capture_readout_state: bool = False) -> torch.Tensor:
        alpha = h0.new_zeros(()) if self.disable_anchor else torch.sigmoid(self.theta_alpha)
        self.last_branch_gate = None
        self.last_ego_gate = None
        self.last_structural_gate = None
        self._transport_norms = {}
        edge_groups = () if self.use_two_branch else tuple(groups)
        edge_weights = () if self.use_two_branch else tuple(weights)
        static_f_src: torch.Tensor | None = None
        static_f_tgt: torch.Tensor | None = None
        if self.use_static_maps or self.map_learner == "relation_only":
            if self.map_type == "ortho2":
                static_f_src, static_f_tgt = self._angles(self.layers[0].norm(h0), edge_index, rel, self_inverse)
            else:
                static_f_src, static_f_tgt = self.maps(
                    self.layers[0].norm(h0), edge_index, rel, self_inverse, edge_type=edge_type
                )
        states = [h0]
        x = h0
        for index in range(self.num_layers):
            args = (index, x, h0, edge_index, rel, self_inverse, edge_groups, edge_weights,
                    num_nodes, alpha, node_type, static_f_src, static_f_tgt, edge_type)
            if self.checkpointing and torch.is_grad_enabled():
                x = checkpoint(self._layer, *args, use_reentrant=False)
            else:
                x = self._layer(*args)
            states.append(x)
        # M2: channel-wise signed depth readout.
        betas = self.layer_betas()                                      # [L+1, d]
        z_edge = sum(betas[t] * s for t, s in enumerate(states))
        z = z_edge
        z_path: torch.Tensor | None = None
        r_p: torch.Tensor | None = None
        r_p_norm: torch.Tensor | None = None
        eff_r_p: torch.Tensor | None = None
        has_paths = bool(groups)
        two_branch_path_w_mean: float | None = None
        two_branch_edge_w_mean: float | None = None
        two_branch_ego_w_mean: float | None = None
        if self.use_two_branch:
            assert self.path_layers_list is not None and self.theta_alpha_path is not None
            self._path_diag = [(0.0, 0.0)] * self.num_path_layers
            if self.use_path_residual:
                if has_paths:
                    alpha_path = h0.new_zeros(()) if self.disable_anchor else torch.sigmoid(self.theta_alpha_path)
                    p_states = [h0]
                    y = h0
                    p_groups, p_weights = tuple(groups), tuple(weights)
                    for index in range(self.num_path_layers):
                        p_args = (index, y, h0, edge_index, rel, self_inverse, p_groups, p_weights,
                                  num_nodes, alpha_path, node_type, static_f_src, static_f_tgt, edge_type)
                        if self.checkpointing and torch.is_grad_enabled():
                            y = checkpoint(self._path_layer, *p_args, use_reentrant=False)
                        else:
                            y = self._path_layer(*p_args)
                        p_states.append(y)
                    p_betas = self.path_layer_betas()
                    assert p_betas is not None
                    r_p = sum(p_betas[t] * (p_states[t + 1] - h0) for t in range(self.num_path_layers))
                    r_p_norm = soft_rms(r_p)
                else:
                    r_p = torch.zeros_like(h0)
                    r_p_norm = torch.zeros_like(h0)
                z_path = r_p_norm
                if self.readout_mode != "multi_view":
                    assert (self.branch_norm_edge is not None and self.branch_norm_path is not None
                            and self.branch_gate is not None)
                    gate_in = torch.cat([self.branch_norm_edge(z_edge), self.branch_norm_path(h0)], dim=-1)
                    w_branch = torch.softmax(self.branch_gate(gate_in), dim=-1)
                    z_base = w_branch[:, 0:1] * z_edge + w_branch[:, 1:2] * h0
                    if self.theta_res_gate is not None:
                        g_r = torch.sigmoid(self.theta_res_gate)
                        eff_r_p = g_r * r_p_norm
                        g_r_val = float(g_r.detach())
                    else:
                        eff_r_p = r_p_norm
                        g_r_val = 1.0
                    z = z_base + eff_r_p
                    with torch.no_grad():
                        self.last_ego_gate = w_branch[:, 1].detach()
                        self.last_structural_gate = g_r_val
                        two_branch_edge_w_mean = float(w_branch[:, 0].mean())
                        two_branch_ego_w_mean = float(w_branch[:, 1].mean())
                else:
                    eff_r_p = r_p_norm
            else:
                assert (self.branch_norm_edge is not None and self.branch_norm_path is not None
                        and self.branch_gate is not None)
                if has_paths:
                    alpha_path = h0.new_zeros(()) if self.disable_anchor else torch.sigmoid(self.theta_alpha_path)
                    p_states = [h0]
                    y = h0
                    p_groups, p_weights = tuple(groups), tuple(weights)
                    for index in range(self.num_path_layers):
                        p_args = (index, y, h0, edge_index, rel, self_inverse, p_groups, p_weights,
                                  num_nodes, alpha_path, node_type, static_f_src, static_f_tgt, edge_type)
                        if self.checkpointing and torch.is_grad_enabled():
                            y = checkpoint(self._path_layer, *p_args, use_reentrant=False)
                        else:
                            y = self._path_layer(*p_args)
                        p_states.append(y)
                    p_betas = self.path_layer_betas()
                    assert p_betas is not None
                    z_path = sum(p_betas[t] * s for t, s in enumerate(p_states))
                    if self.readout_mode != "multi_view":
                        gate_in = torch.cat([self.branch_norm_edge(z_edge), self.branch_norm_path(z_path)], dim=-1)
                        w_branch = torch.softmax(self.branch_gate(gate_in), dim=-1)
                        z = w_branch[:, 0:1] * z_edge + w_branch[:, 1:2] * z_path
                        with torch.no_grad():
                            self.last_branch_gate = w_branch[:, 1].detach()
                            two_branch_path_w_mean = float(w_branch[:, 1].mean())
        if self.readout_mode == "multi_view":
            assert (self.mv_norm_self is not None and self.mv_norm_edge is not None
                    and self.mv_drop is not None and self.mv_proj is not None)
            if self.use_two_branch:
                if self.use_path_residual:
                    assert r_p_norm is not None
                    p_view = r_p_norm
                else:
                    assert self.mv_norm_path is not None
                    p_view = self.mv_norm_path(z_path) if z_path is not None else torch.zeros_like(h0)
                mv_in = torch.cat([self.mv_norm_self(h0), self.mv_norm_edge(z_edge), p_view], dim=-1)
            else:
                mv_in = torch.cat([self.mv_norm_self(h0), self.mv_norm_edge(z_edge)], dim=-1)
            z = self.mv_proj(self.mv_drop(mv_in))
        rel_rms = 0.0
        if self.rel_1hop_weights is not None:
            if edge_type is None:
                raise ValueError("explicit_rel_1hop requires edge_type in forward().")
            rel_term = self._rel_1hop_term(h0, edge_index, edge_type, self_inverse, num_nodes)
            z = z + rel_term
            with torch.no_grad():
                rel_rms = float(rel_term.pow(2).mean().sqrt())
        attn_stats: tuple[float, float] | None = None
        if self.use_rel_attn:
            if edge_type is None:
                raise ValueError("explicit_rel_attn requires edge_type in forward().")
            if self.use_two_branch:
                p_tok = z_path if z_path is not None else torch.zeros_like(z_edge)
                branch_tokens = [(z_edge, True), (p_tok, z_path is not None), (h0, True)]
            else:
                branch_tokens = [(z_edge, True), (h0, True)]
            z, ctx_rms, onehop_mass = self._apply_rel_attn(
                z, branch_tokens, h0, edge_index, edge_type, self_inverse, num_nodes
            )
            attn_stats = (ctx_rms, onehop_mass)
        if self.final_norm is not None:
            z = self.final_norm(z)
        if capture_readout_state:
            p_state = (
                r_p if r_p is not None
                else (z_path if z_path is not None else (z_edge - h0))
            )
            e_edge, e_path = self._edge_and_path_energies(
                z_edge, edge_index, rel, self_inverse, groups, weights,
                num_nodes, edge_type, node_type, static_f_src, static_f_tgt,
            )
            self.last_readout_state = SheafReadoutState(
                h0=h0,
                z_edge=z_edge,
                z_path=p_state,
                e_edge=e_edge,
                e_path=e_path,
                ds=self.ds,
            )
        else:
            self.last_readout_state = None
        with torch.no_grad():
            e_mean = sum(d[0] for d in self._layer_diag) / float(self.num_layers)
            eff_e_mean = sum(d[3] for d in self._layer_diag) / float(self.num_layers)
            p_mean = (sum(d[0] for d in self._path_diag) / float(self.num_path_layers)
                      if self.use_two_branch
                      else sum(d[1] for d in self._layer_diag) / float(self.num_layers))
            eff_p_mean = (sum(d[1] for d in self._path_diag) / float(self.num_path_layers)
                          if self.use_two_branch else 0.0)
            s_last = self._layer_diag[-1][2]
            z_rms = float(z.pow(2).mean().sqrt())
            z_norms = z.norm(dim=-1)
            gamma_mean = sum(
                float(nn.functional.softplus(l.theta_gamma)) if l.theta_gamma is not None else 0.0
                for l in self.layers
            ) / float(self.num_layers)
            edge_w_dev, edge_w_frob = self._weight_matrix_stats(self.layers, self.d)
            diag: dict[str, float] = {
                "explicit_alpha": float(alpha),
                "explicit_gamma_mean": gamma_mean,
                "edge_update_rms": e_mean,
                "effective_edge_update_rms": eff_e_mean,
                "path_update_rms": p_mean,
                "effective_path_update_rms": eff_p_mean,
                "state_rms": s_last,
                "z_rms": z_rms,
                "z_norm_mean": float(z_norms.mean()),
                "z_norm_max": float(z_norms.max()),
                "beta_abs_sum_mean": float(betas.abs().sum(dim=0).mean()),
                "edge_W_identity_deviation": edge_w_dev,
                "edge_W_frobenius_norm": edge_w_frob,
            }
            if self.path_layers_list is not None:
                path_w_dev, path_w_frob = self._weight_matrix_stats(self.path_layers_list, self.d)
                diag["path_W_identity_deviation"] = path_w_dev
                diag["path_W_frobenius_norm"] = path_w_frob
            if r_p is not None and r_p_norm is not None:
                diag["structural_residual_rms"] = float(r_p.pow(2).mean().sqrt())
                diag["structural_residual_norm_rms"] = float(r_p_norm.pow(2).mean().sqrt())
                if eff_r_p is not None:
                    diag["effective_structural_residual_rms"] = float(eff_r_p.pow(2).mean().sqrt())
            for L, tn in sorted(self._transport_norms.items()):
                diag[f"transport_norm_L{L}"] = tn
            if two_branch_path_w_mean is not None:
                diag["two_branch_path_w_mean"] = two_branch_path_w_mean
            if two_branch_edge_w_mean is not None:
                diag["two_branch_edge_w_mean"] = two_branch_edge_w_mean
            if two_branch_ego_w_mean is not None:
                diag["two_branch_ego_w_mean"] = two_branch_ego_w_mean
            if self.last_structural_gate is not None:
                diag["structural_gate_value"] = float(self.last_structural_gate)
            if self.rel_1hop_weights is not None:
                diag["rel_1hop_rms"] = rel_rms
                diag["rel_1hop_w_abs_mean"] = float(self.rel_1hop_weights.abs().mean())
            if attn_stats is not None:
                diag["rel_attn_ctx_rms"] = attn_stats[0]
                diag["rel_attn_1hop_mass"] = attn_stats[1]
            self.last_diag_stats = diag
        return z
