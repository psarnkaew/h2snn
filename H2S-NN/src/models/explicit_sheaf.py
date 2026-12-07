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

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

_EPS = 1e-4
_MAP_TYPES = ("diag", "general2")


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


class ExplicitLayer(nn.Module):
    """Per-layer transform `W_t`, pre-norm `LN_t`, dropout, and diffusion scalars `eta_t`, `gamma_t`.
    Restriction maps are predicted by the encoder's shared `edge_mlp` from `LN_t(X^t)` (M3)."""

    def __init__(self, d: int, dropout: float) -> None:
        super().__init__()
        self.d = d
        self.weight = nn.Linear(d, d, bias=False)               # W_t
        nn.init.eye_(self.weight.weight)                        # W_t = I at init
        self.norm = nn.LayerNorm(d)                             # pre-norm LN_t for map prediction
        self.dropout = nn.Dropout(dropout)
        self.theta_eta = nn.Parameter(torch.zeros(()))          # eta = sigmoid(0) = 0.5
        self.theta_gamma = nn.Parameter(torch.tensor(math.log(math.expm1(0.5))))  # softplus -> 0.5


class ExplicitPathSheafEncoder(nn.Module):
    """The L-layer unified encoder. `forward(h0, edge_index, rel, self_inverse, groups, weights, num_nodes)`:
    `groups` the non-empty WISP face groups, `weights` their positive `[P, K]` (or `[P]`) face weights
    `w_{f,c} m_f`, or empty (no path term)."""

    def __init__(self, d: int, d_r: int, layers: int, map_type: str, alpha_init: float,
                 dropout: float, checkpointing: bool = True) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError(f"explicit_layers must be >= 1, got {layers}.")
        if not 0.0 < alpha_init < 1.0:
            raise ValueError(f"explicit_alpha_init must be in (0, 1), got {alpha_init}.")
        self.ds = block_size(map_type)
        if d % self.ds:
            raise ValueError(f"explicit_map_type {map_type!r} needs d divisible by {self.ds}, got {d}.")
        self.d, self.k, self.num_layers, self.map_type = d, d // self.ds, layers, map_type
        self.checkpointing = checkpointing
        # M3: one shared edge-map MLP across layers, recomputed dynamically from LN_t(X^t) at each layer.
        hidden = min(128, d)
        out = 2 * d if self.ds == 1 else 8 * self.k             # two blocks per fact: [K, ds, ds] each
        self.edge_mlp = nn.Sequential(nn.Linear(2 * d + d_r, hidden), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(hidden, out))
        nn.init.zeros_(self.edge_mlp[-1].weight)                # raw = 0 at init -> tanh(1 I) = 0.762 I
        nn.init.zeros_(self.edge_mlp[-1].bias)
        self.layers = nn.ModuleList([ExplicitLayer(d, dropout) for _ in range(layers)])
        self.theta_alpha = nn.Parameter(torch.tensor(math.log(alpha_init / (1.0 - alpha_init))))
        # M2: unconstrained signed per-channel depth offsets B_{t,c}, beta_{t,c} = 1/(L+1) + B_{t,c}.
        # Deliberately NOT in scalar_parameters(): lives in base-LR + weight-decay group so decay pulls
        # beta toward the uniform mean 1/(L+1).
        self.layer_weights = nn.Parameter(torch.zeros(layers + 1, d))
        self.record_activity = False                            # analysis hook (not used in training)
        self.last_activity: list[float] = []
        self.last_diag_stats: dict[str, float] = {}
        self._layer_diag: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * layers

    def scalar_parameters(self) -> list[nn.Parameter]:
        """Diffusion scalars `theta_alpha`, `theta_eta`, `theta_gamma` (10x LR, no weight decay).
        `layer_weights` is intentionally excluded so it receives base LR and weight decay (M2)."""
        scalars = [self.theta_alpha]
        for layer in self.layers:
            scalars += [layer.theta_eta, layer.theta_gamma]
        return scalars

    def layer_betas(self) -> torch.Tensor:
        """Signed per-channel depth weights `[L+1, d]`: `1/(L+1) + B`."""
        return (1.0 / float(self.num_layers + 1)) + self.layer_weights

    def learned_scalars(self) -> dict[str, object]:
        """alpha, eta_t, gamma_t, per-depth mean beta_t, and per-channel L1 gain `beta_abs_sum_mean`."""
        with torch.no_grad():
            betas = self.layer_betas()
            return {"alpha": float(torch.sigmoid(self.theta_alpha)),
                    "eta": [float(torch.sigmoid(l.theta_eta)) for l in self.layers],
                    "gamma": [float(nn.functional.softplus(l.theta_gamma)) for l in self.layers],
                    "beta": betas.mean(dim=-1).tolist(),
                    "beta_abs_sum_mean": float(betas.abs().sum(dim=0).mean())}

    # ---- shared restriction maps (M3) -------------------------------------------------------------
    def maps(self, x_norm: torch.Tensor, edge_index: torch.Tensor, rel: torch.Tensor,
             self_inverse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`F_src, F_tgt` of every fact, `[E, K, ds, ds]` in [-1, 1], `tanh(1 I + MLP(LN_t(X^t)))`.
        For a self-inverse relation the target map is the source map of the swapped fact,
        `F_v(u, v) = F_u(v, u)`."""
        u, v = edge_index[0], edge_index[1]
        shape = (-1, self.k, self.ds, self.ds)
        eye = torch.eye(self.ds, dtype=x_norm.dtype, device=x_norm.device)

        def blocks(raw: torch.Tensor) -> torch.Tensor:
            return torch.tanh(1.0 * eye + raw.reshape(shape))

        both = self.edge_mlp(torch.cat([x_norm[u], x_norm[v], rel], dim=-1))
        half = both.size(-1) // 2
        f_src, f_tgt = blocks(both[:, :half]), blocks(both[:, half:])
        if bool(self_inverse.any()):
            idx = self_inverse.nonzero(as_tuple=True)[0]
            swapped = self.edge_mlp(torch.cat([x_norm[v[idx]], x_norm[u[idx]], rel[idx]], dim=-1))
            f_tgt = f_tgt.index_copy(0, idx, blocks(swapped[:, :half]))
        return f_src, f_tgt

    # ---- one layer's operator ---------------------------------------------------------------------
    def _operator(self, layer: ExplicitLayer, x_norm, edge_index, rel, self_inverse, groups, weights,
                  num_nodes):
        """`(F_src, F_tgt, path terms, gamma, D^{-1/2})` of one layer from `LN_t(X^t)`."""
        f_src, f_tgt = self.maps(x_norm, edge_index, rel, self_inverse)
        if self.record_activity:  # read-only: mean |F - I| over facts, channels and both sides
            eye = torch.eye(self.ds, dtype=x_norm.dtype, device=x_norm.device)
            self.last_activity.append(float(((f_src - eye).abs().mean() + (f_tgt - eye).abs().mean()) / 2))
        u, v = edge_index[0], edge_index[1]
        k, ds = self.k, self.ds
        degree = x_norm.new_zeros((num_nodes, k, ds, ds))
        degree.index_add_(0, u, _gram(f_src))
        degree.index_add_(0, v, _gram(f_tgt))
        gamma = nn.functional.softplus(layer.theta_gamma)
        paths = []
        for group, w in zip(groups, weights):
            nodes, edges, sign = group.face_node_index, group.face_edge_index, group.face_edge_sign
            w_k = w.unsqueeze(-1).expand(-1, k) if w.ndim == 1 else w  # [P, K]
            transport = [torch.eye(ds, dtype=x_norm.dtype, device=x_norm.device).expand(nodes.size(0), k, ds, ds)]
            for j in range(edges.size(1)):
                forward = (sign[:, j] > 0).view(-1, 1, 1, 1)
                a, b = f_src[edges[:, j]], f_tgt[edges[:, j]]
                near, far = torch.where(forward, a, b), torch.where(forward, b, a)
                step = near.transpose(-1, -2) @ far                    # M_j = F_near^T F_far
                if ds == 1:
                    q = torch.tanh(2.0 * step)                         # signed step in (-1, 1)
                else:
                    norm = step.flatten(-2).norm(dim=-1)[..., None, None]
                    q = step / (norm / math.sqrt(2.0) + _EPS)          # Frobenius scale O(1)
                transport.append(transport[-1] @ q)
            t = torch.stack(transport, dim=1)                          # [P, L+1, K, ds, ds]
            paths.append((nodes, t, w_k))
            # M4: identical positive channel-wise weights w_{f,c} in degree and path Laplacian.
            wt = (w_k.view(-1, 1, k, 1, 1) * _gram(t)).flatten(0, 1)   # [P*(L+1), K, ds, ds]
            degree.index_add_(0, nodes.reshape(-1), gamma * wt)
        degree = degree + _EPS * torch.eye(ds, dtype=x_norm.dtype, device=x_norm.device)
        if ds == 1:
            inv_sqrt = degree.clamp_min(_EPS).rsqrt()
        else:
            inv_sqrt = inverse_sqrt_spd2(degree)
        return f_src, f_tgt, paths, gamma, inv_sqrt

    @staticmethod
    def _apply_inv_sqrt(inv_sqrt: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return _mv(inv_sqrt, x)

    def _delta_hat_parts(self, op, edge_index, x: torch.Tensor,
                         num_nodes: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`D^{-1/2} (Delta_edge + gamma L_path) D^{-1/2} x` plus separate normalized edge/path
        terms for diagnostics, x `[N, K, ds]`."""
        f_src, f_tgt, paths, gamma, inv_sqrt = op
        xt = self._apply_inv_sqrt(inv_sqrt, x)
        u, v = edge_index[0], edge_index[1]
        edge_out = torch.zeros_like(xt)
        diff = _mv(f_src, xt[u]) - _mv(f_tgt, xt[v])
        edge_out.index_add_(0, u, _mtv(f_src, diff))
        edge_out.index_add_(0, v, -_mtv(f_tgt, diff))
        if paths:
            path_out = torch.zeros_like(xt)
            for nodes, t, w_k in paths:
                tx = _mv(t, xt[nodes])                                  # [P, L+1, K, ds]
                z = tx.mean(dim=1, keepdim=True)
                contrib = w_k.view(-1, 1, self.k, 1) * _mtv(t, tx - z)
                path_out.index_add_(0, nodes.reshape(-1), gamma * contrib.flatten(0, 1))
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
               num_nodes: int, alpha: torch.Tensor) -> torch.Tensor:
        # M1 (Pre-Act): LN(x) for maps, GELU(LN(x)) -> W_t for nonlinear diffusion, signed linear residual.
        layer = self.layers[index]
        x_norm = layer.norm(x)
        op = self._operator(layer, x_norm, edge_index, rel, self_inverse, groups, weights, num_nodes)
        xw = layer.weight(nn.functional.gelu(x_norm)).reshape(num_nodes, self.k, self.ds)
        delta, edge_normed, path_normed = self._delta_hat_parts(op, edge_index, xw, num_nodes)
        delta_flat = delta.reshape(num_nodes, self.d)
        eta = torch.sigmoid(layer.theta_eta)
        out = (1.0 - alpha) * x + alpha * h0 - eta * layer.dropout(delta_flat)
        with torch.no_grad():
            e_rms = float(edge_normed.pow(2).mean().sqrt())
            p_rms = float(path_normed.pow(2).mean().sqrt())
            s_rms = float(out.pow(2).mean().sqrt())
            self._layer_diag[index] = (e_rms, p_rms, s_rms)
        return out

    def forward(self, h0: torch.Tensor, edge_index: torch.Tensor, rel: torch.Tensor,
                self_inverse: torch.Tensor, groups, weights, num_nodes: int) -> torch.Tensor:
        alpha = torch.sigmoid(self.theta_alpha)
        states = [h0]
        x = h0
        for index in range(self.num_layers):
            args = (index, x, h0, edge_index, rel, self_inverse, tuple(groups), tuple(weights),
                    num_nodes, alpha)
            if self.checkpointing and torch.is_grad_enabled():
                x = checkpoint(self._layer, *args, use_reentrant=False)
            else:
                x = self._layer(*args)
            states.append(x)
        # M2: channel-wise signed depth readout, raw Z (no final LayerNorm).
        betas = self.layer_betas()                                      # [L+1, d]
        z = sum(betas[t] * s for t, s in enumerate(states))
        with torch.no_grad():
            e_mean = sum(d[0] for d in self._layer_diag) / float(self.num_layers)
            p_mean = sum(d[1] for d in self._layer_diag) / float(self.num_layers)
            s_last = self._layer_diag[-1][2]
            z_rms = float(z.pow(2).mean().sqrt())
            gamma_mean = sum(float(nn.functional.softplus(l.theta_gamma)) for l in self.layers) / float(self.num_layers)
            self.last_diag_stats = {
                "explicit_alpha": float(alpha),
                "explicit_gamma_mean": gamma_mean,
                "edge_update_rms": e_mean,
                "path_update_rms": p_mean,
                "state_rms": s_last,
                "z_rms": z_rms,
                "beta_abs_sum_mean": float(betas.abs().sum(dim=0).mean()),
            }
        return z
