"""Win-plan v5 (Step 3): explicit multi-layer anchored path-sheaf encoder (`model.propagation:
explicit_anchored`). L layers of

    X^{t+1} = GELU(LN_t((1 - alpha) X^t + alpha H0 - eta_t Dropout(Delta_hat_t (X^t W_t)))),   Z = sum_t beta_t X^t,
(step 3-fix: GELU outside the residual; the maps of layer t are a function of X^t; maps start at tanh(1) = 0.762 (step 4: bias 1.0, was 2.0 = 0.964), W_t = I)

with Delta_hat_t = D_t^{-1/2} (Delta_edge_t + gamma_t L_path_t) D_t^{-1/2} built from learned *non-orthogonal*
node -> fact restriction maps and bounded WISP face weights (`w_f = sigmoid(g) m_f`). No solve (no PCG, no
implicit backward): everything is a closed-form sparse operator applied L times.

One block algebra for both map types: a map of one channel group is a `[ds, ds]` block, `K` groups per node
(`diag`: ds = 1, K = d; `general2`: ds = 2, K = d / 2). States are `[N, K, ds]`, maps `[E, K, ds, ds]`.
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
    """One layer: the edge-map MLP, `W_t`, `LN_t`, `eta_t`, `gamma_t`."""

    def __init__(self, d: int, d_r: int, map_type: str, dropout: float) -> None:
        super().__init__()
        self.ds = block_size(map_type)
        if d % self.ds:
            raise ValueError(f"explicit_map_type {map_type!r} needs d divisible by {self.ds}, got {d}.")
        self.d, self.k, self.map_type = d, d // self.ds, map_type
        hidden = min(128, d)
        out = 2 * d if self.ds == 1 else 8 * self.k          # two blocks per fact: [K, ds, ds] each
        self.edge_mlp = nn.Sequential(nn.Linear(2 * d + d_r, hidden), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(hidden, out))
        nn.init.zeros_(self.edge_mlp[-1].weight)                # step 3-fix: raw = 0 at init, so every map
        nn.init.zeros_(self.edge_mlp[-1].bias)                  # starts at tanh(1) = 0.762 (diag) / 0.762 I (general2)
        self.weight = nn.Linear(d, d, bias=False)               # W_t
        nn.init.eye_(self.weight.weight)                        # step 3-fix: W_t = I at init
        self.norm = nn.LayerNorm(d)                             # LN_t
        self.dropout = nn.Dropout(dropout)
        self.theta_eta = nn.Parameter(torch.zeros(()))          # eta = sigmoid(0) = 0.5
        self.theta_gamma = nn.Parameter(torch.tensor(math.log(math.expm1(0.5))))  # softplus -> 0.5

    # ---- restriction maps -------------------------------------------------------------------------
    def maps(self, h0: torch.Tensor, edge_index: torch.Tensor, rel: torch.Tensor,
             self_inverse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`F_src, F_tgt` of every fact, `[E, K, ds, ds]` in [-1, 1], `tanh(1 I + MLP)` (0.762 I at init).
        For a self-inverse relation the target map is the source map of the swapped fact,
        `F_v(u, v) = F_u(v, u)`. `h0` here is the layer's input state `X^(t)`."""
        u, v = edge_index[0], edge_index[1]
        shape = (-1, self.k, self.ds, self.ds)
        eye = torch.eye(self.ds, dtype=h0.dtype, device=h0.device)  # identity centring: tanh(1 I + raw)

        def blocks(raw: torch.Tensor) -> torch.Tensor:
            return torch.tanh(1.0 * eye + raw.reshape(shape))

        both = self.edge_mlp(torch.cat([h0[u], h0[v], rel], dim=-1))
        half = both.size(-1) // 2
        f_src, f_tgt = blocks(both[:, :half]), blocks(both[:, half:])
        if bool(self_inverse.any()):
            idx = self_inverse.nonzero(as_tuple=True)[0]
            swapped = self.edge_mlp(torch.cat([h0[v[idx]], h0[u[idx]], rel[idx]], dim=-1))
            f_tgt = f_tgt.index_copy(0, idx, blocks(swapped[:, :half]))
        return f_src, f_tgt


class ExplicitPathSheafEncoder(nn.Module):
    """The L-layer encoder. `forward(h0, edge_index, rel, self_inverse, groups, weights, num_nodes)`:
    `groups` the non-empty WISP face groups, `weights` their `w_f m_f` (`[P]` each, bounded in (0, m_f]),
    or empty (no path term)."""

    def __init__(self, d: int, d_r: int, layers: int, map_type: str, alpha_init: float,
                 dropout: float, checkpointing: bool = True) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError(f"explicit_layers must be >= 1, got {layers}.")
        if not 0.0 < alpha_init < 1.0:
            raise ValueError(f"explicit_alpha_init must be in (0, 1), got {alpha_init}.")
        self.d, self.num_layers, self.map_type = d, layers, map_type
        self.ds = block_size(map_type)
        self.checkpointing = checkpointing
        self.layers = nn.ModuleList([ExplicitLayer(d, d_r, map_type, dropout) for _ in range(layers)])
        self.theta_alpha = nn.Parameter(torch.tensor(math.log(alpha_init / (1.0 - alpha_init))))
        self.layer_logits = nn.Parameter(torch.zeros(layers + 1))   # beta = softmax -> uniform
        self.record_activity = False                            # analysis hook (not used in training)
        self.last_activity: list[float] = []

    def scalar_parameters(self) -> list[nn.Parameter]:
        scalars = [self.theta_alpha, self.layer_logits]
        for layer in self.layers:
            scalars += [layer.theta_eta, layer.theta_gamma]
        return scalars

    def learned_scalars(self) -> dict[str, object]:
        """alpha, eta_t, gamma_t, beta_t (read-back)."""
        with torch.no_grad():
            return {"alpha": float(torch.sigmoid(self.theta_alpha)),
                    "eta": [float(torch.sigmoid(l.theta_eta)) for l in self.layers],
                    "gamma": [float(nn.functional.softplus(l.theta_gamma)) for l in self.layers],
                    "beta": torch.softmax(self.layer_logits, dim=0).tolist()}

    # ---- one layer's operator ---------------------------------------------------------------------
    def _operator(self, layer: ExplicitLayer, h0, edge_index, rel, self_inverse, groups, weights,
                  num_nodes):
        """`(F_src, F_tgt, path terms, D^{-1/2})` of one layer; the maps depend on the layer input `X^(t)` (`h0` here is that input), the face weights on the encoder's h0."""
        f_src, f_tgt = layer.maps(h0, edge_index, rel, self_inverse)
        if self.record_activity:  # read-only: mean |F - I| over facts, channels and both sides
            eye = torch.eye(layer.ds, dtype=h0.dtype, device=h0.device)
            self.last_activity.append(float(((f_src - eye).abs().mean() + (f_tgt - eye).abs().mean()) / 2))
        u, v = edge_index[0], edge_index[1]
        k, ds = layer.k, layer.ds
        degree = h0.new_zeros((num_nodes, k, ds, ds))
        degree.index_add_(0, u, _gram(f_src))
        degree.index_add_(0, v, _gram(f_tgt))
        gamma = nn.functional.softplus(layer.theta_gamma)
        paths = []
        for group, w in zip(groups, weights):
            nodes, edges, sign = group.face_node_index, group.face_edge_index, group.face_edge_sign
            transport = [torch.eye(ds, dtype=h0.dtype, device=h0.device).expand(nodes.size(0), k, ds, ds)]
            for j in range(edges.size(1)):
                forward = (sign[:, j] > 0).view(-1, 1, 1, 1)
                a, b = f_src[edges[:, j]], f_tgt[edges[:, j]]
                near, far = torch.where(forward, a, b), torch.where(forward, b, a)
                step = near.transpose(-1, -2) @ far                  # M_j = F_near^T F_far
                if ds == 1:
                    q = torch.tanh(2.0 * step)                       # signed step in (-1, 1)
                else:
                    norm = step.flatten(-2).norm(dim=-1)[..., None, None]
                    q = step / (norm / math.sqrt(2.0) + _EPS)        # Frobenius scale O(1)
                transport.append(transport[-1] @ q)
            t = torch.stack(transport, dim=1)                        # [P, L+1, K, ds, ds]
            paths.append((nodes, t, w))
            wt = (w.view(-1, 1, 1, 1, 1) * _gram(t)).flatten(0, 1)   # w_f T^T T per incidence
            degree.index_add_(0, nodes.reshape(-1), gamma * wt)
        degree = degree + _EPS * torch.eye(ds, dtype=h0.dtype, device=h0.device)
        if ds == 1:
            inv_sqrt = degree.clamp_min(_EPS).rsqrt()
        else:
            inv_sqrt = inverse_sqrt_spd2(degree)
        return f_src, f_tgt, paths, gamma, inv_sqrt

    @staticmethod
    def _apply_inv_sqrt(inv_sqrt: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return _mv(inv_sqrt, x)

    def _delta_hat(self, op, edge_index, x: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """`D^{-1/2} (Delta_edge + gamma L_path) D^{-1/2} x`, x `[N, K, ds]`."""
        f_src, f_tgt, paths, gamma, inv_sqrt = op
        xt = self._apply_inv_sqrt(inv_sqrt, x)
        u, v = edge_index[0], edge_index[1]
        out = torch.zeros_like(xt)
        diff = _mv(f_src, xt[u]) - _mv(f_tgt, xt[v])
        out.index_add_(0, u, _mtv(f_src, diff))
        out.index_add_(0, v, -_mtv(f_tgt, diff))
        for nodes, t, w in paths:
            tx = _mv(t, xt[nodes])                                    # [P, L+1, K, ds]
            z = tx.mean(dim=1, keepdim=True)
            contrib = w.view(-1, 1, 1, 1) * _mtv(t, tx - z)
            out.index_add_(0, nodes.reshape(-1), gamma * contrib.flatten(0, 1))
        return self._apply_inv_sqrt(inv_sqrt, out)

    def _layer(self, index: int, x: torch.Tensor, h0, edge_index, rel, self_inverse, groups, weights,
               num_nodes: int, alpha: torch.Tensor) -> torch.Tensor:
        layer = self.layers[index]
        op = self._operator(layer, x, edge_index, rel, self_inverse, groups, weights, num_nodes)  # maps from X^(t)
        xw = layer.weight(x).reshape(num_nodes, layer.k, layer.ds)
        delta = layer.dropout(self._delta_hat(op, edge_index, xw, num_nodes).reshape(num_nodes, self.d))
        eta = torch.sigmoid(layer.theta_eta)
        return nn.functional.gelu(layer.norm((1.0 - alpha) * x + alpha * h0 - eta * delta))  # GELU outside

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
        beta = torch.softmax(self.layer_logits, dim=0)
        return sum(b * s for b, s in zip(beta, states))
