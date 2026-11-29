"""Win-plan card D: fixed input features for graphs whose every node type is featureless (Freebase).

`model.featureless_input` modes (the default "embedding" never reaches this module):

* ``structural`` (D3): every node gets ``[log1p count per (relation, direction) | fraction of its
  distinct neighbours per node type | log1p distinct degree]``, each column z-scored over all nodes.
* ``structural_metapath`` (D4): the target type additionally gets, for every node-type meta-path
  ``target -> t1 [-> t2]`` of up to ``featureless_metapath_hops`` hops, the mean of the end nodes'
  D3 features (SeHGNN-style pre-propagation: row-normalised type adjacency, products along the path).
* ``structural_metapath_label`` (D5): as D4, plus for every meta-path ending in the target type the
  propagated one-hot training labels, with each node's own label removed (diagonal of the path
  operator subtracted, SeHGNN's ``remove_diag``). Only training labels enter; val/test rows are zero.

The features are a deterministic function of the graph (and, for D5, of the training split). They
replace the free per-node rows: the data then carries real features and the model's ordinary
`TypeSpecificNodeEncoder` (Linear + LayerNorm + type embedding + GELU + encoder_dropout) reads them.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

FEATURELESS_FEATURE_MODES: tuple[str, ...] = (
    "structural", "structural_metapath", "structural_metapath_label")


def _zscore(a: np.ndarray) -> np.ndarray:
    mu = a.mean(axis=0, keepdims=True)
    sd = a.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return ((a - mu) / sd).astype(np.float32)


def structural_features(edge_index: torch.Tensor, edge_type: torch.Tensor, num_relations: int,
                        node_type: torch.Tensor, num_node_types: int) -> np.ndarray:
    """D3 features of every node, [N, 2R + T + 1], z-scored per column."""
    n = int(node_type.numel())
    src = edge_index[0].numpy()
    dst = edge_index[1].numpy()
    et = edge_type.numpy()
    nt = node_type.numpy()
    rel = np.zeros((n, 2 * num_relations), dtype=np.float64)
    np.add.at(rel, (src, 2 * et), 1.0)
    np.add.at(rel, (dst, 2 * et + 1), 1.0)
    und = sp.coo_matrix((np.ones(2 * src.size), (np.r_[src, dst], np.r_[dst, src])), shape=(n, n)).tocsr()
    und.data[:] = 1.0  # distinct neighbours
    onehot = sp.csr_matrix((np.ones(n), (np.arange(n), nt)), shape=(n, num_node_types))
    per_type = np.asarray((und @ onehot).todense())
    deg = per_type.sum(axis=1, keepdims=True)
    frac = per_type / np.maximum(deg, 1.0)
    return _zscore(np.concatenate([np.log1p(rel), frac, np.log1p(deg)], axis=1))


def _type_operators(edge_index: torch.Tensor, node_slices: dict[str, tuple[int, int]],
                    node_type_names: tuple[str, ...]) -> dict[tuple[int, int], sp.csr_matrix]:
    """Row-normalised, binary, undirected adjacency block P[s, t] (rows type s, cols type t)."""
    n = max(end for _, end in node_slices.values())
    src = edge_index[0].numpy()
    dst = edge_index[1].numpy()
    a = sp.coo_matrix((np.ones(2 * src.size), (np.r_[src, dst], np.r_[dst, src])), shape=(n, n)).tocsr()
    a.data[:] = 1.0
    ops: dict[tuple[int, int], sp.csr_matrix] = {}
    for s, sn in enumerate(node_type_names):
        s0, s1 = node_slices[sn]
        rows = a[s0:s1]
        for t, tn in enumerate(node_type_names):
            t0, t1 = node_slices[tn]
            block = rows[:, t0:t1].tocsr()
            if block.nnz == 0:
                continue
            deg = np.asarray(block.sum(axis=1)).ravel()
            inv = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
            ops[(s, t)] = (sp.diags(inv) @ block).tocsr()
    return ops


def metapath_sequences(ops: dict[tuple[int, int], sp.csr_matrix], target: int,
                       hops: int) -> list[tuple[int, ...]]:
    """Node-type meta-paths from `target` of 1..hops hops, in a fixed order."""
    seqs: list[tuple[int, ...]] = []
    frontier = [(target,)]
    for _ in range(hops):
        nxt = []
        for seq in frontier:
            for (s, t) in sorted(ops):
                if s == seq[-1]:
                    nxt.append(seq + (t,))
        seqs.extend(nxt)
        frontier = nxt
    return seqs


def _propagate(ops, seq: tuple[int, ...], end_values: np.ndarray) -> np.ndarray:
    out = end_values
    for s, t in reversed(list(zip(seq[:-1], seq[1:]))):
        out = ops[(s, t)] @ out
    return np.asarray(out)


def _path_diagonal(ops, seq: tuple[int, ...]) -> np.ndarray:
    """diag of the product of P along `seq` (seq starts and ends at the same type), hops <= 2."""
    if len(seq) == 2:
        return ops[(seq[0], seq[1])].diagonal()
    if len(seq) == 3:
        p1, p2 = ops[(seq[0], seq[1])], ops[(seq[1], seq[2])]
        return np.asarray(p1.multiply(p2.T).sum(axis=1)).ravel()
    raise ValueError("label meta-paths are implemented for 1 or 2 hops.")


METAPATH_BASES: tuple[str, ...] = ("full", "compact", "mixed")


def build_featureless_features(
    mode: str, hops: int, edge_index: torch.Tensor, edge_type: torch.Tensor, num_relations: int,
    node_type: torch.Tensor, node_type_names: tuple[str, ...], node_slices: dict[str, tuple[int, int]],
    target_node_type: str, target_indices: torch.Tensor, target_y: torch.Tensor,
    target_train_mask: torch.Tensor, num_classes: int, cache_dir: str = "", cache_key: str = "",
    metapath_base: str = "full",
) -> tuple[torch.Tensor, dict[str, int], dict[str, float]]:
    """Stacked, right-zero-padded features [N, max_t d_t] and the per-type widths `feature_dims`.
    `info`: preprocessing seconds, widths and the number of meta-paths. `metapath_base`: what D4
    propagates, "full" = the D3 vector, "compact" = its last T + 1 columns (neighbour-type fractions
    and log degree), "mixed" = full on 1-hop and compact on 2-hop meta-paths (keeps 2 hops small)."""
    if metapath_base not in METAPATH_BASES:
        raise ValueError(f"unknown metapath_base {metapath_base!r}")
    if mode not in FEATURELESS_FEATURE_MODES:
        raise ValueError(f"unknown featureless feature mode {mode!r}")
    cache_path = None
    if cache_dir:
        tag = f"{cache_key}|{mode}|{hops}|{metapath_base}"
        if mode == "structural_metapath_label":
            tag += "|" + hashlib.sha1(target_train_mask.numpy().tobytes()).hexdigest()[:12]
        cache_path = Path(cache_dir) / f"featureless_{hashlib.sha1(tag.encode()).hexdigest()[:16]}.pt"
        if cache_path.exists():
            blob = torch.load(cache_path, weights_only=False)
            return blob["x"], blob["feature_dims"], dict(blob["info"], cached=1.0)
    t0 = time.time()
    num_types = len(node_type_names)
    base = structural_features(edge_index, edge_type, num_relations, node_type, num_types)
    tid = node_type_names.index(target_node_type)
    blocks: dict[str, list[np.ndarray]] = {name: [base[slice(*node_slices[name])]] for name in node_type_names}
    info: dict[str, float] = {"structural_dim": float(base.shape[1])}
    if mode != "structural":
        ops = _type_operators(edge_index, node_slices, node_type_names)
        seqs = metapath_sequences(ops, tid, hops)
        compact = base[:, -(num_types + 1):]

        def _end(seq):
            use_compact = metapath_base == "compact" or (metapath_base == "mixed" and len(seq) > 2)
            return (compact if use_compact else base)[slice(*node_slices[node_type_names[seq[-1]]])]

        feats = [_propagate(ops, seq, _end(seq)).astype(np.float32) for seq in seqs]
        blocks[target_node_type].append(_zscore(np.concatenate(feats, axis=1)))
        info["metapaths"] = float(len(seqs))
        if mode == "structural_metapath_label":
            t_start, t_end = node_slices[target_node_type]
            n_t = t_end - t_start
            local = (target_indices - t_start).numpy()
            y = np.zeros((n_t, num_classes), dtype=np.float64)
            train_local = local[target_train_mask.numpy()]
            y[train_local, target_y[target_train_mask].numpy()] = 1.0
            lab = []
            for seq in seqs:
                if seq[-1] != tid:
                    continue
                prop = _propagate(ops, seq, y) - _path_diagonal(ops, seq)[:, None] * y  # own label out
                lab.append(prop)
            blocks[target_node_type].append(np.concatenate(lab, axis=1).astype(np.float32))
            info["label_metapaths"] = float(len(lab))
    per_type = {name: np.concatenate(b, axis=1) for name, b in blocks.items()}
    feature_dims = {name: int(a.shape[1]) for name, a in per_type.items()}
    width = max(feature_dims.values())
    x = torch.zeros(int(node_type.numel()), width)
    for name, a in per_type.items():
        s, e = node_slices[name]
        x[s:e, :a.shape[1]] = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    info["seconds"] = time.time() - t0
    info["target_dim"] = float(feature_dims[target_node_type])
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
        torch.save({"x": x, "feature_dims": feature_dims, "info": info}, tmp)
        os.replace(tmp, cache_path)  # atomic: parallel runs may share one cache file
    return x, feature_dims, info



def _to_torch_csr(m: sp.csr_matrix) -> torch.Tensor:
    m = m.tocsr()
    return torch.sparse_csr_tensor(torch.from_numpy(m.indptr.astype(np.int64)),
                                   torch.from_numpy(m.indices.astype(np.int64)),
                                   torch.from_numpy(m.data.astype(np.float32)), size=m.shape)


class LabelInput:
    """`data.label_input_hops` (card D, author decision 2026-11-29). For the k node-type meta-paths of
    <= hops hops that start and end at the target type: `columns(mask)` = [n_target, k * C], the
    one-hot (multi-hot) labels of the training targets selected by `mask` propagated along each
    path (row-normalised type adjacency, product of the hop operators), each node's own label
    removed (the path operator's diagonal subtracted). Only training labels are ever stored
    (`train_local`, `train_y`); val/test labels are never read.

    Label trick (training forwards): each epoch the training targets are split at random into an
    input part, whose labels feed `columns`, and a loss part (fraction `loss_fraction`), on which
    the loss is taken. A node in the loss carries no label of its own anywhere in the input, so
    the diffusion cannot carry it back. Evaluation forwards read all training labels."""

    def __init__(self, factors, diagonals, train_local, train_y, n_target, target_start, col_offset):
        self.factors = factors  # tuple per path of tuple of CSR operators (applied right to left)
        self.diagonals = diagonals  # tuple per path of [n_target] tensors
        self.train_local = train_local  # [n_train] local target rows of the training targets
        self.train_y = train_y  # [n_train, C] float one-hot / multi-hot
        self.n_target = n_target
        self.target_start = target_start
        self.col_offset = col_offset
        self.num_columns = len(factors) * int(train_y.size(1))

    def to(self, device) -> "LabelInput":
        return LabelInput(tuple(tuple(f.to(device) for f in fs) for fs in self.factors),
                          tuple(d.to(device) for d in self.diagonals), self.train_local.to(device),
                          self.train_y.to(device), self.n_target, self.target_start, self.col_offset)

    def columns(self, input_mask: torch.Tensor | None = None) -> torch.Tensor:
        """`input_mask` [n_train] bool: which training labels enter (None = all)."""
        y_train = self.train_y if input_mask is None else self.train_y * input_mask[:, None].to(self.train_y)
        y = self.train_y.new_zeros(self.n_target, self.train_y.size(1))
        y[self.train_local] = y_train
        blocks = []
        for fs, diag in zip(self.factors, self.diagonals):
            out = y
            for f in reversed(fs):
                out = f @ out
            blocks.append(out - diag[:, None] * y)
        return torch.cat(blocks, dim=1)

    def write(self, x: torch.Tensor, input_mask: torch.Tensor | None = None) -> torch.Tensor:
        """A copy of `x` whose target label columns hold `columns(input_mask)`."""
        x = x.clone()
        s = self.target_start
        x[s:s + self.n_target, self.col_offset:self.col_offset + self.num_columns] = (
            self.columns(input_mask).to(x.dtype))
        return x


def build_label_input(
    edge_index: torch.Tensor, node_slices: dict[str, tuple[int, int]], node_type_names: tuple[str, ...],
    target_node_type: str, hops: int, target_indices: torch.Tensor, target_y: torch.Tensor,
    target_train_mask: torch.Tensor, num_classes: int, col_offset: int,
) -> LabelInput:
    t_start = node_slices[target_node_type][0]
    n_t = node_slices[target_node_type][1] - t_start
    tid = node_type_names.index(target_node_type)
    ops = _type_operators(edge_index, node_slices, node_type_names)
    seqs = [q for q in metapath_sequences(ops, tid, hops) if q[-1] == tid]
    if not seqs:
        raise ValueError(f"no meta-path of <= {hops} hops returns to {target_node_type!r}.")
    factors = tuple(tuple(_to_torch_csr(ops[(a, b)]) for a, b in zip(q[:-1], q[1:])) for q in seqs)
    diagonals = tuple(torch.from_numpy(np.asarray(_path_diagonal(ops, q), dtype=np.float32)) for q in seqs)
    train_local = (target_indices - t_start)[target_train_mask]
    train_y = target_y[target_train_mask]
    if train_y.dim() == 2:
        train_y = train_y.float()
    else:
        train_y = torch.nn.functional.one_hot(train_y.long(), num_classes).float()
    return LabelInput(factors, diagonals, train_local, train_y, n_t, t_start, col_offset)
