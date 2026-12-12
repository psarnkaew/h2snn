"""Schema-free meta-path training-label propagation channels (SeHGNN-style, zero leakage).

Computes target-to-target row-normalized meta-path adjacency matrices `M_p` of lengths
`1..max_hops` directly from the graph edges (respecting `fact_layer.self_inverse`), removes the
diagonal (`M_p[i, i] = 0`) so a node's own label never enters its own channels, and multiplies by
`Y_train` (`0` on every validation and test node).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch

from src.data.structures import PreparedH2SData


@dataclass(frozen=True)
class _DirectedHop:
    name: str
    src_type: int
    dst_type: int
    mat: sp.csr_matrix  # row-normalized [N_dst_type, N_src_type]
    rel_id: int
    dir_id: int         # +1 forward, -1 backward, 0 self-inverse


def _type_ranges(node_slices: dict[str, tuple[int, int]] | object,
                 node_type_names: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
    return tuple(tuple(int(x) for x in node_slices[name]) for name in node_type_names)  # type: ignore[index]


def _build_directed_hops(data: PreparedH2SData) -> list[_DirectedHop]:
    ei = data.edge_index.detach().cpu().numpy()
    et = data.edge_type.detach().cpu().numpy()
    nt = data.node_type.detach().cpu().numpy()
    self_inv = set(data.fact_layer.self_inverse) if data.fact_layer is not None else set()
    ranges = _type_ranges(data.node_slices, data.node_type_names)

    hops: list[_DirectedHop] = []
    for r, rname in enumerate(data.relation_names):
        mask = et == r
        if not np.any(mask):
            continue
        u = ei[0, mask]
        v = ei[1, mask]
        dst_t = int(nt[u[0]])
        src_t = int(nt[v[0]])
        dst_s, dst_e = ranges[dst_t]
        src_s, src_e = ranges[src_t]
        nd, ns = dst_e - dst_s, src_e - src_s

        def _norm_csr(rows: np.ndarray, cols: np.ndarray, nr: int, nc: int) -> sp.csr_matrix:
            mat = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(nr, nc))
            mat.sum_duplicates()
            mat.data[:] = 1.0
            deg = np.asarray(mat.sum(axis=1)).ravel()
            inv = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
            return (sp.diags(inv) @ mat).tocsr()

        if r in self_inv and dst_t == src_t:
            rows = np.concatenate([u - dst_s, v - src_s])
            cols = np.concatenate([v - src_s, u - dst_s])
            hops.append(_DirectedHop(f"r{r}_sym", src_t, dst_t, _norm_csr(rows, cols, nd, ns), r, 0))
        else:
            hops.append(_DirectedHop(f"r{r}p", src_t, dst_t, _norm_csr(u - dst_s, v - src_s, nd, ns), r, 1))
            hops.append(_DirectedHop(f"r{r}m", dst_t, src_t, _norm_csr(v - src_s, u - dst_s, ns, nd), r, -1))
    return hops


def _is_redundant_extension(seq: tuple[tuple[int, int, int, int], ...], nxt: _DirectedHop) -> bool:
    """Prune immediate inverse on homogeneous relations and back-to-back 2-hop cycle repeats (ABAB)."""
    if seq:
        last_rel, last_dir, last_src, last_dst = seq[-1]
        if last_src == last_dst and last_rel == nxt.rel_id and last_dir == -nxt.dir_id and nxt.dir_id != 0:
            return True
    if len(seq) >= 3:
        a, b, c = seq[-3], seq[-2], seq[-1]
        nxt_key = (nxt.rel_id, nxt.dir_id, nxt.src_type, nxt.dst_type)
        if a == c and b == nxt_key:
            return True
    return False


def build_label_channel_specs(data: PreparedH2SData, max_hops: int,
                              max_channels: int = 64,
                              prune_backtrack: bool = False) -> list[tuple[str, sp.csr_matrix]]:
    """Return deterministic list of `(path_name, M_p)` with `M_p` `[N_target, N_target]` and zero diagonal."""
    if max_hops < 1:
        return []
    target_tid = data.node_type_names.index(data.target_node_type)
    hops = _build_directed_hops(data)
    by_dst: dict[int, list[_DirectedHop]] = {}
    for h in hops:
        by_dst.setdefault(h.dst_type, []).append(h)

    # Expand prefixes starting at receiver `dst_type == target_tid` up to `max_hops`
    # Matrix product P_1 @ P_2 @ ... @ P_k has dst = P_1.dst (target_tid), src = P_k.src.
    frontier: list[tuple[str, int, sp.csr_matrix, tuple[tuple[int, int, int, int], ...]]] = []
    for h in by_dst.get(target_tid, ()):
        frontier.append((h.name, h.src_type, h.mat, ((h.rel_id, h.dir_id, h.src_type, h.dst_type),)))

    results: list[tuple[str, sp.csr_matrix]] = []
    for _depth in range(1, max_hops + 1):
        for name, src_t, mat, _seq in frontier:
            if src_t == target_tid:
                m = mat.copy()
                m.setdiag(0.0)
                m.eliminate_zeros()
                if m.nnz > 0:
                    results.append((name, m))
                    if len(results) >= max_channels:
                        return results
        if _depth == max_hops:
            break
        next_frontier: list[tuple[str, int, sp.csr_matrix, tuple[tuple[int, int, int, int], ...]]] = []
        for name, mid_t, mat, seq in frontier:
            # Next step multiplies on the right by a hop whose dst_type == mid_t
            for h in by_dst.get(mid_t, ()):
                if prune_backtrack and _is_redundant_extension(seq, h):
                    continue
                nxt_seq = seq + ((h.rel_id, h.dir_id, h.src_type, h.dst_type),)
                next_frontier.append((f"{name}>{h.name}", h.src_type, (mat @ h.mat).tocsr(), nxt_seq))
                if len(next_frontier) >= max_channels * 4:
                    break
            if len(next_frontier) >= max_channels * 4:
                break
        frontier = next_frontier
    return results


def count_label_channels(data: PreparedH2SData, max_hops: int, prune_backtrack: bool = False) -> int:
    return len(build_label_channel_specs(data, max_hops, prune_backtrack=prune_backtrack))


def compute_label_channels(data: PreparedH2SData, max_hops: int,
                           device: torch.device | str | None = None,
                           prune_backtrack: bool = False) -> torch.Tensor:
    """Compute `[N_target, P * C]` training-only meta-path label propagation channels."""
    specs = build_label_channel_specs(data, max_hops, prune_backtrack=prune_backtrack)
    n_target = int(data.target_y.size(0))
    c = int(data.num_classes)
    if not specs:
        return torch.zeros((n_target, 0), dtype=torch.float32, device=device)

    train_mask = data.target_train_mask.detach().cpu().numpy()
    y_cpu = data.target_y.detach().cpu()
    if data.is_multilabel:
        y_mat = y_cpu.numpy().astype(np.float32, copy=True)
    else:
        y_mat = np.zeros((n_target, c), dtype=np.float32)
        rows = np.nonzero(train_mask)[0]
        y_mat[rows, y_cpu.numpy().astype(np.int64)[rows]] = 1.0
    # Zero out every non-training row strictly
    y_mat[~train_mask] = 0.0

    # Ensure target_indices align cleanly with target_tid slice; map if needed
    start, end = data.node_slices[data.target_node_type]
    t_idx = data.target_indices.detach().cpu().numpy()
    if len(t_idx) == (end - start) and np.array_equal(t_idx, np.arange(start, end)):
        cols = [m @ y_mat for _, m in specs]
    else:
        # General fallback if target_indices is a subset/reordered slice
        local = t_idx - start
        y_slice = np.zeros((end - start, c), dtype=np.float32)
        y_slice[local] = y_mat
        cols = [(m @ y_slice)[local] for _, m in specs]
    stacked = np.concatenate(cols, axis=1).astype(np.float32, copy=False)
    out = torch.from_numpy(stacked)
    return out if device is None else out.to(device)
