"""GPU HGT sampling for the H2GB node-classification loaders (card GS, ops 2026-12-03; author: "try GPU sampling").

`GpuHGTSampler` replaces PyG's `HGTSampler` inside H2GB's `HGTLoader` when `H2SNN_GPU_SAMPLER=1`. It keeps the CSC
graph on the GPU and reproduces torch_sparse 0.6.18 `hgt_sample_cpu` (`csrc/cpu/hgt_sample_cpu.cpp`) with tensor ops:

* the input nodes are the first nodes of their type; their neighbours enter the budget (`update_budget_`);
* budget update: for every relation whose destination type is the type of the new nodes, each new node `w` adds
  `1 / deg(w)` to every in-neighbour not yet sampled; a node with more than `MAX_NEIGHBORS` (50) in-neighbours instead
  draws 50 of them uniformly without replacement and adds `1 / 50` to each;
* per hop and per type: `num_samples[type][hop]` nodes drawn without replacement with probability proportional to
  budget² (torch `multinomial` without replacement in the C++ code; here the equivalent Gumbel top-k); all of the
  budget when it holds no more nodes than that; the drawn nodes leave the budget and are appended to the type's nodes;
  the budget is updated from them except after the last hop;
* the adjacency among the sampled nodes: for every relation and every sampled destination node, its in-neighbours
  that were sampled (a node with more than 50 in-neighbours: a fresh uniform 50 of them); the edge id kept is the
  C++ code's (`col_start + j`, `j` the position in the 50-subset, for a node above 50 -- a torch_sparse quirk kept so
  `e_id` means the same thing).

Same distribution as the CPU sampler, not the same draws (different generator). The output goes back to the CPU, so
PyG's `filter_hetero_data`, the features and the batch format are unchanged. Workers must be 0 (CUDA in the main
process only); `hgt_loader` sets that.
"""

from __future__ import annotations

import os
from typing import Any

import torch

MAX_NEIGHBORS = 50

#: GPU copies of a graph's CSC, keyed by the address of the CPU `row` tensors (train/val/test loaders of one graph
#: share one copy; a shallow copy of `data` shares the edge tensors, so the B1a subset loader shares it too).
_CSC_CACHE: dict[tuple, tuple[dict, dict]] = {}


def enabled() -> bool:
    return os.environ.get("H2SNN_GPU_SAMPLER", "0") == "1"


def _segments(starts: torch.Tensor, counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(segment id, absolute position) of every element of the segments `[start, start + count)`."""
    total = int(counts.sum())
    seg = torch.repeat_interleave(torch.arange(counts.numel(), device=counts.device), counts, output_size=total)
    first = torch.cumsum(counts, 0) - counts
    offset = torch.arange(total, device=counts.device) - first[seg]
    return seg, starts[seg] + offset


def _subset_without_replacement(deg: torch.Tensor, k: int) -> torch.Tensor:
    """`[n, k]` positions in `[0, deg_i)`, `k` distinct per row, uniform over the k-subsets (`deg_i > k`).
    Duplicates are redrawn until none remain; the procedure is invariant under relabelling of a row's population,
    so the resulting set is a uniform k-subset (as Floyd's algorithm in the C++ `choice`)."""
    n = deg.numel()
    pos = (torch.rand(n, k, device=deg.device) * deg[:, None]).long().clamp_max_(deg[:, None] - 1)
    while True:
        pos, _ = torch.sort(pos, dim=1)
        dup = torch.zeros_like(pos, dtype=torch.bool)
        dup[:, 1:] = pos[:, 1:] == pos[:, :-1]
        if not bool(dup.any()):
            return pos
        rows = dup.nonzero(as_tuple=True)[0]
        redraw = (torch.rand(rows.numel(), device=deg.device) * deg[rows]).long().clamp_max_(deg[rows] - 1)
        pos[dup] = redraw


class GpuHGTSampler:
    """Drop-in for PyG's `HGTSampler` (`sample_from_nodes`, `edge_permutation`), built from the CPU sampler."""

    def __init__(self, cpu_sampler: Any, device: torch.device) -> None:
        self.device = device
        self.node_types = cpu_sampler.node_types
        self.edge_types = cpu_sampler.edge_types
        self.num_samples = cpu_sampler.num_samples
        self.num_hops = cpu_sampler.num_hops
        self.perm = cpu_sampler.perm
        self.to_edge_type = cpu_sampler.to_edge_type
        key = tuple(sorted((rel, t.data_ptr(), t.numel()) for rel, t in cpu_sampler.row_dict.items()))
        if key not in _CSC_CACHE:
            _CSC_CACHE[key] = ({rel: t.to(device) for rel, t in cpu_sampler.colptr_dict.items()},
                               {rel: t.to(device) for rel, t in cpu_sampler.row_dict.items()})
        self.colptr, self.row = _CSC_CACHE[key]
        # (rel, src type, dst type) per relation; number of nodes per type from the colptr / row sizes
        self.rels = [(rel, self.to_edge_type[rel][0], self.to_edge_type[rel][2]) for rel in self.colptr]
        self.num_nodes: dict[str, int] = {}
        for rel, src, dst in self.rels:
            self.num_nodes[dst] = max(self.num_nodes.get(dst, 0), self.colptr[rel].numel() - 1)

    def set_num_nodes(self, num_nodes: dict[str, int]) -> None:
        self.num_nodes.update({k: int(v) for k, v in num_nodes.items()})

    @property
    def edge_permutation(self) -> Any:
        return self.perm

    # ---------------------------------------------------------------------------------------------------------------
    def _update_budget(self, budget: dict, sampled: dict, node_type: str, new: torch.Tensor) -> None:
        if new.numel() == 0:
            return
        for rel, src, dst in self.rels:
            if dst != node_type:
                continue
            colptr, row = self.colptr[rel], self.row[rel]
            start = colptr[new]
            deg = colptr[new + 1] - start
            low = (deg > 0) & (deg <= MAX_NEIGHBORS)
            values, weights = [], []
            if bool(low.any()):
                seg, pos = _segments(start[low], deg[low])
                values.append(row[pos])
                weights.append((1.0 / deg[low].float())[seg])
            high = deg > MAX_NEIGHBORS
            if bool(high.any()):
                sub = _subset_without_replacement(deg[high], MAX_NEIGHBORS)
                v = row[(start[high][:, None] + sub).reshape(-1)]
                values.append(v)
                weights.append(torch.full((v.numel(),), 1.0 / MAX_NEIGHBORS, device=self.device))
            if not values:
                continue
            v, w = torch.cat(values), torch.cat(weights)
            keep = ~sampled[src][v]
            budget[src].index_add_(0, v[keep], w[keep])

    def _draw(self, budget_t: torch.Tensor, n: int) -> torch.Tensor:
        cand = (budget_t > 0).nonzero(as_tuple=True)[0]
        if n <= 0 or cand.numel() == 0:
            return cand[:0]
        if n >= cand.numel():
            return cand
        b = budget_t[cand]
        u = torch.rand(cand.numel(), device=self.device).clamp_min_(1e-20)
        keys = 2.0 * torch.log(b) - torch.log(-torch.log(u))  # Gumbel top-k on log(budget²)
        return cand[torch.topk(keys, n, sorted=True).indices]

    # ---------------------------------------------------------------------------------------------------------------
    def sample_from_nodes(self, inputs: Any) -> Any:
        from torch_geometric.sampler import HeteroSamplerOutput

        dev = self.device
        types = list(self.num_samples)
        for t in types:
            self.num_nodes.setdefault(t, 0)
        sampled = {t: torch.zeros(self.num_nodes[t], dtype=torch.bool, device=dev) for t in types}
        local = {t: torch.full((self.num_nodes[t],), -1, dtype=torch.long, device=dev) for t in types}
        budget = {t: torch.zeros(self.num_nodes[t], dtype=torch.float32, device=dev) for t in types}
        nodes: dict[str, list[torch.Tensor]] = {t: [] for t in types}
        count = {t: 0 for t in types}

        def add(t: str, new: torch.Tensor) -> None:
            if new.numel() == 0:
                return
            local[t][new] = torch.arange(count[t], count[t] + new.numel(), device=dev)
            sampled[t][new] = True
            budget[t][new] = 0.0
            nodes[t].append(new)
            count[t] += new.numel()

        seeds = inputs.node.to(dev)
        add(inputs.input_type, seeds)
        self._update_budget(budget, sampled, inputs.input_type, seeds)
        for ell in range(self.num_hops):
            new = {t: self._draw(budget[t], int(self.num_samples[t][ell])) for t in types}
            for t in types:
                add(t, new[t])
            if ell < self.num_hops - 1:
                for t in types:
                    self._update_budget(budget, sampled, t, new[t])

        out_node = {t: torch.cat(v) for t, v in nodes.items() if v}
        out_row, out_col, out_edge = {}, {}, {}
        for rel, src, dst in self.rels:
            et = self.to_edge_type[rel]
            dst_nodes = out_node.get(dst)
            if dst_nodes is None or src not in out_node:
                empty = torch.empty(0, dtype=torch.long)
                out_row[et], out_col[et], out_edge[et] = empty, empty, empty
                continue
            colptr, row = self.colptr[rel], self.row[rel]
            start = colptr[dst_nodes]
            deg = colptr[dst_nodes + 1] - start
            idx = torch.arange(dst_nodes.numel(), device=dev)
            rows, cols, edges = [], [], []
            low = (deg > 0) & (deg <= MAX_NEIGHBORS)
            if bool(low.any()):
                seg, pos = _segments(start[low], deg[low])
                v = row[pos]
                keep = sampled[src][v]
                rows.append(local[src][v[keep]])
                cols.append(idx[low][seg][keep])
                edges.append(pos[keep])
            high = deg > MAX_NEIGHBORS
            if bool(high.any()):
                sub = _subset_without_replacement(deg[high], MAX_NEIGHBORS)
                v = row[start[high][:, None] + sub]
                keep = sampled[src][v]
                j = torch.arange(MAX_NEIGHBORS, device=dev).expand_as(sub)
                rows.append(local[src][v[keep]])
                cols.append(idx[high][:, None].expand_as(sub)[keep])
                edges.append((start[high][:, None] + j)[keep])  # torch_sparse 0.6.18 quirk (see module doc)
            if rows:
                r, c, e = torch.cat(rows), torch.cat(cols), torch.cat(edges)
                order = torch.sort(c, stable=True).indices
                r, c, e = r[order], c[order], e[order]
            else:
                r = c = e = torch.empty(0, dtype=torch.long, device=dev)
            out_row[et], out_col[et], out_edge[et] = r.cpu(), c.cpu(), e.cpu()

        return HeteroSamplerOutput(node={t: v.cpu() for t, v in out_node.items()}, row=out_row, col=out_col,
                                   edge=out_edge, batch=None, metadata=(inputs.input_id, inputs.time))


def install(hgt_loader_obj: Any, data: Any) -> None:
    """Swap the PyG `HGTLoader`'s sampler for the GPU one (node counts from `data`)."""
    device = torch.device("cuda")
    gpu = GpuHGTSampler(hgt_loader_obj.node_sampler, device)
    gpu.set_num_nodes({t: data[t].num_nodes for t in data.node_types})
    hgt_loader_obj.node_sampler = gpu
