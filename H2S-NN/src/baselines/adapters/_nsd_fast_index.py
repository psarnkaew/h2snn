"""Card SI (ops 2026-12-03): a vectorised `compute_left_right_map_index` for NSD's vendor code, same output.

NSD's `lib/laplace.py:312-343` builds the map index with two Python loops over every edge and `.item()` per endpoint
(about 8 host syncs per edge on a CUDA `edge_index`). `LaplacianBuilder.__init__` (`models/laplacian_builders.py:37-38`)
calls it twice, and in mini-batch the builder is rebuilt for every batch (`SheafDiffusion.update_edge_index`), so
on the H2GB graphs it dominates a step. HetSheaf's authors replaced the same function by a sorted-key lookup in their
copy (`hetsheaf/models/sheaf_gnn/lib/laplace.py`); this module does the same for NSD with the **same output**:

* `left_index`: the edges kept, in edge order (all edges with `full_matrix`, else those with source < target);
* `right_index`: for each kept edge `(s, t)`, the index of edge `(t, s)`; when a pair occurs more than once the
  dict in the original keeps the **last** occurrence, so the last one is taken here too (stable sort, right bisect);
  a missing reverse edge raises `KeyError` as the dict lookup does;
* `new_edge_index`: the kept edges; the original asserts are kept.

`vendor/` is unchanged; `install()` replaces the attribute on the loaded `lib.laplace` module (the builders call it
as `lap.compute_left_right_map_index`). Nothing random is consumed, so training is bit-identical.
"""

from __future__ import annotations

import sys

import torch

_original = None


def compute_left_right_map_index(edge_index: torch.Tensor, full_matrix: bool = False):
    num_edges = edge_index.size(1)
    device = edge_index.device
    src, dst = edge_index[0].long(), edge_index[1].long()
    n = int(edge_index.max()) + 1 if num_edges else 1
    key = src * n + dst
    order = torch.argsort(key, stable=True)
    sorted_key = key[order]
    keep = torch.ones(num_edges, dtype=torch.bool, device=device) if full_matrix else src < dst
    left_index = keep.nonzero(as_tuple=True)[0]
    reverse = dst[left_index] * n + src[left_index]
    pos = torch.searchsorted(sorted_key, reverse, right=True) - 1
    found = (pos >= 0) & (sorted_key[pos.clamp_min(0)] == reverse)
    if not bool(found.all()):
        bad = int(left_index[~found][0])
        raise KeyError((int(dst[bad]), int(src[bad])))
    right_index = order[pos]
    left_right_index = torch.vstack([left_index, right_index])
    new_edge_index = torch.vstack([src[left_index], dst[left_index]]).to(edge_index.dtype)
    if full_matrix:
        assert left_index.numel() == num_edges
    else:
        assert left_index.numel() == num_edges // 2
    return left_right_index, new_edge_index


def install() -> None:
    """Point the loaded NSD `lib.laplace` module at the vectorised function (idempotent)."""
    global _original
    module = sys.modules.get("lib.laplace")
    if module is None or not hasattr(module, "compute_left_right_map_index"):
        return
    if module.compute_left_right_map_index is not compute_left_right_map_index:
        _original = module.compute_left_right_map_index
        module.compute_left_right_map_index = compute_left_right_map_index


def original():
    """The vendor function as loaded before `install()` (for the equality check)."""
    return _original
