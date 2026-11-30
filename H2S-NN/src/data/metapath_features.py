"""Win-plan card MPF: SeHGNN-style meta-path pre-propagated feature input (`data.metapath_feature_hops`).

For every node-type meta-path ``target -> t1 [-> t2]`` of 1..hops hops (card D's
`metapath_sequences` over the row-normalised, binary, undirected type adjacency `_type_operators`),
the end type's input features are propagated to the target type: ``P[target,t1] @ ... @ X_end``,
i.e. the mean over the path's end nodes. One block per meta-path, [n_target, width of the end type].

Featureless end types: the input the model already uses is propagated. On ACM/DBLP/IMDB the
featureless types (no raw features; the model gives them free per-node embeddings) are skipped, so
only meta-paths that end in a featured type form a block. On an all-featureless graph with card D's
fixed features (`model.featureless_input: structural*`) those features count as the type's input.
A graph where no meta-path reaches a featured type raises.

Features only: no label enters (labels stay card D's `data.label_input_hops`).
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch

from src.data.featureless_features import _propagate, _type_operators, metapath_sequences


def build_metapath_features(
    raw_x: torch.Tensor, feature_dims: dict[str, int], edge_index: torch.Tensor,
    node_slices: dict[str, tuple[int, int]], node_type_names: tuple[str, ...], target_node_type: str,
    hops: int, cache_dir: str = "", cache_key: str = "",
) -> tuple[tuple[torch.Tensor, ...], tuple[str, ...], dict[str, float]]:
    """Blocks (one float32 [n_target, w] tensor per kept meta-path), their names ("paper-author-paper")
    and info (seconds, counts)."""
    if hops < 1:
        raise ValueError(f"metapath_feature_hops must be >= 1, got {hops}.")
    cache_path = None
    if cache_dir:
        widths = ",".join(f"{n}:{feature_dims.get(n, 0)}" for n in node_type_names)
        digest = hashlib.sha1(raw_x.numpy().tobytes()).hexdigest()[:12]
        tag = f"mpf|{cache_key}|{target_node_type}|{hops}|{widths}|{digest}"
        cache_path = Path(cache_dir) / f"metapath_{hashlib.sha1(tag.encode()).hexdigest()[:16]}.pt"
        if cache_path.exists():
            blob = torch.load(cache_path, weights_only=False)
            return tuple(blob["blocks"]), tuple(blob["names"]), dict(blob["info"], cached=1.0)
    t0 = time.time()
    ops = _type_operators(edge_index, node_slices, node_type_names)
    tid = node_type_names.index(target_node_type)
    seqs = metapath_sequences(ops, tid, hops)
    blocks, names, skipped = [], [], 0
    for seq in seqs:
        end = node_type_names[seq[-1]]
        width = int(feature_dims.get(end, 0))
        if width == 0:  # featureless end type: skipped (see module docstring)
            skipped += 1
            continue
        s, e = node_slices[end]
        end_x = raw_x[s:e, :width].numpy().astype(np.float32)
        blocks.append(torch.from_numpy(np.ascontiguousarray(_propagate(ops, seq, end_x), dtype=np.float32)))
        names.append("-".join(node_type_names[t] for t in seq))
    if not blocks:
        raise ValueError(
            f"data.metapath_feature_hops={hops}: no meta-path from {target_node_type!r} ends in a node "
            "type with input features (all-featureless graph: set model.featureless_input to a "
            "card D 'structural*' mode first).")
    info = {"seconds": time.time() - t0, "metapaths": float(len(blocks)), "skipped_featureless": float(skipped),
            "total_width": float(sum(b.size(1) for b in blocks))}
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
        torch.save({"blocks": list(blocks), "names": list(names), "info": info}, tmp)
        os.replace(tmp, cache_path)
    return tuple(blocks), tuple(names), info
