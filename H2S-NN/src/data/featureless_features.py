"""Card V4-S (`model.featureless_init: structural_d3`): fixed structural input for featureless node types.

`structural_features` is win-plan card D's D3 function (`wp-d` 2cfef35, `src/data/featureless_features.py`),
copied unchanged: every node gets `[log1p count per (relation, direction) | fraction of its distinct neighbours
per node type | log1p distinct degree]`, each column z-scored over all nodes. It is a deterministic function of
the edge set it is given; the model passes the graph it propagates on (node classification: the fact graph; link
prediction: the training message graph only, so no validation or test edge enters).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch


def _zscore(a: np.ndarray) -> np.ndarray:
    mu = a.mean(axis=0, keepdims=True)
    sd = a.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return ((a - mu) / sd).astype(np.float32)


def structural_dim(num_relations: int, num_node_types: int) -> int:
    """Width of the D3 vector: 2R + T + 1."""
    return 2 * num_relations + num_node_types + 1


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
