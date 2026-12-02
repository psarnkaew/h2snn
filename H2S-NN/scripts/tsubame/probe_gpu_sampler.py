"""Card GS probe: CPU HGT sampler (PyG/torch_sparse, `H2SNN_LOADER_WORKERS` workers) vs the GPU sampler
(`H2SNN_GPU_SAMPLER=1`) on the real training loader of an H2GB NC dataset. Read-only; writes one JSON line.

    python scripts/tsubame/probe_gpu_sampler.py --dataset h-pokec --method gcn --batch 256 --batches 64 [--root data]

Run it twice in one job, once per mode (the env vars are read at import). Reports seconds per batch (after 4
warm-up batches), mean sampled nodes per type and edges per relation, and peak GPU memory.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", default="gcn")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--root", default="data")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from src.baselines.minibatch import LOADER_WORKERS, h2gb_sample_sizes, hgt_loader
    from src.data.h2gb_nc import ALL_H2GB_NC_SPECS, load_h2gb_nc

    torch.manual_seed(args.seed)
    t0 = time.time()
    data = load_h2gb_nc(args.dataset, args.root, seed=args.seed)
    load_s = time.time() - t0
    target = ALL_H2GB_NC_SPECS[args.dataset].target_node_type
    fanout = h2gb_sample_sizes(args.method, args.dataset, data.node_types)
    gpu = os.environ.get("H2SNN_GPU_SAMPLER", "0") == "1"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    loader = hgt_loader(data, fanout, target, "train", args.batch, shuffle=True, steps=args.batches + 4)
    build_s = time.time() - t0

    times, nodes, edges = [], {}, {}
    for i in range(args.batches + 4):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.time()
        batch = next(loader)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.time() - t
        if i < 4:
            continue
        times.append(dt)
        for nt in batch.node_types:
            nodes.setdefault(nt, []).append(int(batch[nt].num_nodes or 0))
        for et in batch.edge_types:
            edges.setdefault("__".join(et), []).append(int(batch[et].edge_index.size(1)))
    out = {
        "dataset": args.dataset, "method": args.method, "batch": args.batch, "batches": args.batches,
        "mode": "gpu" if gpu else f"cpu_{LOADER_WORKERS}w", "load_s": round(load_s, 1), "build_s": round(build_s, 1),
        "s_per_batch_mean": round(statistics.mean(times), 4), "s_per_batch_median": round(statistics.median(times), 4),
        "fanout": {k: list(v) for k, v in fanout.items()},
        "nodes_mean": {k: round(statistics.mean(v), 1) for k, v in nodes.items()},
        "edges_mean": {k: round(statistics.mean(v), 1) for k, v in edges.items()},
        "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
    }
    print("PROBE " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
