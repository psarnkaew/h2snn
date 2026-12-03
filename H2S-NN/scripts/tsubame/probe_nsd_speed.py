"""Card SI probe: why NSD is slow on the H2GB NC graphs, and whether the vectorised map index fixes it.

    python scripts/tsubame/probe_nsd_speed.py --dataset h-pokec [--root data] [--steps 4]

1. On real training batches (HGB reduction, self-loops removed, as `nsd.h2gb_forward`): the vendor
   `compute_left_right_map_index` and the vectorised one, `full_matrix` True and False: seconds and `torch.equal`.
2. NSD training steps at two configurations seen in W&B (d 3 / B 1024 DiagSheaf; d 5 / B 32 BundleSheaf
   householder): seconds per phase (sample, rebind, forward, backward), with the vendor function and the vectorised one.
Writes `PROBE {...}` lines. No training state is saved.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402


class P(dict):
    source = "probe"


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--steps", type=int, default=4)
    args = ap.parse_args()
    dev = torch.device("cuda")

    from src.baselines.adapters import _nsd_fast_index as fast
    from src.baselines.adapters import nsd
    from src.baselines.minibatch import (CLASS_C_REFERENCE_METHOD, batch_type_inputs, h2gb_input_dims,
                                         h2gb_sample_sizes, hgb_homogeneous_batch, hgt_loader)
    from src.baselines.runtime import pushd_sys_path
    from src.data.h2gb_nc import ALL_H2GB_NC_SPECS, load_h2gb_nc

    torch.manual_seed(0)
    data = load_h2gb_nc(args.dataset, args.root, seed=0)
    target = ALL_H2GB_NC_SPECS[args.dataset].target_node_type
    node_types, counts, dims = h2gb_input_dims(data)
    fanout = h2gb_sample_sizes(CLASS_C_REFERENCE_METHOD, args.dataset, node_types)
    labels = data[target].y.long()
    num_classes = int(labels.max()) + 1

    with pushd_sys_path(nsd.VENDOR):
        import lib.laplace as lap  # type: ignore[import-not-found]
    vendor_fn = lap.compute_left_right_map_index

    # ---- 1. equality and time of the map index on real batches
    loader = hgt_loader(data, fanout, target, "train", 256, shuffle=True, steps=3)
    for i in range(3):
        batch = next(loader)
        _, ei, _ = hgb_homogeneous_batch(batch, node_types)
        ei = ei[:, ei[0] != ei[1]].to(dev)
        rec = {"dataset": args.dataset, "batch": i, "edges": int(ei.size(1))}
        for full in (True, False):
            sync(); t = time.time(); a = vendor_fn(ei, full_matrix=full); sync(); tv = time.time() - t
            sync(); t = time.time(); b = fast.compute_left_right_map_index(ei, full_matrix=full); sync(); tf = time.time() - t
            same = all(torch.equal(x, y) for x, y in zip(a, b))
            rec[f"full={full}"] = {"vendor_s": round(tv, 3), "fast_s": round(tf, 4), "equal": same}
        print("PROBE " + json.dumps(rec), flush=True)

    # ---- 2. training steps, vendor vs vectorised
    configs = [
        {"d": 3, "batch_size": 1024, "sheaf_model": "DiagSheaf", "hidden_channels": 32, "layers": 2},
        {"d": 5, "batch_size": 32, "sheaf_model": "BundleSheaf", "orth": "householder", "hidden_channels": 64,
         "layers": 4},
    ]
    for cfg in configs:
        for mode in ("fast", "vendor"):
            lap.compute_left_right_map_index = fast.compute_left_right_map_index if mode == "fast" else vendor_fn
            params = P(cfg, lr=1e-3)
            model = nsd.build_h2gb_model(dims, num_classes, params, dev).to(dev)
            # build_h2gb_model calls install(); force the mode under test again
            lap.compute_left_right_map_index = fast.compute_left_right_map_index if mode == "fast" else vendor_fn
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            loader = hgt_loader(data, fanout, target, "train", cfg["batch_size"], shuffle=True,
                                steps=args.steps + 1)
            phases = {"sample": [], "rebind": [], "forward": [], "backward": [], "nodes": [], "edges": []}
            for step in range(args.steps + 1):
                t0 = time.time(); batch = next(loader); t1 = time.time()
                inputs = [x.to(dev) for x in batch_type_inputs(batch, node_types, counts)]
                _, ei, offsets = hgb_homogeneous_batch(batch, node_types)
                ei = ei.to(dev); n = sum(x.size(0) for x in inputs)
                sync(); t2 = time.time()
                with pushd_sys_path(nsd.VENDOR):
                    nsd._rebind_graph(model.sheaf, ei[:, ei[0] != ei[1]], n)
                sync(); t3 = time.time()
                out = model(inputs)
                start = offsets[target][0]
                logits = out[start:start + int(batch[target].batch_size)]
                ids = batch[target].n_id[:int(batch[target].batch_size)]
                loss = torch.nn.functional.cross_entropy(logits, labels[ids].to(dev))
                sync(); t4 = time.time()
                opt.zero_grad(); loss.backward(); opt.step()
                sync(); t5 = time.time()
                if step == 0:
                    continue  # warm-up
                for k, v in zip(("sample", "rebind", "forward", "backward"), (t1 - t0, t3 - t2, t4 - t3, t5 - t4)):
                    phases[k].append(v)
                phases["nodes"].append(n)
                phases["edges"].append(int(ei.size(1)))
                if mode == "vendor" and step >= 2:
                    break  # the vendor path is slow; 2 timed steps are enough
            rec = {"dataset": args.dataset, "config": cfg, "mode": mode,
                   **{k: round(sum(v) / len(v), 3) for k, v in phases.items() if v},
                   "steps_timed": len(phases["sample"]),
                   "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            print("PROBE " + json.dumps(rec), flush=True)
            del model, opt, loader
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
