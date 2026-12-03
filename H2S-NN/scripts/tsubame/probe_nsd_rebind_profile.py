"""Card SI probe 2: cProfile one NSD Laplacian rebind on a real H-Pokec batch, and check which map-index function
the model's builder and weight learners actually call.  python scripts/tsubame/probe_nsd_rebind_profile.py"""

from __future__ import annotations

import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402


class P(dict):
    source = "probe"


def main() -> None:
    dev = torch.device("cuda")
    from src.baselines.adapters import _nsd_fast_index as fast
    from src.baselines.adapters import nsd
    from src.baselines.minibatch import (CLASS_C_REFERENCE_METHOD, h2gb_input_dims, h2gb_sample_sizes,
                                         hgb_homogeneous_batch, hgt_loader)
    from src.baselines.runtime import pushd_sys_path
    from src.data.h2gb_nc import ALL_H2GB_NC_SPECS, load_h2gb_nc

    torch.manual_seed(0)
    ds = sys.argv[1] if len(sys.argv) > 1 else "h-pokec"
    data = load_h2gb_nc(ds, "data", seed=0)
    target = ALL_H2GB_NC_SPECS[ds].target_node_type
    node_types, counts, dims = h2gb_input_dims(data)
    fanout = h2gb_sample_sizes(CLASS_C_REFERENCE_METHOD, ds, node_types)
    model = nsd.build_h2gb_model(dims, 2, P(d=3, batch_size=1024, sheaf_model="DiagSheaf", layers=2), dev).to(dev)
    builder_lap = type(model.sheaf.laplacian_builder).__init__.__globals__["lap"]
    print("builder lap module:", builder_lap.__name__, "patched:",
          builder_lap.compute_left_right_map_index is fast.compute_left_right_map_index, flush=True)
    learners = getattr(model.sheaf, "weight_learners", [])
    print("weight learners:", len(learners), flush=True)
    loader = hgt_loader(data, fanout, target, "train", 1024, shuffle=True, steps=2)
    batch = next(loader)
    _, ei, _ = hgb_homogeneous_batch(batch, node_types)
    ei = ei.to(dev)
    n = sum(int(c) for c in [batch[t].num_nodes for t in node_types])
    ei = ei[:, ei[0] != ei[1]]
    for label in ("first", "second"):
        prof = cProfile.Profile()
        torch.cuda.synchronize(); t = time.time()
        with pushd_sys_path(nsd.VENDOR):
            prof.enable()
            nsd._rebind_graph(model.sheaf, ei, n)
            prof.disable()
        torch.cuda.synchronize()
        print(f"rebind {label}: {time.time() - t:.2f} s, edges {ei.size(1)}, nodes {n}", flush=True)
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(18)
        print(s.getvalue(), flush=True)


if __name__ == "__main__":
    main()
