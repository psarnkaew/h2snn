"""AI4 coverage probe: for each tuned baseline on IEEE-CIS-G NC, does the class weight (1, 5) reach the loss it uses?

    python scripts/diagnostics/probe_ai4_coverage.py [method ...]

Runs `campaign.fit_cell` in process for one epoch at the smallest grid point of each method's search space (batch 256),
with `torch.nn.functional.cross_entropy` and `nll_loss` wrapped to record every call: its `weight` argument, the
batch size of the scores, and whether it ran in training mode (`torch.is_grad_enabled()`). Prints one line per
method: calls with grad (training) split into weighted with weight == [1, 5] and unweighted. A method that bypasses
the rule shows unweighted training calls or none at all. Writes nothing; the run is not a result.
"""

from __future__ import annotations

import sys
import time
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

METHODS = ["chebnetii", "nsd", "csnn", "sehgnn", "hinormer", "pshgcn", "hetero2net", "h2sgnn", "hetsheaf"]
EXPECTED = (1.0, 5.0)
calls: Counter = Counter()


def _wrap(name: str):
    original = getattr(F, name)

    def wrapper(*args, **kwargs):
        weight = kwargs.get("weight")
        if weight is None and len(args) > 2 and name == "cross_entropy":
            weight = args[2]
        if torch.is_grad_enabled():
            key = ("weighted" if weight is not None and tuple(float(x) for x in weight.flatten()) == EXPECTED
                   else "WEIGHT-OTHER" if weight is not None else "UNWEIGHTED", name)
            calls[key] += 1
        return original(*args, **kwargs)

    setattr(F, name, wrapper)


def main() -> None:
    from src.baselines import campaign
    from src.baselines.registry import get_adapter

    for name in ("cross_entropy", "nll_loss"):
        _wrap(name)
    methods = sys.argv[1:] or METHODS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for method in methods:
        calls.clear()
        t0 = time.time()
        adapter = get_adapter(method)
        space = adapter.search_space("node_classification", "ieee-cis-g")
        params = {k: campaign.smallest_grid_point(v) for k, v in space.items()}
        params["batch_size"] = 256
        raw = {"model": method, "task": "node_classification", "dataset": "ieee-cis-g", "seed": 0, "run_index": 0,
               "epochs": 1, "patience": 40}
        status = "ok"
        try:
            campaign.fit_cell(raw, params, source="tuned", device=device)
        except Exception as exc:  # noqa: BLE001 - a probe reports and goes on
            status = f"ERROR {type(exc).__name__}: {str(exc)[:120]}"
            traceback.print_exc(limit=3)
        total = sum(calls.values())
        summary = ", ".join(f"{k[0]}:{k[1]}={v}" for k, v in sorted(calls.items())) or "no cross_entropy/nll_loss call"
        verdict = ("COVERED" if calls and all(k[0] == "weighted" for k in calls) else
                   "NOT COVERED" if calls else "NO LOSS CALL SEEN")
        print(f"PROBE {method:11s} {verdict:17s} {summary} (training calls {total}, {time.time() - t0:.0f}s) {status}",
              flush=True)


if __name__ == "__main__":
    main()
