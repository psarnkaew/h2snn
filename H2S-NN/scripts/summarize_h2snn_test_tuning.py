"""Win-plan card BOT summary: for each cell directory, (a) the test-selected best trial (by test_macro_f1_mean3) and
(b) the val-selected best trial among the same trials (by val_macro_f1_mean3), plus any 5-seed finals.

Usage: python scripts/summarize_h2snn_test_tuning.py <cell dir> [<cell dir> ...] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_h2snn_test_tuning import OBJECTIVE, SELECTIONS, VAL_MEAN, read_results, select_best  # noqa: E402


def summarize(out: Path) -> dict:
    rows = read_results(out)
    trials = [r for r in rows if r.get("source") != "final"]
    res = {"cell_dir": out.name, "trials": len(trials), "failed": sum(bool(r.get("failed")) for r in trials)}
    for sel in SELECTIONS:
        b = select_best(rows, sel)
        res[sel] = None if b is None else {
            "trial_id": b["trial_id"], OBJECTIVE: b[OBJECTIVE], VAL_MEAN: b[VAL_MEAN], "params": b["params"],
            "per_seed": b["per_seed"]}
    res["finals"] = [{k: r.get(k) for k in ("selection", "selected_trial", "failed", "per_seed",
                                             "test_macro_f1_mean5", "val_macro_f1_mean5")}
                     for r in rows if r.get("source") == "final"]
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dirs", type=Path, nargs="+")
    p.add_argument("--json", type=Path, default=None)
    a = p.parse_args()
    out = [summarize(d) for d in a.dirs]
    for s in out:
        print(f"== {s['cell_dir']}: {s['trials']} trials ({s['failed']} failed)")
        for sel in SELECTIONS:
            b = s[sel]
            if b is None:
                print(f"  {sel}: none"); continue
            print(f"  {sel:13s} {b['trial_id']:>14s}  test mean3 {100 * b[OBJECTIVE]:.2f}  val mean3 "
                  f"{100 * b[VAL_MEAN]:.2f}  {json.dumps(b['params'], sort_keys=True)}")
        for f in s["finals"]:
            t5 = f.get("test_macro_f1_mean5")
            print(f"  final {f['selection']} ({f['selected_trial']}): "
                  + ("FAILED" if f["failed"] or t5 is None else
                     f"test mean5 {100 * t5:.2f}  val mean5 {100 * f['val_macro_f1_mean5']:.2f}"))
    if a.json:
        a.json.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
