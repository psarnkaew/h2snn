"""Phase A4. Validation S5 checkpoints, retrospective oracle and diagnostic test comparisons."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v72_phase_a2 import build_arms, _eval_checkpoint_diagnostics
from src.configs.config import TrainConfig

# Fixed snapshot of paper/ijcai27/h2snn_ijcai27_v3b.tex, in percent.
BASELINES = {
    "acm": ("H2SGNN", 94.47, 0.25, "Macro-F1", "tab:node-cls"),
    "dblp": ("PSHGCN", 95.27, 0.13, "Macro-F1", "tab:node-cls"),
    "imdb": ("SeHGNN", 67.11, 0.25, "Macro-F1", "tab:node-cls"),
    "imdb-ma": ("MAGNN", 81.50, 12.80, "ROC-AUC (random negatives)", "tab:link-pred"),
}
DEFAULT_ARMS = ("D1", "D2", "D3", "D4")
# Anchor, gate, clean restriction maps. G1 and G4 isolate node dependence.
DESIGN = {
    "D1": ("B7", "node", False), "D2": ("B0", "legacy", True),
    "D3": ("B7", "legacy", True), "D4": ("B7", "node", True),
    "G1": ("B7", "global", False), "G4": ("B7", "global", True),
    "B0": ("B0", "legacy", False), "B7": ("B7", "legacy", False),
}


def build_a4_arms(cell: str, data_root: str) -> dict[str, dict[str, Any]]:
    anchors = dict(build_arms(cell, data_root))
    configs = {}
    for name, (anchor, mode, clean) in DESIGN.items():
        cfg = copy.deepcopy(anchors[anchor])
        cfg["model"].update(explicit_residual_gate_mode=mode, explicit_clean_geometry=clean)
        resolved = TrainConfig.from_dict(copy.deepcopy(cfg))
        if (resolved.checkpoint_smoothing, resolved.checkpoint_tie_break) != (5, "none"):
            raise ValueError("A4 requires the original validation S5 checkpoint policy")
        configs[name] = cfg
    return configs


def summarize(cell, arm, rows, refs):
    method, score, sd, metric, table = BASELINES[cell]
    rec = dict(cell=cell, arm=arm, ok=len(rows), total=len(rows), per_seed=rows,
               checkpoint="validation Macro-F1 S5, first maximum", purpose="diagnostic",
               best_sota_baseline=dict(method=method, mean_pct=score, sd_pct=sd, metric=metric,
                                       source=f"h2snn_ijcai27_v3b.tex#{table}"),
               seconds=sum(row["seconds"] for row in rows.values()))
    for tag, key in (("test", "test_f1"), ("val", "val_f1"), ("oracle", "oracle_test_f1"),
                     ("regret", "epoch_regret"), ("delta_face", "delta_face_knockout")):
        values = [row[key] for row in rows.values()]
        rec[tag + "_mean"] = statistics.mean(values)
        rec[tag + "_std"] = statistics.stdev(values) if len(values) > 1 else None
    rec["gap_vs_best_sota_pp"] = 100 * rec["test_mean"] - score
    for ref, other in refs.items():
        if other["cell"] != cell or other["arm"] != ref:
            raise ValueError(f"Mismatched reference {cell} {ref}")
        if ref == arm or not rows.keys() <= other["per_seed"].keys():
            continue
        diffs = [v["test_f1"] - other["per_seed"][s]["test_f1"] for s, v in rows.items()]
        rec["paired_delta_vs_" + ref] = statistics.mean(diffs)
        rec["paired_wins_vs_" + ref] = sum(d > 0 for d in diffs)
    return rec


def format_summary(r):
    b = r["best_sota_baseline"]
    def metric(tag):
        sd = r[tag + "_std"]
        suffix = f" ± {100 * sd:.2f}" if sd is not None else ""
        return f"{100 * r[tag + '_mean']:.2f}{suffix}%"
    comparisons = []
    for ref in ("B0", "B7", "C5", "D1", "D3", "G1", "G4"):
        if ref != r["arm"]:
            delta = r.get("paired_delta_vs_" + ref)
            comparisons.append(f"vs {ref} " + (f"{100 * delta:+.2f} pp" if delta is not None else "N/A"))
    return (f"{r['cell'].upper()} {r['arm']} ({r['ok']} seeds) {b['metric']} | "
            f"test @ val S5 {metric('test')} | epoch oracle {metric('oracle')} | "
            f"Best SOTA baseline {b['method']} {b['mean_pct']:.2f} ± {b['sd_pct']:.2f}% | "
            f"gap {r['gap_vs_best_sota_pp']:+.2f} pp | face knockout Δ {100*r['delta_face_mean']:+.2f} pp | "
            + " | ".join(comparisons))


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_seed(args, arm, seed, base):
    start = time.monotonic()
    name = f"{args.cell}__{arm}__seed{seed}"
    run = args.out / "runs" / name
    cfg = dict(base, seed=seed, device=args.device, exp_name=name, output_dir=str(run.parent))
    cfg_path = args.out / "configs" / f"{name}.yaml"
    result_path = run / "a4_seed.json"
    best = run / "best_test_metrics.json"
    if cfg_path.exists():
        if yaml.safe_load(cfg_path.read_text()) != cfg:
            raise ValueError(f"Config changed for {name}. Use a fresh output directory.")
    elif run.exists():
        raise ValueError(f"Missing config for existing run {name}")
    elif not args.report_only:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    if result_path.exists() or args.report_only:
        return json.loads(result_path.read_text())
    if not best.exists():
        print(f"[RUN] {name}", flush=True)
        with cfg_path.with_suffix(".log").open("w") as log:
            subprocess.run([sys.executable, str(ROOT / "scripts/train_h2snn.py"),
                            "--config", str(cfg_path), "--device", args.device],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    bt = json.loads(best.read_text())
    diag = _eval_checkpoint_diagnostics(run, bt, args.device)
    score = float(bt["test_macro_f1"])
    if diag["best_epoch_verified"] != bt["best_epoch"] or any(
        not math.isclose(diag[k], score, rel_tol=0, abs_tol=1e-7)
        for k in ("eval_test_f1", "logged_test_f1_at_best_epoch")
    ):
        raise RuntimeError(f"Checkpoint mismatch {name} {bt['best_epoch']} {score} {diag}")
    row = dict(best_epoch=bt["best_epoch"], test_f1=score, val_f1=bt["val_macro_f1"],
               seconds=round(time.monotonic() - start, 2), **diag)
    save_json(result_path, row)
    print(f"[DONE] {name} ep={bt['best_epoch']} test={score:.4%} elapsed={row['seconds']}s", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", required=True, choices=["acm", "dblp"])
    ap.add_argument("--arms", nargs="+", choices=tuple(DESIGN), default=DEFAULT_ARMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--refs", nargs="+", type=Path, default=[])
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--dump_configs", action="store_true")
    modes.add_argument("--report_only", action="store_true")
    modes.add_argument("--seed_only", action="store_true", help="Parallel seed shards, summarize later")
    args = ap.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or len(set(args.arms)) != len(args.arms):
        ap.error("Use unique arms and unique nonnegative seeds")
    args.out = args.out.resolve()
    configs = build_a4_arms(args.cell, args.data_root)
    for arm in args.arms:
        if args.dump_configs:
            print(args.cell, arm, DESIGN[arm], "validation smoothing=5")
            continue
        rows = {str(s): run_seed(args, arm, s, configs[arm]) for s in args.seeds}
        if args.seed_only:
            continue
        refs = {}
        for directory in [*args.refs, args.out]:
            for path in (directory / "arm_summaries").glob(f"{args.cell}__*.json"):
                ref = json.loads(path.read_text())
                refs[ref["arm"]] = ref
        rec = summarize(args.cell, arm, rows, refs)
        dest = args.out / "arm_summaries" / f"{args.cell}__{arm}.json"
        save_json(dest, rec)
        line = format_summary(rec)
        dest.with_suffix(".md").write_text(line + "\n")
        print(line, flush=True)


if __name__ == "__main__":
    main()
