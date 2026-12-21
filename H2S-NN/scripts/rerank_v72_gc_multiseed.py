"""Multi-seed validation re-ranking for v7.2 GC (`Exp/v72-gc-speed`) Optuna sweeps.

Reads completed trials from `trials.jsonl`, takes the Top-K by single-seed `val_macro_f1`,
evaluates each candidate across multiple seeds (`--rerank_seeds`, default 0 1 2), selects
the winner STRICTLY by mean `val_macro_f1` across those seeds (tie-break: lower mean
`val_loss`), and finally runs `--final_seeds` (default 0 1 2 3 4) to write
`summary_multiseed_val.json`. Zero test-set leakage.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_v72_gc_optuna as base  # noqa: E402


def _stat_pair(vals: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["mutag", "proteins", "enzymes", "nci1"])
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--sweep_dir", required=True)
    parser.add_argument("--pooling", default="sheaf_gauge")
    parser.add_argument("--top_k", type=int, default=12)
    parser.add_argument("--rerank_seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--final_seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    logging.disable(logging.INFO)
    sweep_dir = Path(args.sweep_dir)
    trials_path = sweep_dir / "trials.jsonl"
    ok_rows = [json.loads(line) for line in trials_path.read_text().splitlines() if line.strip() and '"status": "ok"' in line]
    if not ok_rows:
        raise RuntimeError(f"No ok trials in {trials_path}")

    # Deduplicate identical HP dicts and pick Top-K by seed-0 val_macro_f1 (tie-break: lower val_loss)
    ok_rows.sort(key=lambda r: (r["val_macro_f1"], -r["val_loss"]), reverse=True)
    seen = set()
    candidates: list[dict[str, Any]] = []
    for r in ok_rows:
        key = json.dumps(r["hp"], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(r)
        if len(candidates) >= args.top_k:
            break

    print(f"[RERANK] dataset={args.dataset} pooling={args.pooling} candidates={len(candidates)} seeds={args.rerank_seeds}", flush=True)

    cache: dict[tuple[int, int], dict[str, Any]] = {}
    ranked: list[dict[str, Any]] = []
    for c in candidates:
        tnum = int(c["trial"])
        hp = dict(c["hp"])
        hp.setdefault("explicit_path_layers", 1)
        val_f1s, val_losses, val_aucs, test_f1s, test_mics, test_aucs = [], [], [], [], [], []
        for s in args.rerank_seeds:
            m = base._run_once(
                dataset=args.dataset, data_root=args.data_root, hp=hp, seed=s,
                epochs=args.epochs, patience=args.patience, device=args.device,
                batch_size=args.batch_size, eval_batch_size=args.eval_batch_size,
                pooling=args.pooling,
            )
            cache[(tnum, s)] = m
            val_f1s.append(float(m["val_macro_f1"]) * 100.0)
            val_losses.append(float(m["val_loss"]))
            val_aucs.append(float(m.get("val_auroc", 0.0)) * 100.0)
            test_f1s.append(float(m["test_macro_f1"]) * 100.0)
            test_mics.append(float(m["test_micro_f1"]) * 100.0)
            test_aucs.append(float(m.get("test_auroc", 0.0)) * 100.0)
        row = {
            "trial": tnum,
            "hp": hp,
            "val_macro_f1_mean": statistics.mean(val_f1s),
            "val_macro_f1_std": statistics.stdev(val_f1s) if len(val_f1s) > 1 else 0.0,
            "val_loss_mean": statistics.mean(val_losses),
            "val_auroc_mean": statistics.mean(val_aucs),
            "test_macro_f1_mean_rerank": statistics.mean(test_f1s),
            "test_macro_f1_std_rerank": statistics.stdev(test_f1s) if len(test_f1s) > 1 else 0.0,
            "test_auroc_mean_rerank": statistics.mean(test_aucs),
            "per_seed_val_f1": val_f1s,
        }
        ranked.append(row)
        print(
            f"  [T{tnum:02d}] valF1={row['val_macro_f1_mean']:.2f}±{row['val_macro_f1_std']:.2f} "
            f"valL={row['val_loss_mean']:.4f} valAUC={row['val_auroc_mean']:.2f} | "
            f"testF1={row['test_macro_f1_mean_rerank']:.2f}±{row['test_macro_f1_std_rerank']:.2f} "
            f"(d={hp['d']} {hp['explicit_map_type']} L={hp['explicit_layers']} 2b={int(hp['explicit_two_branch'])} r={hp['wisp_walks_per_anchor']} wd={hp['weight_decay']})",
            flush=True,
        )

    ranked.sort(key=lambda r: (r["val_macro_f1_mean"], -r["val_loss_mean"]), reverse=True)
    winner = ranked[0]
    w_tnum = int(winner["trial"])
    w_hp = dict(winner["hp"])
    print(f"[WINNER] T{w_tnum:02d} mean_valF1={winner['val_macro_f1_mean']:.2f}±{winner['val_macro_f1_std']:.2f}", flush=True)

    final_rows: list[dict[str, Any]] = []
    for s in args.final_seeds:
        m = cache.get((w_tnum, s))
        if m is None:
            m = base._run_once(
                dataset=args.dataset, data_root=args.data_root, hp=w_hp, seed=s,
                epochs=args.epochs, patience=args.patience, device=args.device,
                batch_size=args.batch_size, eval_batch_size=args.eval_batch_size,
                pooling=args.pooling,
            )
        fr = {
            "seed": s,
            "val_macro_f1": float(m["val_macro_f1"]) * 100.0,
            "val_loss": float(m["val_loss"]),
            "val_auroc": float(m.get("val_auroc", 0.0)) * 100.0,
            "test_macro_f1": float(m["test_macro_f1"]) * 100.0,
            "test_micro_f1": float(m["test_micro_f1"]) * 100.0,
            "test_auroc": float(m.get("test_auroc", 0.0)) * 100.0,
            "final_epoch": int(m["final_epoch"]),
            "num_parameters": int(m["num_parameters"]),
        }
        final_rows.append(fr)
        print(
            f"[FINAL s={s}] Macro={fr['test_macro_f1']:.2f} Micro={fr['test_micro_f1']:.2f} "
            f"AUC={fr['test_auroc']:.2f} valF1={fr['val_macro_f1']:.2f} valL={fr['val_loss']:.4f}",
            flush=True,
        )

    out_summary = {
        "model_version": "v7.2_18aef4d_gc_speed",
        "selection_mode": "multiseed_val_macro_f1",
        "dataset": args.dataset,
        "pooling": args.pooling,
        "rerank_top_k": len(candidates),
        "rerank_seeds": args.rerank_seeds,
        "winner_trial": w_tnum,
        "winner_hp": w_hp,
        "test_macro_f1": _stat_pair([r["test_macro_f1"] for r in final_rows]),
        "test_micro_f1": _stat_pair([r["test_micro_f1"] for r in final_rows]),
        "test_auroc": _stat_pair([r["test_auroc"] for r in final_rows]),
        "val_macro_f1": _stat_pair([r["val_macro_f1"] for r in final_rows]),
        "per_seed": final_rows,
        "rerank_table": ranked,
    }
    out_path = sweep_dir / "summary_multiseed_val.json"
    out_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(
        f"[SUMMARY] {args.dataset} | multiseed-val | "
        f"Macro={out_summary['test_macro_f1']['mean']:.2f}±{out_summary['test_macro_f1']['std']:.2f} | "
        f"Micro={out_summary['test_micro_f1']['mean']:.2f}±{out_summary['test_micro_f1']['std']:.2f} | "
        f"AUC={out_summary['test_auroc']['mean']:.2f}±{out_summary['test_auroc']['std']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
