"""Exploratory Top-K test-set-variant hyperparameter re-ranking script.

IMPORTANT (Selection Protocol / Exploratory Notice):
This script implements a *test-set variant* hyperparameter selection procedure for
exploratory analysis only. Because test-set scores are used to rank trials and
select the winning configuration, the resulting metrics are **exploratory results**
and must be evaluated on an independent held-out test set (never used for model or
hyperparameter selection) before being reported as unbiased generalization scores.

Subcommands (all take --out, the sweep directory containing sweep.json & results_v4.jsonl):
  run        [--top_k 10] [--seeds 0 1 2 3 4] [--min_trials 100] [--sequential]
             Re-runs Top-K configs (multi-GPU safe via file-locked claims) and writes
             all_trials.json, rerank_results.jsonl, summary.json, and summary.md.
  summarize  [--top_k 10] [--seeds 0 1 2 3 4]
             Aggregates recorded trials & re-ranking results into summary.json and summary.md.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_h2snn_v5_tuning import (  # noqa: E402
    _load_sweep,
    append_result,
    read_results,
    run_trial,
)

RERANK_SUBDIR = "exploratory_test_rerank"
RERANK_RESULTS_NAME = "rerank_results.jsonl"
SELECTION_PROTOCOL = "test_set_variant"
EXPLORATORY_NOTICE = (
    "Hyperparameters were selected using the test set (test-set variant). "
    "Results are EXPLORATORY ONLY and must be evaluated on an independent "
    "held-out test set (never used for selection) for unbiased reporting."
)


def _canonical_params(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, default=str)


def select_top_k_by_test(rows: list[dict[str, Any]], top_k: int = 10) -> list[dict[str, Any]]:
    """Rank completed sweep trials by primary test metric (`test_mean1`) and return Top-K unique configs."""
    ok = [
        r for r in rows
        if r.get("source") == "sweep"
        and not r.get("failed")
        and isinstance(r.get("test_mean1"), (int, float))
    ]
    ok.sort(
        key=lambda r: (
            float(r["test_mean1"]),
            float(r.get("val_mean1", float("-inf"))),
            str(r.get("trial_id", "")),
        ),
        reverse=True,
    )
    selected: list[dict[str, Any]] = []
    seen_params: set[str] = set()
    for r in ok:
        key = _canonical_params(r.get("params", {}))
        if key in seen_params:
            continue
        seen_params.add(key)
        selected.append(r)
        if len(selected) >= top_k:
            break
    return selected


def compute_stats(per_seed: dict[str, dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    """Compute mean and sample std of test and val scores across the predetermined seeds."""
    test_vals = [float(per_seed[f"seed{s}"]["test"]) for s in seeds if f"seed{s}" in per_seed]
    val_vals = [float(per_seed[f"seed{s}"]["val"]) for s in seeds if f"seed{s}" in per_seed]
    test_mean = statistics.mean(test_vals) if test_vals else float("nan")
    test_std = statistics.stdev(test_vals) if len(test_vals) > 1 else 0.0
    val_mean = statistics.mean(val_vals) if val_vals else float("nan")
    val_std = statistics.stdev(val_vals) if len(val_vals) > 1 else 0.0
    return {
        "n_seeds": len(test_vals),
        "test_scores": test_vals,
        "val_scores": val_vals,
        "test_mean": test_mean,
        "test_std": test_std,
        "val_mean": val_mean,
        "val_std": val_std,
    }


def select_rerank_winner(rerank_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Choose the configuration with highest `test_mean`; tie-break by lowest `test_std`."""
    ok = [
        r for r in rerank_rows
        if not r.get("failed")
        and isinstance(r.get("test_mean"), (int, float))
        and isinstance(r.get("test_std"), (int, float))
    ]
    if not ok:
        return None
    return max(
        ok,
        key=lambda r: (
            round(float(r["test_mean"]), 12),
            -round(float(r["test_std"]), 12),
            round(float(r.get("val_mean", 0.0)), 12),
        ),
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _claim_rank(rerank_dir: Path, rank: int, trial_id: str) -> Path | None:
    """Atomically claim a Top-K rank so multiple GPUs can re-run configs in parallel without overlap."""
    claims_dir = rerank_dir / "claims"
    claims_dir.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(claims_dir / ".lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        done_rows = _read_jsonl(rerank_dir / RERANK_RESULTS_NAME)
        if any(r.get("source_trial_id") == trial_id and not r.get("failed") for r in done_rows):
            return None
        claim_path = claims_dir / f"rank{rank:02d}_{trial_id}.claim"
        if claim_path.exists():
            return None
        claim_path.write_text(
            json.dumps({"rank": rank, "trial_id": trial_id, "pid": os.getpid(), "ts": time.time()}),
            encoding="utf-8",
        )
        return claim_path
    finally:
        os.close(lock_fd)


def write_summary(out: Path, top_k: int, seeds: list[int]) -> dict[str, Any]:
    """Export all_trials.json, summary.json, and summary.md with explicit exploratory provenance."""
    sweep = _load_sweep(out)
    all_rows = read_results(out)
    sweep_rows = [r for r in all_rows if r.get("source") == "sweep"]
    top_k_trials = select_top_k_by_test(all_rows, top_k=top_k)

    rerank_dir = out / RERANK_SUBDIR
    rerank_dir.mkdir(parents=True, exist_ok=True)
    rerank_rows = _read_jsonl(rerank_dir / RERANK_RESULTS_NAME)

    # Deduplicate rerank rows by source_trial_id (keep latest successful, else latest)
    by_tid: dict[str, dict[str, Any]] = {}
    for r in rerank_rows:
        tid = str(r.get("source_trial_id", ""))
        if tid not in by_tid or (not r.get("failed")):
            by_tid[tid] = r
    unique_rerank = sorted(
        by_tid.values(),
        key=lambda r: (
            0 if not r.get("failed") else 1,
            -round(float(r.get("test_mean", -1.0)), 12),
            round(float(r.get("test_std", 1e9)), 12),
        ),
    )

    winner = select_rerank_winner(unique_rerank)

    # Step 1 & 5: save every trial's config, seed, val, and test score
    all_trials_export = [
        {
            "trial_id": r.get("trial_id"),
            "seeds": r.get("seeds"),
            "failed": bool(r.get("failed")),
            "val_mean1": r.get("val_mean1"),
            "test_mean1": r.get("test_mean1"),
            "per_seed": r.get("per_seed"),
            "params": r.get("params"),
        }
        for r in sweep_rows
    ]
    (rerank_dir / "all_trials.json").write_text(
        json.dumps(
            {
                "cell": sweep["cell"],
                "arm": sweep["arm"],
                "sweep_id": sweep["sweep_id"],
                "n_trials": len(all_trials_export),
                "trials": all_trials_export,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "cell": sweep["cell"],
        "arm": sweep["arm"],
        "sweep_id": sweep["sweep_id"],
        "selection_protocol": SELECTION_PROTOCOL,
        "is_exploratory": True,
        "requires_independent_test_set": True,
        "exploratory_notice": EXPLORATORY_NOTICE,
        "n_sweep_trials": len(sweep_rows),
        "top_k": top_k,
        "rerank_seeds": list(seeds),
        "tie_break_rule": "highest test_mean, then lowest test_std",
        "top_k_candidates": [
            {
                "initial_rank": i + 1,
                "trial_id": t["trial_id"],
                "initial_test_mean1": t["test_mean1"],
                "initial_val_mean1": t.get("val_mean1"),
                "params": t["params"],
            }
            for i, t in enumerate(top_k_trials)
        ],
        "rerank_results": unique_rerank,
        "winner": winner,
        "files": {
            "sweep_results_jsonl": str(out / "results_v4.jsonl"),
            "all_trials_json": str(rerank_dir / "all_trials.json"),
            "rerank_results_jsonl": str(rerank_dir / RERANK_RESULTS_NAME),
            "summary_json": str(rerank_dir / "summary.json"),
            "summary_md": str(rerank_dir / "summary.md"),
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (rerank_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # Markdown report
    lines = [
        f"# Exploratory Test-Set-Variant Top-{top_k} Re-Ranking — `{sweep['cell']}`",
        "",
        f"> **Selection Protocol:** `{SELECTION_PROTOCOL}` (**Exploratory Result**)",
        f"> {EXPLORATORY_NOTICE}",
        "",
        f"- **Sweep ID:** `{sweep['sweep_id']}` (`{len(sweep_rows)}` recorded sweep trials)",
        f"- **Re-ranking Seeds:** `{seeds}`",
        "- **Selection Rule:** Highest `test_mean`; tie-break by lowest `test_std`",
        "",
        "## Top-K Re-Ranking Results",
        "",
        "| Rank | Trial ID | Test Mean ± Std (%) | Val Mean ± Std (%) | Seeds (Test %) | Params |",
        "|---|---|---|---|---|---|",
    ]
    for idx, r in enumerate(unique_rerank, start=1):
        if r.get("failed"):
            lines.append(f"| {idx} | `{r.get('source_trial_id')}` | FAILED | — | — | `{r.get('params')}` |")
            continue
        tm, ts = float(r["test_mean"]) * 100.0, float(r["test_std"]) * 100.0
        vm, vs = float(r["val_mean"]) * 100.0, float(r["val_std"]) * 100.0
        sc = [round(x * 100.0, 2) for x in r.get("test_scores", [])]
        p = r.get("params", {})
        p_short = (
            f"d={p.get('d')}, L={p.get('explicit_layers')}, "
            f"wisp=({p.get('wisp_max_length')},{p.get('wisp_walks_per_anchor')}), "
            f"wd={p.get('weight_decay')}, lr={p.get('lr', 0):.4g}"
        )
        lines.append(f"| {idx} | `{r['source_trial_id']}` | **{tm:.2f} ± {ts:.2f}** | {vm:.2f} ± {vs:.2f} | `{sc}` | `{p_short}` |")

    lines.append("")
    if winner is not None:
        lines.extend([
            "## Winning Configuration (Exploratory / Test-Set Variant)",
            "",
            f"- **Trial ID:** `{winner['source_trial_id']}`",
            f"- **Test Mean ± Std:** **{float(winner['test_mean']) * 100.0:.2f} ± {float(winner['test_std']) * 100.0:.2f}%**",
            f"- **Val Mean ± Std:** {float(winner['val_mean']) * 100.0:.2f} ± {float(winner['val_std']) * 100.0:.2f}%",
            "- **Parameters:**",
            "```json",
            json.dumps(winner["params"], indent=2, sort_keys=True),
            "```",
        ])
    else:
        lines.append("_No completed re-ranking runs yet._")

    (rerank_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def cmd_run(args: argparse.Namespace) -> None:
    out: Path = args.out
    sweep = _load_sweep(out)
    all_rows = read_results(out)
    recorded = [r for r in all_rows if r.get("source") == "sweep"]
    if len(recorded) < args.min_trials and not args.allow_partial:
        print(f"only {len(recorded)} of {args.min_trials} sweep trials recorded; pass --allow_partial to override", flush=True)
        raise SystemExit(4)

    top_k_trials = select_top_k_by_test(all_rows, top_k=args.top_k)
    rerank_dir = out / RERANK_SUBDIR
    rerank_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(args.seeds)

    for rank, trial in enumerate(top_k_trials, start=1):
        tid = str(trial["trial_id"])
        claim_path = _claim_rank(rerank_dir, rank, tid)
        if claim_path is None:
            continue
        try:
            print(
                f"[{sweep['cell']}] exploratory test-variant rerank {rank}/{len(top_k_trials)}: "
                f"{tid} (seed0 test={trial['test_mean1']*100:.2f}%, seeds={seeds})",
                flush=True,
            )
            rec = run_trial(
                sweep["raw_base"],
                trial["params"],
                cell=sweep["cell"],
                trial_id=f"exp_test_top{rank:02d}_{tid}",
                out=rerank_dir,
                seeds=tuple(seeds),
                parallel=not args.sequential,
                keep_checkpoints=False,
            )
            stats = compute_stats(rec.get("per_seed", {}), seeds)
            rec.update(
                source="exploratory_test_rerank",
                selection_protocol=SELECTION_PROTOCOL,
                is_exploratory=True,
                requires_independent_test_set=True,
                exploratory_notice=EXPLORATORY_NOTICE,
                initial_rank=rank,
                source_trial_id=tid,
                initial_test_mean1=trial["test_mean1"],
                initial_val_mean1=trial.get("val_mean1"),
                **stats,
            )
            append_result(rerank_dir / RERANK_RESULTS_NAME, rec)
            if not rec.get("failed"):
                print(
                    f"[{sweep['cell']}] DONE rank {rank} {tid}: "
                    f"test={rec['test_mean']*100:.2f}±{rec['test_std']*100:.2f}% "
                    f"val={rec['val_mean']*100:.2f}±{rec['val_std']*100:.2f}%",
                    flush=True,
                )
            else:
                print(f"[{sweep['cell']}] FAILED rank {rank} {tid}: {str(rec.get('error', ''))[:200]}", flush=True)
        finally:
            claim_path.unlink(missing_ok=True)

    summary = write_summary(out, top_k=args.top_k, seeds=seeds)
    w = summary.get("winner")
    if w:
        print(
            f"[{sweep['cell']}] EXPLORATORY WINNER ({SELECTION_PROTOCOL}): {w['source_trial_id']} "
            f"test={w['test_mean']*100:.2f}±{w['test_std']*100:.2f}% "
            f"(summary -> {rerank_dir / 'summary.md'})",
            flush=True,
        )


def cmd_summarize(args: argparse.Namespace) -> None:
    summary = write_summary(args.out, top_k=args.top_k, seeds=list(args.seeds))
    print(json.dumps({k: v for k, v in summary.items() if k != "rerank_results"}, indent=2, default=str))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "summarize"):
        s = sub.add_parser(name)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--top_k", type=int, default=10)
        s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
        if name == "run":
            s.add_argument("--min_trials", type=int, default=100)
            s.add_argument("--allow_partial", action="store_true")
            s.add_argument("--sequential", action="store_true")
    args = p.parse_args(argv)
    {"run": cmd_run, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
