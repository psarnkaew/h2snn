"""H2S-NN v7.2 DBLP EMA Stability Diagnosis (t_opt0103, 5 seeds x 4 ema_decay values).

Evaluates `optim.ema_decay in {0.0, 0.90, 0.95, 0.99}` on the exact DBLP v7 winner
(`t_opt0103`) with `checkpoint_smoothing=5` across seeds 0..4, logging selected test/val,
retrospective oracle & regret, offline S5/S5+Loss replay, and paired deltas vs ema=0.0.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v72_phase_a2 import ANCHOR_CONFIGS, replay_metrics_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--ema_values", type=float, nargs="+", default=[0.0, 0.90, 0.95, 0.99])
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    summary_dir = args.out / "ema_summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)
    results_by_ema: dict[str, dict[str, Any]] = {}

    for ema in args.ema_values:
        tag = f"ema{int(round(ema * 100)):02d}"
        t0 = time.time()
        per_seed: dict[int, dict[str, Any]] = {}
        for seed in args.seeds:
            exp_name = f"dblp__{tag}__seed{seed}"
            exp_dir = args.out / "runs" / exp_name
            best_json = exp_dir / "best_test_metrics.json"
            if not best_json.exists():
                cfg = copy.deepcopy(ANCHOR_CONFIGS["dblp"])
                cfg["data"]["root"] = args.data_root
                cfg["optim"]["ema_decay"] = float(ema)
                cfg["seed"] = int(seed)
                cfg["output_dir"] = str(args.out / "runs")
                cfg["exp_name"] = exp_name
                cfg["device"] = args.device
                cfg_file = args.out / "configs" / f"{exp_name}.yaml"
                cfg_file.parent.mkdir(parents=True, exist_ok=True)
                cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "train_h2snn.py"),
                       "--config", str(cfg_file), "--device", args.device]
                print(f"[RUN] {exp_name}", flush=True)
                res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
                if res.returncode != 0:
                    print(f"[FAIL] {exp_name} rc={res.returncode}\n{res.stderr[-1000:]}", flush=True)
                    per_seed[seed] = {"failed": True, "rc": res.returncode}
                    continue
            bt = json.loads(best_json.read_text(encoding="utf-8"))
            best_ep = int(bt["best_epoch"])
            ml = exp_dir / "metrics.jsonl"
            replay: dict[str, Any] = {}
            if ml.exists():
                rows = [json.loads(line) for line in ml.read_text(encoding="utf-8").splitlines() if line.strip()]
                if rows:
                    replay = replay_metrics_rows(rows, best_epoch=best_ep, smoothing=5)
            per_seed[seed] = {
                "failed": False,
                "best_epoch": best_ep,
                "val_f1": float(bt.get("val_macro_f1", 0.0)),
                "test_f1": float(bt.get("test_macro_f1", 0.0)),
                **replay,
            }
            print(
                f"  {exp_name}: ep={best_ep} test={per_seed[seed]['test_f1']*100:.2f}% "
                f"oracle={per_seed[seed].get('oracle_test_f1', 0)*100:.2f}% "
                f"regret={per_seed[seed].get('epoch_regret', 0)*100:.2f}pp "
                f"s5l={per_seed[seed].get('replay_s5_loss_test_f1', 0)*100:.2f}%",
                flush=True,
            )

        ok = [s for s in args.seeds if s in per_seed and not per_seed[s].get("failed")]
        tests = [per_seed[s]["test_f1"] for s in ok]
        oracles = [per_seed[s].get("oracle_test_f1", 0.0) for s in ok]
        regrets = [per_seed[s].get("epoch_regret", 0.0) for s in ok]
        s5ls = [per_seed[s].get("replay_s5_loss_test_f1", 0.0) for s in ok]
        rec: dict[str, Any] = {
            "ema_decay": float(ema),
            "tag": tag,
            "ok": len(ok),
            "total": len(args.seeds),
            "test_mean": statistics.mean(tests) if tests else 0.0,
            "test_std": statistics.stdev(tests) if len(tests) >= 2 else 0.0,
            "oracle_mean": statistics.mean(oracles) if oracles else 0.0,
            "regret_mean": statistics.mean(regrets) if regrets else 0.0,
            "s5_loss_mean": statistics.mean(s5ls) if s5ls else 0.0,
            "per_seed": {str(s): per_seed[s] for s in ok},
            "seconds": round(time.time() - t0, 1),
        }
        if "ema00" in results_by_ema:
            ref = results_by_ema["ema00"]["per_seed"]
            paired = [per_seed[s]["test_f1"] - ref[str(s)]["test_f1"] for s in ok if str(s) in ref]
            if paired:
                rec["paired_delta_vs_ema00"] = statistics.mean(paired)
                rec["paired_wins_vs_ema00"] = sum(1 for dlt in paired if dlt > 0.0)
        results_by_ema[tag] = rec
        (summary_dir / f"dblp__{tag}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(
            f"[SUMMARY] dblp {tag}: test={rec['test_mean']*100:.2f}+/-{rec['test_std']*100:.2f}% "
            f"oracle={rec['oracle_mean']*100:.2f}% regret={rec['regret_mean']*100:.2f}pp "
            f"s5l={rec['s5_loss_mean']*100:.2f}% "
            f"d00={rec.get('paired_delta_vs_ema00', 0)*100:+.2f}pp ({rec['seconds']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
