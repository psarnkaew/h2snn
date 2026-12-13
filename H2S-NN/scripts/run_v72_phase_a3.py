"""H2S-NN v7.2 Phase A3 — Controlled Targeted Smoke (27 runs: ACM C1,C2,C3,C6 + DBLP C1..C5).

Uses exact Phase A2 anchors (ACM t_opt0082, DBLP t_opt0103) and existing Phase A2 B0/B6/B7/B9
summaries as matched references:
  C1: B0 + explicit_map_learner='relation_only' (ACM & DBLP)
  C2: B7 + explicit_map_learner='relation_only' (ACM & DBLP)
  C3: B10 = matched ego-only control of B7 (path_residual=True, share_weight=False, w_rank=d//2, arm='no_path_cells') (ACM & DBLP)
  C4: B6 + learnable structural gate (explicit_path_res_gate=True, init=0.25, base LR) (DBLP only)
  C5: B7 + learnable structural gate (explicit_path_res_gate=True, init=0.25, base LR) (DBLP only)
  C6: B0 + optim.ema_decay=0.90 (ACM only; DBLP already evaluated in Phase A2 EMA)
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

from scripts.run_v72_phase_a2 import ANCHOR_CONFIGS, _eval_checkpoint_diagnostics
from src.configs.config import TrainConfig


def build_a3_arms(cell: str, data_root: str) -> list[tuple[str, dict[str, Any]]]:
    if cell not in ANCHOR_CONFIGS:
        raise ValueError(f"Unsupported cell {cell!r}.")
    b0 = copy.deepcopy(ANCHOR_CONFIGS[cell])
    b0["data"]["root"] = data_root
    d = int(b0["model"]["d"])
    half_rank = d // 2

    def mod(base: dict[str, Any], *, model: dict[str, Any] | None = None, optim: dict[str, Any] | None = None):
        out = copy.deepcopy(base)
        if model:
            out["model"].update(model)
        if optim:
            out["optim"].update(optim)
        TrainConfig.from_dict(copy.deepcopy(out))
        return out

    b6_mod = {"explicit_path_residual": True}
    b7_mod = {"explicit_path_residual": True, "explicit_share_weight": False, "explicit_w_rank": half_rank}

    arms: list[tuple[str, dict[str, Any]]] = [
        ("C1", mod(b0, model={"explicit_map_learner": "relation_only"})),
        ("C2", mod(b0, model={**b7_mod, "explicit_map_learner": "relation_only"})),
        ("C3", mod(b0, model={**b7_mod, "arm": "no_path_cells"})),
    ]
    if cell == "dblp":
        arms.append(("C4", mod(b0, model={**b6_mod, "explicit_path_res_gate": True, "explicit_path_res_gate_init": 0.25})))
        arms.append(("C5", mod(b0, model={**b7_mod, "explicit_path_res_gate": True, "explicit_path_res_gate_init": 0.25})))
    elif cell == "acm":
        arms.append(("C6", mod(b0, optim={"ema_decay": 0.90})))
    return arms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["acm", "dblp"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref_a2_dir", type=Path, default=None, help="Optional Phase A2 output dir containing arm_summaries/ for paired deltas.")
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", type=str, nargs="*", default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dump_configs", action="store_true")
    args = ap.parse_args()

    arms = build_a3_arms(args.cell, args.data_root)
    if args.arms:
        allow = set(args.arms)
        arms = [(n, c) for n, c in arms if n in allow]

    if args.dump_configs:
        b0 = copy.deepcopy(ANCHOR_CONFIGS[args.cell])
        b0["data"]["root"] = args.data_root
        for name, cfg in arms:
            diffs = {}
            for sec in ("data", "model", "optim"):
                for k, v in cfg[sec].items():
                    if b0[sec].get(k) != v:
                        diffs[f"{sec}.{k}"] = v
            resolved = TrainConfig.from_dict(copy.deepcopy(cfg))
            print(f"{args.cell} {name}: epochs={resolved.epochs} patience={resolved.early_stopping_patience} smoothing={resolved.checkpoint_smoothing} diffs_vs_B0={diffs}")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    arm_dir = args.out / "arm_summaries"
    arm_dir.mkdir(parents=True, exist_ok=True)

    refs: dict[str, dict[str, Any]] = {}
    if args.ref_a2_dir is not None:
        for ref_file in sorted((args.ref_a2_dir / "arm_summaries").glob(f"{args.cell}__*.json")):
            r = json.loads(ref_file.read_text(encoding="utf-8"))
            refs[r["arm"]] = r

    for arm_name, base_cfg in arms:
        t0 = time.time()
        per_seed: dict[int, dict[str, Any]] = {}
        for seed in args.seeds:
            exp_name = f"{args.cell}__{arm_name}__seed{seed}"
            exp_dir = args.out / "runs" / exp_name
            best_json = exp_dir / "best_test_metrics.json"
            if not best_json.exists():
                cfg = copy.deepcopy(base_cfg)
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
            diag = _eval_checkpoint_diagnostics(exp_dir, bt, args.device)
            per_seed[seed] = {
                "failed": False,
                "best_epoch": int(bt.get("best_epoch", -1)),
                "val_f1": float(bt.get("val_macro_f1", 0.0)),
                "val_smoothed_score": float(bt.get("val_smoothed_score", bt.get("val_macro_f1", 0.0))),
                "test_f1": float(bt.get("test_macro_f1", 0.0)),
                **diag,
            }
            ev_diag = diag.get("eval_diag_at_best_ckpt", {})
            tr_diag = diag.get("train_diag_at_best_epoch", {})
            print(
                f"  {exp_name}: ep={per_seed[seed]['best_epoch']} "
                f"test={per_seed[seed]['test_f1']*100:.2f}% "
                f"oracle={per_seed[seed].get('oracle_test_f1', 0)*100:.2f}% "
                f"regret={per_seed[seed].get('epoch_regret', 0)*100:.2f}pp "
                f"d_face={per_seed[seed].get('delta_face_knockout', 0)*100:+.2f}pp "
                f"tr_sr={tr_diag.get('structural_residual_rms', 0):.3f} "
                f"ev_eff_sr={ev_diag.get('effective_structural_residual_rms', 0):.3f} "
                f"g_r={ev_diag.get('structural_gate_value', -1):.3f} "
                f"params={per_seed[seed].get('n_params', 0)}/{per_seed[seed].get('active_params', 0)}",
                flush=True,
            )

        ok = [s for s in args.seeds if s in per_seed and not per_seed[s].get("failed")]
        tests = [per_seed[s]["test_f1"] for s in ok]
        vals = [per_seed[s]["val_f1"] for s in ok]
        oracles = [per_seed[s].get("oracle_test_f1", 0.0) for s in ok]
        regrets = [per_seed[s].get("epoch_regret", 0.0) for s in ok]
        s5ls = [per_seed[s].get("replay_s5_loss_test_f1", 0.0) for s in ok]
        dfaces = [per_seed[s].get("delta_face_knockout", 0.0) for s in ok]
        lvars = [per_seed[s].get("across_draw_logit_var", 0.0) for s in ok]
        rec: dict[str, Any] = {
            "cell": args.cell,
            "arm": arm_name,
            "ok": len(ok),
            "total": len(args.seeds),
            "test_mean": statistics.mean(tests) if tests else 0.0,
            "test_std": statistics.stdev(tests) if len(tests) >= 2 else 0.0,
            "val_mean": statistics.mean(vals) if vals else 0.0,
            "val_std": statistics.stdev(vals) if len(vals) >= 2 else 0.0,
            "oracle_mean": statistics.mean(oracles) if oracles else 0.0,
            "oracle_std": statistics.stdev(oracles) if len(oracles) >= 2 else 0.0,
            "regret_mean": statistics.mean(regrets) if regrets else 0.0,
            "s5_loss_mean": statistics.mean(s5ls) if s5ls else 0.0,
            "delta_face_mean": statistics.mean(dfaces) if dfaces else 0.0,
            "logit_var_mean": statistics.mean(lvars) if lvars else 0.0,
            "n_params": per_seed[ok[0]].get("n_params", 0) if ok else 0,
            "active_params": per_seed[ok[0]].get("active_params", 0) if ok else 0,
            "per_seed": {str(s): per_seed[s] for s in ok},
            "seconds": round(time.time() - t0, 1),
        }
        for ref_name in ("B0", "B6", "B7", "B9"):
            if ref_name in refs:
                ref_ps = refs[ref_name]["per_seed"]
                paired = [per_seed[s]["test_f1"] - ref_ps[str(s)]["test_f1"] for s in ok if str(s) in ref_ps]
                paired_o = [per_seed[s].get("oracle_test_f1", 0.0) - ref_ps[str(s)].get("oracle_test_f1", 0.0) for s in ok if str(s) in ref_ps]
                if paired:
                    rec[f"paired_delta_vs_{ref_name}"] = statistics.mean(paired)
                    rec[f"paired_wins_vs_{ref_name}"] = sum(1 for dlt in paired if dlt > 0.0)
                if paired_o:
                    rec[f"paired_oracle_delta_vs_{ref_name}"] = statistics.mean(paired_o)
        (arm_dir / f"{args.cell}__{arm_name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        db0_s = f"{rec['paired_delta_vs_B0']*100:+.2f}pp" if "paired_delta_vs_B0" in rec else "N/A"
        print(
            f"[SUMMARY] {args.cell} {arm_name}: "
            f"test={rec['test_mean']*100:.2f}+/-{rec['test_std']*100:.2f}% "
            f"oracle={rec['oracle_mean']*100:.2f}% regret={rec['regret_mean']*100:.2f}pp "
            f"d_face={rec['delta_face_mean']*100:+.2f}pp dB0={db0_s} "
            f"params={rec['n_params']}/{rec['active_params']} ({rec['seconds']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
