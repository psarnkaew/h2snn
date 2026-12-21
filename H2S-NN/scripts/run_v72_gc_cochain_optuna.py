"""Optuna TPE sweep + Top-K 3-seed validation re-ranking + 5-seed final evaluation for
v7.2 (`18aef4d`) + WISP Injective Cochain Sheaf Graph Classification (`graph_pooling="sheaf_cochain"`).

Strict HetSheaf protocol (spec v1.15 §6 GC):
- One fixed random 80/10/10 split (`torch.randperm`, seed 42) across all seeds.
- Constant node feature 1; node/edge types from TU label one-hot argmax.
- Early stopping on validation loss (strict improvement, patience 50, max 500 epochs).
- Final weights reported; model selection STRICTLY by validation Macro-F1 (zero test leakage!),
  stabilized via Top-K 3-seed validation re-ranking before the final 5-seed evaluation.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import sys
import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import optuna  # noqa: E402
import torch  # noqa: E402

from src.configs.config import TrainConfig  # noqa: E402
from src.data.graph_classification_dataset import build_graph_classification_dataset  # noqa: E402
from src.models.cochain_gc import InjectiveCochainSheafGC  # noqa: E402
from src.models.h2snn_model import build_graph_classification_model  # noqa: E402
from src.trainers.graph_classification_trainer import GraphClassificationTrainer  # noqa: E402
from src.utils.checkpointer import Checkpointer  # noqa: E402
from src.utils.logger import ExperimentLogger  # noqa: E402


def _build_cfg(
    dataset: str,
    data_root: str,
    hp: dict[str, Any],
    seed: int,
    exp_dir: Path,
    epochs: int,
    patience: int,
    device: str,
    batch_size: int,
    eval_batch_size: int,
) -> TrainConfig:
    return TrainConfig.from_dict({
        "data": {
            "dataset_name": dataset,
            "root": data_root,
            "graph_batch_size": batch_size,
            "graph_eval_batch_size": eval_batch_size,
            "wisp_walks_per_anchor": int(hp["wisp_walks_per_anchor"]),
            "wisp_max_length": int(hp["wisp_max_length"]),
            "resample_paths": False,
        },
        "model": {
            "d": int(hp["d"]),
            "propagation": "explicit_anchored",
            "arm": "full",
            "checkpointing": False,
            "explicit_map_type": str(hp["explicit_map_type"]),
            "explicit_layers": int(hp["explicit_layers"]),
            "explicit_layer_dropout": float(hp["explicit_layer_dropout"]),
            "graph_pooling": "sheaf_cochain",
            "gc_cochain_head": str(hp["gc_cochain_head"]),
            "gc_cochain_pool": str(hp["gc_cochain_pool"]),
            "gc_cochain_lap_norm": str(hp["gc_cochain_lap_norm"]),
            "gc_cochain_use_12": bool(hp.get("gc_cochain_use_12", True)),
            "classifier_hidden_dim": int(hp.get("classifier_hidden_dim", 64)),
            "classifier_dropout": float(hp["classifier_dropout"]),
        },
        "optim": {
            "name": "adamw",
            "lr": float(hp["lr"]),
            "weight_decay": float(hp["weight_decay"]),
        },
        "epochs": int(epochs),
        "early_stopping_patience": int(patience),
        "output_dir": str(exp_dir.parent),
        "exp_name": exp_dir.name,
        "device": device,
        "seed": int(seed),
        "checkpoint_metric": "macro_f1",
        "checkpoint_mode": "max",
        "use_wandb": False,
        "log_every": 999,
    })


def _run_once(
    dataset: str,
    data_root: str,
    hp: dict[str, Any],
    seed: int,
    epochs: int,
    patience: int,
    device: str,
    batch_size: int,
    eval_batch_size: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with TemporaryDirectory() as tmp:
        exp_dir = Path(tmp) / f"{dataset}_s{seed}"
        cfg = _build_cfg(
            dataset=dataset,
            data_root=data_root,
            hp=hp,
            seed=seed,
            exp_dir=exp_dir,
            epochs=epochs,
            patience=patience,
            device=device,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
        )
        fold = build_graph_classification_dataset(cfg)
        model = build_graph_classification_model(cfg, fold.dims)
        assert isinstance(model.graph_readout, InjectiveCochainSheafGC)
        core = model.graph_readout
        num_params = sum(p.numel() for p in core.parameters() if p.requires_grad)
        sc_ids = {id(p) for p in core.scalar_parameters()}
        sc_params = [p for p in core.parameters() if id(p) in sc_ids and p.requires_grad]
        ot_params = [p for p in core.parameters() if id(p) not in sc_ids and p.requires_grad]
        opt = torch.optim.AdamW([
            {"params": ot_params, "lr": cfg.optim.lr, "weight_decay": cfg.optim.weight_decay},
            {"params": sc_params, "lr": cfg.optim.lr * 10.0, "weight_decay": 0.0},
        ])
        sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=1e-6)
            if bool(hp.get("use_cosine", True))
            else None
        )
        logger = ExperimentLogger(cfg.exp_dir)
        ckpt = Checkpointer(cfg.exp_dir, metric="macro_f1", mode="max")
        trainer = GraphClassificationTrainer(model, opt, sched, cfg, logger, ckpt)
        t0 = time.perf_counter()
        trainer.fit(fold)
        elapsed = time.perf_counter() - t0
        metrics = dict(trainer._best_test_metrics or {})
        logger.close()
    metrics["elapsed_seconds"] = elapsed
    metrics["num_parameters"] = num_params
    return metrics


def _sample_hp(trial: optuna.Trial) -> dict[str, Any]:
    head = trial.suggest_categorical("gc_cochain_head", ["linear", "mlp"])
    return {
        "d": trial.suggest_categorical("d", [16, 32, 64]),
        "explicit_map_type": trial.suggest_categorical("explicit_map_type", ["diag", "ortho2"]),
        "explicit_layers": trial.suggest_categorical("explicit_layers", [2, 3, 4, 5]),
        "gc_cochain_head": head,
        "classifier_hidden_dim": (
            trial.suggest_categorical("classifier_hidden_dim", [32, 64, 128]) if head == "mlp" else 64
        ),
        "gc_cochain_pool": trial.suggest_categorical("gc_cochain_pool", ["sum", "sum_mean", "sum_mean_max"]),
        "gc_cochain_lap_norm": trial.suggest_categorical("gc_cochain_lap_norm", ["unnorm", "aug_norm"]),
        "gc_cochain_use_12": True,
        "wisp_walks_per_anchor": trial.suggest_categorical("wisp_walks_per_anchor", [8, 16, 32]),
        "wisp_max_length": trial.suggest_categorical("wisp_max_length", [3, 4]),
        "explicit_layer_dropout": trial.suggest_float("explicit_layer_dropout", 0.0, 0.45),
        "classifier_dropout": trial.suggest_float("classifier_dropout", 0.0, 0.5),
        "lr": trial.suggest_float("lr", 3e-4, 5e-3, log=True),
        "weight_decay": trial.suggest_categorical("weight_decay", [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2]),
        "use_cosine": trial.suggest_categorical("use_cosine", [True, False]),
    }


def _stat_pair(vals: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["mutag", "proteins", "enzymes", "nci1"])
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n_trials", type=int, default=80)
    parser.add_argument("--topk_rerank", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--deadline", type=float, default=0.0)
    parser.add_argument("--final_seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    logging.disable(logging.INFO)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    trials_path = out_dir / "trials.jsonl"
    storage_url = f"sqlite:///{out_dir / 'study.db'}"

    study = optuna.create_study(
        study_name=f"v72_cochain_{args.dataset}",
        storage=storage_url,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        load_if_exists=True,
    )

    done = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    print(f"[START] dataset={args.dataset} pooling=sheaf_cochain target={args.n_trials} done={done} bs={args.batch_size}", flush=True)

    for _ in range(max(0, args.n_trials - done)):
        if args.deadline > 0 and time.time() >= args.deadline:
            print(f"[DEADLINE] stopping tuning before trial {len(study.trials)}", flush=True)
            break
        trial = study.ask()
        hp = _sample_hp(trial)
        try:
            m = _run_once(
                dataset=args.dataset, data_root=args.data_root, hp=hp, seed=0,
                epochs=args.epochs, patience=args.patience, device=args.device,
                batch_size=args.batch_size, eval_batch_size=args.eval_batch_size,
            )
            val_f1 = float(m["val_macro_f1"])
            val_loss = float(m["val_loss"])
            if not (math.isfinite(val_f1) and math.isfinite(val_loss)):
                raise FloatingPointError("non-finite validation metric")
            obj = val_f1 - 1e-4 * min(val_loss, 10.0)
            rec = {
                "trial": trial.number,
                "status": "ok",
                "hp": hp,
                "objective": obj,
                "val_macro_f1": val_f1,
                "val_loss": val_loss,
                "val_auroc": float(m.get("val_auroc", 0.0)),
                "test_macro_f1": float(m["test_macro_f1"]),
                "test_micro_f1": float(m["test_micro_f1"]),
                "test_auroc": float(m.get("test_auroc", 0.0)),
                "final_epoch": int(m["final_epoch"]),
                "elapsed_seconds": float(m["elapsed_seconds"]),
                "num_parameters": int(m["num_parameters"]),
            }
            with trials_path.open("a", encoding="utf-8") as h:
                h.write(json.dumps(rec) + "\n")
            study.tell(trial, obj)
            print(
                f"[T{trial.number:02d}] valF1={val_f1*100:.2f} valL={val_loss:.4f} "
                f"testF1={rec['test_macro_f1']*100:.2f} AUC={rec['test_auroc']*100:.2f} "
                f"ep={rec['final_epoch']} t={rec['elapsed_seconds']:.1f}s "
                f"d={hp['d']} {hp['explicit_map_type']} L={hp['explicit_layers']} "
                f"{hp['gc_cochain_head']}/{hp['gc_cochain_pool']}/{hp['gc_cochain_lap_norm']} "
                f"lr={hp['lr']:.2e} wd={hp['weight_decay']:.0e}",
                flush=True,
            )
        except Exception as exc:
            rec = {"trial": trial.number, "status": "fail", "hp": hp, "error": f"{type(exc).__name__}: {exc}"}
            with trials_path.open("a", encoding="utf-8") as h:
                h.write(json.dumps(rec) + "\n")
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            print(f"[T{trial.number:02d}] FAIL {rec['error']}", flush=True)

    # Multi-seed validation re-ranking over Top-K seed-0 validation candidates (strictly val-only!).
    ok_rows = [json.loads(line) for line in trials_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ok_rows = [r for r in ok_rows if r.get("status") == "ok"]
    ok_rows.sort(key=lambda r: float(r["objective"]), reverse=True)
    candidates = ok_rows[: max(1, min(args.topk_rerank, len(ok_rows)))]
    print(f"\n[RERANK] Evaluating top {len(candidates)} validation candidates on seeds 0, 1, 2...", flush=True)

    rerank_results: list[dict[str, Any]] = []
    for cand in candidates:
        hp = dict(cand["hp"])
        s_rows = [
            {
                "seed": 0,
                "val_macro_f1": float(cand["val_macro_f1"]),
                "val_loss": float(cand["val_loss"]),
                "test_macro_f1": float(cand["test_macro_f1"]) * 100.0,
                "test_micro_f1": float(cand["test_micro_f1"]) * 100.0,
                "test_auroc": float(cand["test_auroc"]) * 100.0,
                "final_epoch": int(cand["final_epoch"]),
            }
        ]
        for s in (1, 2):
            m = _run_once(
                dataset=args.dataset, data_root=args.data_root, hp=hp, seed=s,
                epochs=args.epochs, patience=args.patience, device=args.device,
                batch_size=args.batch_size, eval_batch_size=args.eval_batch_size,
            )
            s_rows.append({
                "seed": s,
                "val_macro_f1": float(m["val_macro_f1"]),
                "val_loss": float(m["val_loss"]),
                "test_macro_f1": float(m["test_macro_f1"]) * 100.0,
                "test_micro_f1": float(m["test_micro_f1"]) * 100.0,
                "test_auroc": float(m.get("test_auroc", 0.0)) * 100.0,
                "final_epoch": int(m["final_epoch"]),
            })
        mean_val_f1 = statistics.mean(r["val_macro_f1"] for r in s_rows)
        mean_val_loss = statistics.mean(r["val_loss"] for r in s_rows)
        val_obj = mean_val_f1 - 1e-4 * min(mean_val_loss, 10.0)
        rerank_results.append({
            "trial": cand["trial"],
            "hp": hp,
            "val_obj_3seed": val_obj,
            "val_macro_f1_3seed": mean_val_f1 * 100.0,
            "val_loss_3seed": mean_val_loss,
            "seeds_012": s_rows,
        })
        print(
            f"[RR T{cand['trial']:02d}] val3={mean_val_f1*100:.2f} valL3={mean_val_loss:.4f} "
            f"| test3={statistics.mean(r['test_macro_f1'] for r in s_rows):.2f}±{statistics.stdev([r['test_macro_f1'] for r in s_rows]):.2f}",
            flush=True,
        )

    best_rr = max(rerank_results, key=lambda r: float(r["val_obj_3seed"]))
    best_hp = dict(best_rr["hp"])
    print(f"\n[SELECTED BY 3-SEED VAL] trial=T{best_rr['trial']} val3={best_rr['val_macro_f1_3seed']:.2f} hp={best_hp}", flush=True)

    # Complete remaining seeds for full 5-seed final evaluation (reusing seeds 0, 1, 2 from rerank).
    by_seed = {r["seed"]: r for r in best_rr["seeds_012"]}
    final_rows: list[dict[str, Any]] = []
    for s in args.final_seeds:
        if s in by_seed:
            row = by_seed[s]
        else:
            m = _run_once(
                dataset=args.dataset, data_root=args.data_root, hp=best_hp, seed=s,
                epochs=args.epochs, patience=args.patience, device=args.device,
                batch_size=args.batch_size, eval_batch_size=args.eval_batch_size,
            )
            row = {
                "seed": s,
                "val_macro_f1": float(m["val_macro_f1"]),
                "val_loss": float(m["val_loss"]),
                "test_macro_f1": float(m["test_macro_f1"]) * 100.0,
                "test_micro_f1": float(m["test_micro_f1"]) * 100.0,
                "test_auroc": float(m.get("test_auroc", 0.0)) * 100.0,
                "final_epoch": int(m["final_epoch"]),
            }
        final_rows.append(row)
        print(
            f"[FINAL s={s}] Macro={row['test_macro_f1']:.2f} Micro={row['test_micro_f1']:.2f} "
            f"AUC={row['test_auroc']:.2f} valF1={row['val_macro_f1']*100:.2f} valL={row['val_loss']:.4f} ep={row['final_epoch']}",
            flush=True,
        )

    summary = {
        "model_version": "v7.2_18aef4d_sheaf_cochain",
        "dataset": args.dataset,
        "pooling": "sheaf_cochain",
        "n_trials_completed": len(ok_rows),
        "selected_trial": best_rr["trial"],
        "selection_protocol": "3-seed validation Macro-F1 re-ranking over Top-K seed-0 val trials",
        "best_hp": best_hp,
        "test_macro_f1": _stat_pair([r["test_macro_f1"] for r in final_rows]),
        "test_micro_f1": _stat_pair([r["test_micro_f1"] for r in final_rows]),
        "test_auroc": _stat_pair([r["test_auroc"] for r in final_rows]),
        "per_seed": final_rows,
        "rerank_table": rerank_results,
    }
    (out_dir / "summary_multiseed.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[SUMMARY] {args.dataset} | sheaf_cochain | "
        f"Macro={summary['test_macro_f1']['mean']:.2f}±{summary['test_macro_f1']['std']:.2f} | "
        f"Micro={summary['test_micro_f1']['mean']:.2f}±{summary['test_micro_f1']['std']:.2f} | "
        f"AUC={summary['test_auroc']['mean']:.2f}±{summary['test_auroc']['std']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
