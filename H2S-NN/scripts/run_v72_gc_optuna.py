"""Optuna TPE tuning + 5-seed final evaluation for v7.2 (`18aef4d`) Graph Classification + WISP.

Follows HetSheaf's exact protocol (spec v1.15 §6 GC):
- One fixed random 80/10/10 split (`torch.randperm`, seed 42) across all seeds.
- Constant node feature 1; node/edge types from TU label one-hot argmax.
- Early stopping on validation loss (strict improvement, patience 50, max 500 epochs).
- Test metrics are computed with the final weights; configurations are selected by the
  validation Macro-F1 of those final weights (tie-break: lower validation loss).
- Uses `exp/v72-gc-speed` exact optimizations: `int64` packed WISP `_merge_cells`,
  `graph_batch_size` / `graph_eval_batch_size`, graph-weighted loss, and `_eval_cache`.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import statistics
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import optuna  # noqa: E402
import torch  # noqa: E402

from src.configs.config import TrainConfig  # noqa: E402
from src.data.graph_classification_dataset import build_graph_classification_dataset  # noqa: E402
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
    pooling: str,
) -> TrainConfig:
    two_branch = bool(hp["explicit_two_branch"])
    return TrainConfig.from_dict({
        "data": {
            "dataset_name": dataset,
            "root": data_root,
            "graph_batch_size": batch_size,
            "graph_eval_batch_size": eval_batch_size,
            "wisp_walks_per_anchor": int(hp["wisp_walks_per_anchor"]),
            "wisp_max_length": int(hp["wisp_max_length"]),
        },
        "model": {
            "d": int(hp["d"]),
            "propagation": "explicit_anchored",
            "arm": "full",
            "explicit_map_type": str(hp["explicit_map_type"]),
            "explicit_layers": int(hp["explicit_layers"]),
            "explicit_two_branch": two_branch,
            "explicit_path_residual": two_branch,
            "explicit_path_layers": int(hp.get("explicit_path_layers", 1)) if two_branch else 1,
            "explicit_static_maps": True,
            "explicit_layer_dropout": float(hp["explicit_layer_dropout"]),
            "graph_pooling": pooling,
            "classifier_hidden_dim": int(hp["classifier_hidden_dim"]),
            "classifier_dropout": float(hp["classifier_dropout"]),
            "feature_dropout": float(hp.get("feature_dropout", 0.0)),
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
        "log_every": 100,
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
    pooling: str,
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
            pooling=pooling,
        )
        fold = build_graph_classification_dataset(cfg)
        model = build_graph_classification_model(cfg, fold.dims)
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)
        logger = ExperimentLogger(cfg.exp_dir)
        ckpt = Checkpointer(cfg.exp_dir, metric="macro_f1", mode="max")
        trainer = GraphClassificationTrainer(model, opt, None, cfg, logger, ckpt)
        t0 = time.perf_counter()
        trainer.fit(fold)
        elapsed = time.perf_counter() - t0
        metrics = dict(trainer._best_test_metrics or {})
        logger.close()
    metrics["elapsed_seconds"] = elapsed
    metrics["num_parameters"] = num_params
    return metrics


def _sample_hp(trial: optuna.Trial) -> dict[str, Any]:
    two_branch = trial.suggest_categorical("explicit_two_branch", [False, True])
    return {
        "d": trial.suggest_categorical("d", [16, 32, 64, 128]),
        "explicit_map_type": trial.suggest_categorical("explicit_map_type", ["ortho2", "diag"]),
        "explicit_layers": trial.suggest_categorical("explicit_layers", [2, 3, 4, 6]),
        "explicit_two_branch": two_branch,
        "explicit_path_layers": (
            trial.suggest_categorical("explicit_path_layers", [1, 2]) if two_branch else 1
        ),
        "wisp_walks_per_anchor": trial.suggest_categorical("wisp_walks_per_anchor", [8, 16, 32]),
        "wisp_max_length": trial.suggest_categorical("wisp_max_length", [3, 4]),
        "classifier_hidden_dim": trial.suggest_categorical("classifier_hidden_dim", [32, 64, 128, 256]),
        "classifier_dropout": trial.suggest_float("classifier_dropout", 0.1, 0.7),
        "explicit_layer_dropout": trial.suggest_float("explicit_layer_dropout", 0.0, 0.5),
        "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        "weight_decay": trial.suggest_categorical(
            "weight_decay", [1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]
        ),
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
    parser.add_argument("--pooling", default="sheaf_gauge", choices=["mean", "max", "add", "attention", "sheaf_gauge"])
    parser.add_argument("--n_trials", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--deadline", type=float, default=0.0, help="Unix timestamp soft deadline for trials.")
    parser.add_argument("--final_seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    logging.disable(logging.INFO)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    trials_path = out_dir / "trials.jsonl"
    storage_url = f"sqlite:///{out_dir / 'study.db'}"

    study = optuna.create_study(
        study_name=f"v72_gc_{args.dataset}_{args.pooling}",
        storage=storage_url,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        load_if_exists=True,
    )

    done = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    print(f"[START] dataset={args.dataset} pooling={args.pooling} target_trials={args.n_trials} already_done={done}", flush=True)

    for _ in range(max(0, args.n_trials - done)):
        if args.deadline > 0 and time.time() >= args.deadline:
            print(f"[DEADLINE] stopping tuning before trial {len(study.trials)}", flush=True)
            break
        trial = study.ask()
        hp = _sample_hp(trial)
        try:
            m = _run_once(
                dataset=args.dataset,
                data_root=args.data_root,
                hp=hp,
                seed=0,
                epochs=args.epochs,
                patience=args.patience,
                device=args.device,
                batch_size=args.batch_size,
                eval_batch_size=args.eval_batch_size,
                pooling=args.pooling,
            )
            val_f1 = float(m["val_macro_f1"])
            val_loss = float(m["val_loss"])
            if not (math.isfinite(val_f1) and math.isfinite(val_loss)):
                raise FloatingPointError("non-finite validation metric")
            # Select by validation Macro-F1 of final weights; tiny tie-break favors lower val_loss.
            objective = val_f1 - 1e-4 * min(val_loss, 10.0)
            record = {
                "trial": trial.number,
                "status": "ok",
                "hp": hp,
                "objective": objective,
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
            with trials_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            study.tell(trial, objective)
            print(
                f"[T{trial.number:02d}] valF1={val_f1*100:.2f} valL={val_loss:.4f} "
                f"testF1={record['test_macro_f1']*100:.2f} testAUC={record['test_auroc']*100:.2f} "
                f"ep={record['final_epoch']} t={record['elapsed_seconds']:.1f}s "
                f"d={hp['d']} {hp['explicit_map_type']} L={hp['explicit_layers']} "
                f"2b={int(hp['explicit_two_branch'])} r={hp['wisp_walks_per_anchor']} lr={hp['lr']:.2e} wd={hp['weight_decay']:.0e}",
                flush=True,
            )
        except Exception as exc:
            record = {"trial": trial.number, "status": "fail", "hp": hp, "error": f"{type(exc).__name__}: {exc}"}
            with trials_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            print(f"[T{trial.number:02d}] FAIL {record['error']}", flush=True)

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        raise RuntimeError(f"No completed trials for {args.dataset}.")

    best_trial = study.best_trial
    best_hp = dict(best_trial.params)
    best_hp.setdefault("explicit_path_layers", 1)
    print(f"[BEST] trial={best_trial.number} obj={best_trial.value:.5f} hp={best_hp}", flush=True)

    final_rows: list[dict[str, Any]] = []
    for s in args.final_seeds:
        m = _run_once(
            dataset=args.dataset,
            data_root=args.data_root,
            hp=best_hp,
            seed=s,
            epochs=args.epochs,
            patience=args.patience,
            device=args.device,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            pooling=args.pooling,
        )
        row = {
            "seed": s,
            "val_macro_f1": float(m["val_macro_f1"]),
            "val_loss": float(m["val_loss"]),
            "val_auroc": float(m.get("val_auroc", 0.0)),
            "test_macro_f1": float(m["test_macro_f1"]) * 100.0,
            "test_micro_f1": float(m["test_micro_f1"]) * 100.0,
            "test_auroc": float(m.get("test_auroc", 0.0)) * 100.0,
            "final_epoch": int(m["final_epoch"]),
            "elapsed_seconds": float(m["elapsed_seconds"]),
            "num_parameters": int(m["num_parameters"]),
        }
        final_rows.append(row)
        print(
            f"[FINAL s={s}] Macro={row['test_macro_f1']:.2f} Micro={row['test_micro_f1']:.2f} "
            f"AUC={row['test_auroc']:.2f} valL={row['val_loss']:.4f} ep={row['final_epoch']} t={row['elapsed_seconds']:.1f}s",
            flush=True,
        )

    summary = {
        "model_version": "v7.2_18aef4d_gc_speed",
        "dataset": args.dataset,
        "pooling": args.pooling,
        "n_trials_completed": len(complete),
        "n_trials_target": args.n_trials,
        "best_trial_number": best_trial.number,
        "best_hp": best_hp,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "test_macro_f1": _stat_pair([r["test_macro_f1"] for r in final_rows]),
        "test_micro_f1": _stat_pair([r["test_micro_f1"] for r in final_rows]),
        "test_auroc": _stat_pair([r["test_auroc"] for r in final_rows]),
        "per_seed": final_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[SUMMARY] {args.dataset} | {args.pooling} | "
        f"Macro={summary['test_macro_f1']['mean']:.2f}±{summary['test_macro_f1']['std']:.2f} | "
        f"Micro={summary['test_micro_f1']['mean']:.2f}±{summary['test_micro_f1']['std']:.2f} | "
        f"AUC={summary['test_auroc']['mean']:.2f}±{summary['test_auroc']['std']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
