"""H2S-NN v7.2 Phase A2 — Targeted Architecture Diagnosis (B0..B9).

Anchors (exact v7_test winners, rerun on v7.2 codebase with corrected WISP):
  ACM : t_opt0082 (d=64, L=10, multi_view, diag, static, rel_norm=scalar, label_reuse=True, smoothing=5)
  DBLP: t_opt0103 (d=32, L=10, sum, diag, static, rel_norm=scalar, label_reuse=True, smoothing=5)

Arms (10 arms x 2 datasets x 3 seeds = 60 runs):
  B0: Original anchor (matched reference on v7.2 codebase)
  B1: Unshared dense W (explicit_share_weight=False, explicit_w_rank=0)
  B2: Unshared residual low-rank W (explicit_share_weight=False, explicit_w_rank=d//2)
  B3: Shared residual low-rank W (explicit_share_weight=True, explicit_w_rank=d//2)
  B4: Alternate readout (sum on ACM, multi_view on DBLP)
  B5: Existing relation-aware 1-hop residual (explicit_rel_1hop=True; symmetric self-inverse fix)
  B6: Structural residual path (explicit_path_residual=True, parameter-free Soft-RMS)
  B7: B6 + B2 interaction (explicit_path_residual=True + unshared residual W rank d//2)
  B8: Fixed LP/HP restriction maps (explicit_fixed_lphp=True)
  B9: Matched ego-only control of B6 (explicit_path_residual=True, arm="no_path_cells")

Logs per-arm 3-seed selected test/val, retrospective oracle & regret, offline S5 / S5+Loss replay,
paired deltas vs B0 (and B6 vs B9), training diagnostics at exact best_epoch from
best_test_metrics.json (asserted), eval-mode diagnostics on reloaded best.pt, face knockout
Delta_face, across-draw logit variance, W identity deviation, and total/active param counts.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.configs.config import EVAL_DRAW_SEED_STRIDE, TrainConfig
from src.data.dataset import build_dataset, build_node_classification_paths
from src.models.h2snn_model import H2SNN, ModelDims
from src.trainers.trainer import label_input_rows, label_rows
from src.utils.misc import compute_classification_metrics, seed_everything


ANCHOR_CONFIGS: dict[str, dict[str, Any]] = {
    "acm": {
        "ablation": {"coupling": "symmetric"},
        "checkpoint_metric": "macro_f1",
        "checkpoint_mode": "max",
        "checkpoint_smoothing": 5,
        "checkpoint_tie_break": "none",
        "data": {
            "acm_split_seed": 42,
            "acm_val_ratio": 0.2,
            "dataset_name": "acm",
            "eval_draws": 8,
            "face_sample_k": 50,
            "feature_normalization": "none",
            "resample_paths": False,
            "root": "data",
            "wisp_max_length": 2,
            "wisp_stratified": True,
            "wisp_walks_per_anchor": 64,
        },
        "device": "cuda",
        "log_every": 10,
        "model": {
            "arm": "full",
            "classifier_dropout": 0.18916406968343927,
            "classifier_hidden_dim": 128,
            "classifier_type": "linear",
            "d": 64,
            "d_r": 16,
            "edge_mlp_hidden_dim": 128,
            "encoder_dropout": 0.6150452235682515,
            "explicit_alpha_init": 0.1,
            "explicit_aug_degree": True,
            "explicit_edge_mlp_hidden_dim": 64,
            "explicit_fixed_lphp": False,
            "explicit_free_beta": True,
            "explicit_layer_dropout": 0.4760027186617905,
            "explicit_layers": 10,
            "explicit_map_type": "diag",
            "explicit_no_weight": False,
            "explicit_path_layers": 2,
            "explicit_path_residual": False,
            "explicit_readout_mode": "multi_view",
            "explicit_rel_1hop": False,
            "explicit_rel_norm": True,
            "explicit_rel_norm_mode": "scalar",
            "explicit_share_weight": True,
            "explicit_static_maps": True,
            "explicit_two_branch": True,
            "explicit_w_rank": 0,
            "face_mlp_hidden_dim": 64,
            "featureless_init": "type_only",
            "input_dropout": 0.8855131967292468,
            "label_channel_hops": 0,
            "label_dropout": 0.2,
            "label_mask_rate": 0.5,
            "node_bottleneck_dim": 64,
            "orthogonal_map": "fasthpp",
            "propagation": "explicit_anchored",
            "solver_max_iterations": 100,
            "solver_tolerance": 0.0001,
            "solver_warmup_epochs": 10,
            "solver_warmup_tolerance": 0.001,
            "tau_init": 1.0,
            "use_label_reuse": True,
        },
        "optim": {
            "lr": 0.0006184836467369659,
            "name": "adamw",
            "scheduler": "reduce_on_plateau",
            "weight_decay": 0.01,
        },
    },
    "dblp": {
        "ablation": {"coupling": "symmetric"},
        "checkpoint_metric": "macro_f1",
        "checkpoint_mode": "max",
        "checkpoint_smoothing": 5,
        "checkpoint_tie_break": "none",
        "data": {
            "dataset_name": "dblp",
            "eval_draws": 8,
            "face_sample_k": 50,
            "feature_normalization": "none",
            "resample_paths": True,
            "root": "data",
            "wisp_max_length": 3,
            "wisp_stratified": True,
            "wisp_walks_per_anchor": 16,
        },
        "device": "cuda",
        "log_every": 10,
        "model": {
            "arm": "full",
            "classifier_dropout": 0.457919603607501,
            "classifier_hidden_dim": 128,
            "classifier_type": "mlp",
            "d": 32,
            "d_r": 16,
            "edge_mlp_hidden_dim": 128,
            "encoder_dropout": 0.7970349022934087,
            "explicit_alpha_init": 0.1,
            "explicit_aug_degree": True,
            "explicit_edge_mlp_hidden_dim": 64,
            "explicit_fixed_lphp": False,
            "explicit_free_beta": True,
            "explicit_layer_dropout": 0.1631862936096196,
            "explicit_layers": 10,
            "explicit_map_type": "diag",
            "explicit_no_weight": False,
            "explicit_path_layers": 2,
            "explicit_path_residual": False,
            "explicit_readout_mode": "sum",
            "explicit_rel_1hop": False,
            "explicit_rel_norm": True,
            "explicit_rel_norm_mode": "scalar",
            "explicit_share_weight": True,
            "explicit_static_maps": True,
            "explicit_two_branch": True,
            "explicit_w_rank": 0,
            "face_mlp_hidden_dim": 64,
            "featureless_init": "type_only",
            "input_dropout": 0.7028868993613766,
            "label_channel_hops": 0,
            "label_dropout": 0.2,
            "label_mask_rate": 0.5,
            "node_bottleneck_dim": 64,
            "orthogonal_map": "fasthpp",
            "propagation": "explicit_anchored",
            "solver_max_iterations": 100,
            "solver_tolerance": 0.0001,
            "solver_warmup_epochs": 10,
            "solver_warmup_tolerance": 0.001,
            "tau_init": 1.0,
            "use_label_reuse": True,
        },
        "optim": {
            "lr": 0.010093011287780259,
            "name": "adamw",
            "scheduler": "cosine_restarts",
            "weight_decay": 0.0001,
        },
    },
}


def build_arms(cell: str, data_root: str) -> list[tuple[str, dict[str, Any]]]:
    if cell not in ANCHOR_CONFIGS:
        raise ValueError(f"Unsupported cell {cell!r}; expected one of {sorted(ANCHOR_CONFIGS)}.")
    b0 = copy.deepcopy(ANCHOR_CONFIGS[cell])
    b0["data"]["root"] = data_root
    d = int(b0["model"]["d"])
    half_rank = d // 2
    alt_readout = "sum" if b0["model"]["explicit_readout_mode"] == "multi_view" else "multi_view"

    def mod(base: dict[str, Any], *, model: dict[str, Any] | None = None, data: dict[str, Any] | None = None):
        out = copy.deepcopy(base)
        if data:
            out["data"].update(data)
        if model:
            out["model"].update(model)
        # Validate eagerly against TrainConfig
        TrainConfig.from_dict(copy.deepcopy(out))
        return out

    arms: list[tuple[str, dict[str, Any]]] = [
        ("B0", mod(b0)),
        ("B1", mod(b0, model={"explicit_share_weight": False, "explicit_w_rank": 0})),
        ("B2", mod(b0, model={"explicit_share_weight": False, "explicit_w_rank": half_rank})),
        ("B3", mod(b0, model={"explicit_share_weight": True, "explicit_w_rank": half_rank})),
        ("B4", mod(b0, model={"explicit_readout_mode": alt_readout})),
        ("B5", mod(b0, model={"explicit_rel_1hop": True})),
        ("B6", mod(b0, model={"explicit_path_residual": True})),
        ("B7", mod(b0, model={"explicit_path_residual": True, "explicit_share_weight": False, "explicit_w_rank": half_rank})),
        ("B8", mod(b0, model={"explicit_fixed_lphp": True})),
        ("B9", mod(b0, model={"explicit_path_residual": True, "arm": "no_path_cells"})),
    ]
    return arms


def replay_metrics_rows(rows: list[dict[str, Any]], *, best_epoch: int, smoothing: int = 5) -> dict[str, Any]:
    """Read exact training/val/test row at `best_epoch` (asserted) and compute offline
    retrospective oracle, epoch regret, S5, and S5+Loss replay."""
    if not rows:
        return {}
    matching = [r for r in rows if int(r["epoch"]) == best_epoch]
    if not matching:
        raise RuntimeError(f"best_epoch={best_epoch} not found in metrics.jsonl (epochs={[r['epoch'] for r in rows[:5]]}...)")
    best_row = matching[0]
    assert int(best_row["epoch"]) == best_epoch

    # Retrospective oracle across all logged epochs
    oracle_row = max(rows, key=lambda r: float(r["test"]["macro_f1"]))
    oracle_ep = int(oracle_row["epoch"])
    oracle_test = float(oracle_row["test"]["macro_f1"])

    # Offline S5 and S5+Loss replay
    val_hist: list[float] = []
    s5_best_score = float("-inf")
    s5_best_row = rows[0]
    s5l_best_score = float("-inf")
    s5l_best_loss = float("inf")
    s5l_best_row = rows[0]
    eps = 1e-12
    for row in rows:
        val_hist.append(float(row["val"]["macro_f1"]))
        window = val_hist[max(0, len(val_hist) - smoothing):]
        sm = sum(window) / float(len(window))
        vloss = float(row["val"]["loss"])
        if sm > s5_best_score:
            s5_best_score = sm
            s5_best_row = row
        if (sm > s5l_best_score + eps) or (abs(sm - s5l_best_score) <= eps and vloss < s5l_best_loss - eps):
            s5l_best_score = sm
            s5l_best_loss = vloss
            s5l_best_row = row

    diag_keys = (
        "effective_edge_update_rms", "effective_path_update_rms",
        "edge_update_rms", "path_update_rms",
        "structural_residual_rms", "structural_residual_norm_rms",
        "effective_structural_residual_rms", "structural_gate_value",
        "rel_1hop_rms", "rel_1hop_w_abs_mean",
        "edge_W_identity_deviation", "edge_W_frobenius_norm",
        "path_W_identity_deviation", "path_W_frobenius_norm",
        "beta_abs_sum_mean", "two_branch_path_w_mean", "two_branch_edge_w_mean", "two_branch_ego_w_mean",
        "target_path_gate_mean", "target_path_gate_std",
        "target_edge_gate_mean", "target_ego_gate_mean", "target_structural_gate_mean",
        "structural_gate_std", "target_structural_gate_std",
        "transport_norm_L2", "transport_norm_L3", "transport_norm_L4",
        "explicit_alpha", "path_w_mean", "path_w_max",
    )
    tr_best = best_row["train"]
    train_diag: dict[str, float] = {k: float(tr_best[k]) for k in diag_keys if k in tr_best}
    train_diag["best_train_f1"] = float(tr_best["macro_f1"])
    train_diag["best_val_loss"] = float(best_row["val"]["loss"])
    train_diag["best_val_f1_raw"] = float(best_row["val"]["macro_f1"])
    train_diag["end_train_f1"] = float(rows[-1]["train"]["macro_f1"])
    train_diag["end_val_loss"] = float(rows[-1]["val"]["loss"])

    selected_test = float(best_row["test"]["macro_f1"])
    return {
        "best_epoch_verified": int(best_row["epoch"]),
        "logged_test_f1_at_best_epoch": selected_test,
        "oracle_epoch": oracle_ep,
        "oracle_test_f1": oracle_test,
        "epoch_regret": float(oracle_test - selected_test),
        "replay_s5_epoch": int(s5_best_row["epoch"]),
        "replay_s5_test_f1": float(s5_best_row["test"]["macro_f1"]),
        "replay_s5_loss_epoch": int(s5l_best_row["epoch"]),
        "replay_s5_loss_test_f1": float(s5l_best_row["test"]["macro_f1"]),
        "train_diag_at_best_epoch": train_diag,
    }


def _count_active_params(model: H2SNN, cfg: TrainConfig) -> tuple[int, int]:
    """Return `(total_params, active_params)` excluding unused path modules under `arm=no_path_cells`."""
    total = sum(p.numel() for p in model.parameters())
    if cfg.model.arm != "no_path_cells":
        return total, total
    inactive = 0
    for name, p in model.named_parameters():
        if (name.startswith("path_encoder.") or name.startswith("path_gate.")
                or name.startswith("path_log_weight")
                or name.startswith("explicit_path_channel_gate.")
                or name.startswith("explicit_encoder.path_layers_list.")
                or name.startswith("explicit_encoder.theta_alpha_path")
                or name.startswith("explicit_encoder.path_layer_weights")):
            inactive += p.numel()
    return total, total - inactive


def _eval_checkpoint_diagnostics(exp_dir: Path, bt: dict[str, Any], device: str) -> dict[str, Any]:
    """Reload saved `best.pt`, verify eval parity, run face knockout & across-draw variance,
    and read exact `best_epoch` training diagnostics + offline replay."""
    cfg_path = exp_dir / "config.yaml"
    ckpt_path = exp_dir / "checkpoints" / "best.pt"
    if not (cfg_path.exists() and ckpt_path.exists()):
        return {}
    cfg = TrainConfig.from_dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
    cfg.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    seed_everything(cfg.seed, cfg.device)

    data = build_dataset(cfg)
    dims = ModelDims.from_prepared_data(data)
    if cfg.data.path_source == "wisp":
        dims = dims._replace(path_actions=True)
    model = H2SNN(cfg, dims).to(cfg.device)
    ckpt = torch.load(ckpt_path, map_location=cfg.device, weights_only=False)
    state = (
        ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt
        else ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt
        else ckpt
    )
    model.load_state_dict(state)
    model.eval()
    n_params, active_params = _count_active_params(model, cfg)

    prepared_dev = data.to(cfg.device)
    if cfg.model.use_label_reuse:
        lrows = label_rows(prepared_dev.target_y, prepared_dev.num_classes, prepared_dev.is_multilabel)
        prepared_dev = replace(prepared_dev, label_input=label_input_rows(lrows, prepared_dev.target_train_mask))

    draws = [prepared_dev]
    for k in range(1, max(1, int(cfg.data.eval_draws))):
        groups = build_node_classification_paths(
            config=cfg,
            fact_layer=data.fact_layer,
            node_slices=data.node_slices,
            node_type=data.node_type,
            node_type_names=data.node_type_names,
            edge_index=data.edge_index,
            edge_type=data.edge_type,
            relation_tuples=data.relation_tuples,
            seed=cfg.seed + EVAL_DRAW_SEED_STRIDE * k,
            proposal=None,
        )
        draws.append(replace(prepared_dev, face_groups=tuple(g.to(cfg.device) for g in groups)))

    test_mask = prepared_dev.target_test_mask
    y_test = prepared_dev.target_y[test_mask]
    draw_logits = []
    draw_probs = []
    eval_diag_draw0: dict[str, float] = {}
    with torch.no_grad():
        for idx, d_k in enumerate(draws):
            out_k = model(d_k, epoch=-1)
            if idx == 0:
                eval_diag_draw0 = dict(model.last_path_stats)
            lk = out_k.logits[test_mask]
            draw_logits.append(lk)
            draw_probs.append(torch.softmax(lk, dim=-1))
        mean_probs = torch.stack(draw_probs, dim=0).mean(dim=0)
        m_full = compute_classification_metrics(mean_probs.clamp_min(1e-12).log(), y_test)["macro_f1"]
        logit_var = float(torch.stack(draw_logits, dim=0).var(dim=0, unbiased=True).mean()) if len(draw_logits) > 1 else 0.0

        # Inference face knockout: pass empty face_groups on identical checkpoint weights
        d_nf = replace(prepared_dev, face_groups=())
        logits_nf = model(d_nf, epoch=-1).logits[test_mask]
        m_nf = compute_classification_metrics(logits_nf, y_test)["macro_f1"]

    best_epoch = int(bt["best_epoch"])
    ml = exp_dir / "metrics.jsonl"
    replay: dict[str, Any] = {}
    if ml.exists():
        rows = [json.loads(line) for line in ml.read_text(encoding="utf-8").splitlines() if line.strip()]
        if rows:
            replay = replay_metrics_rows(rows, best_epoch=best_epoch, smoothing=int(cfg.checkpoint_smoothing))

    return {
        "n_params": int(n_params),
        "active_params": int(active_params),
        "eval_test_f1": float(m_full),
        "knockout_test_f1": float(m_nf),
        "delta_face_knockout": float(m_full - m_nf),
        "across_draw_logit_var": float(logit_var),
        "eval_diag_at_best_ckpt": eval_diag_draw0,
        **replay,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["acm", "dblp"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", type=str, nargs="*", default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dump_configs", action="store_true", help="Print resolved configs for selected arms and exit.")
    args = ap.parse_args()

    arms = build_arms(args.cell, args.data_root)
    if args.arms:
        allow = set(args.arms)
        arms = [(name, cfg) for name, cfg in arms if name in allow]

    if args.dump_configs:
        b0_cfg = dict(build_arms(args.cell, args.data_root))[ "B0" ]
        for arm_name, cfg in arms:
            diffs = {}
            for sec in ("data", "model", "optim"):
                for k, v in cfg[sec].items():
                    if b0_cfg[sec].get(k) != v:
                        diffs[f"{sec}.{k}"] = v
            resolved = TrainConfig.from_dict(copy.deepcopy(cfg))
            print(
                f"{args.cell} {arm_name}: epochs={resolved.epochs} patience={resolved.early_stopping_patience} "
                f"smoothing={resolved.checkpoint_smoothing} tie_break={resolved.checkpoint_tie_break} "
                f"diffs_vs_B0={diffs}"
            )
        return

    args.out.mkdir(parents=True, exist_ok=True)
    arm_dir = args.out / "arm_summaries"
    arm_dir.mkdir(parents=True, exist_ok=True)
    arm_results: dict[str, dict[str, Any]] = {}

    # Load any previously finished arm summaries (e.g. B0 or B9 from another shard) for paired deltas
    for existing in sorted(arm_dir.glob(f"{args.cell}__*.json")):
        rec_e = json.loads(existing.read_text(encoding="utf-8"))
        arm_results[rec_e["arm"]] = rec_e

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
            print(
                f"  {exp_name}: ep={per_seed[seed]['best_epoch']} "
                f"test={per_seed[seed]['test_f1']*100:.2f}% "
                f"oracle={per_seed[seed].get('oracle_test_f1', 0)*100:.2f}% "
                f"regret={per_seed[seed].get('epoch_regret', 0)*100:.2f}pp "
                f"s5l={per_seed[seed].get('replay_s5_loss_test_f1', 0)*100:.2f}% "
                f"d_face={per_seed[seed].get('delta_face_knockout', 0)*100:+.2f}pp "
                f"params={per_seed[seed].get('n_params', 0)}/{per_seed[seed].get('active_params', 0)}",
                flush=True,
            )

        ok_seeds = [s for s in args.seeds if s in per_seed and not per_seed[s].get("failed")]
        tests = [per_seed[s]["test_f1"] for s in ok_seeds]
        vals = [per_seed[s]["val_f1"] for s in ok_seeds]
        oracles = [per_seed[s].get("oracle_test_f1", 0.0) for s in ok_seeds]
        regrets = [per_seed[s].get("epoch_regret", 0.0) for s in ok_seeds]
        s5l_tests = [per_seed[s].get("replay_s5_loss_test_f1", 0.0) for s in ok_seeds]
        dfaces = [per_seed[s].get("delta_face_knockout", 0.0) for s in ok_seeds]
        lvars = [per_seed[s].get("across_draw_logit_var", 0.0) for s in ok_seeds]
        rec: dict[str, Any] = {
            "cell": args.cell,
            "arm": arm_name,
            "ok": len(ok_seeds),
            "total": len(args.seeds),
            "test_mean": statistics.mean(tests) if tests else 0.0,
            "test_std": statistics.stdev(tests) if len(tests) >= 2 else 0.0,
            "val_mean": statistics.mean(vals) if vals else 0.0,
            "val_std": statistics.stdev(vals) if len(vals) >= 2 else 0.0,
            "oracle_mean": statistics.mean(oracles) if oracles else 0.0,
            "oracle_std": statistics.stdev(oracles) if len(oracles) >= 2 else 0.0,
            "regret_mean": statistics.mean(regrets) if regrets else 0.0,
            "s5_loss_mean": statistics.mean(s5l_tests) if s5l_tests else 0.0,
            "delta_face_mean": statistics.mean(dfaces) if dfaces else 0.0,
            "logit_var_mean": statistics.mean(lvars) if lvars else 0.0,
            "n_params": per_seed[ok_seeds[0]].get("n_params", 0) if ok_seeds else 0,
            "active_params": per_seed[ok_seeds[0]].get("active_params", 0) if ok_seeds else 0,
            "per_seed": {str(s): per_seed[s] for s in ok_seeds},
            "seconds": round(time.time() - t0, 1),
        }
        for ref_name in ("B0", "B9"):
            if ref_name in arm_results:
                ref_ps = arm_results[ref_name]["per_seed"]
                paired = [per_seed[s]["test_f1"] - ref_ps[str(s)]["test_f1"]
                          for s in ok_seeds if str(s) in ref_ps]
                paired_oracle = [per_seed[s].get("oracle_test_f1", 0.0) - ref_ps[str(s)].get("oracle_test_f1", 0.0)
                                 for s in ok_seeds if str(s) in ref_ps]
                if paired:
                    rec[f"paired_delta_vs_{ref_name}"] = statistics.mean(paired)
                    rec[f"paired_wins_vs_{ref_name}"] = sum(1 for dlt in paired if dlt > 0.0)
                if paired_oracle:
                    rec[f"paired_oracle_delta_vs_{ref_name}"] = statistics.mean(paired_oracle)
        arm_results[arm_name] = rec
        (arm_dir / f"{args.cell}__{arm_name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        db0_str = (
            f"{rec['paired_delta_vs_B0']*100:+.2f}pp"
            if "paired_delta_vs_B0" in rec else "N/A"
        )
        print(
            f"[SUMMARY] {args.cell} {arm_name}: "
            f"test={rec['test_mean']*100:.2f}+/-{rec['test_std']*100:.2f}% "
            f"oracle={rec['oracle_mean']*100:.2f}% regret={rec['regret_mean']*100:.2f}pp "
            f"s5l={rec['s5_loss_mean']*100:.2f}% "
            f"d_face={rec['delta_face_mean']*100:+.2f}pp "
            f"dB0={db0_str} "
            f"params={rec['n_params']}/{rec['active_params']} ({rec['seconds']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
