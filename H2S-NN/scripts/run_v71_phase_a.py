"""H2S-NN v7.1 Phase A — Controlled 3-seed test-only smoke experiments (B0, A1..A8).

Follows GPT Astra's test-only architectural diagnosis plan:
  B0: Common control (diag + tanh + dynamic + multi_view + rel_norm + linear head + scalar_lr_scale=3)
  A1: B0 + explicit_path_transport=unit
  A2: B0 + explicit_map_type=ortho2
  A3: A2 + explicit_static_maps=True
  A4: A3 + feature_projection_policy=shared_feature_space (ACM; skipped on DBLP)
  A5: A3 + wisp_stratified=True (corrected unbiased per-length stratification)
  A6: A3 + arm=no_path_cells (retrained no-face control)
  A7: A3 + explicit_readout_mode=sum (competitive softmax gate vs multi_view)
  A8: A3 + shared_feature_space + wisp_stratified=True (ACM combined A4+A5)

Logs per-arm 3-seed test/val mean +/- std, paired deltas vs B0 and A3, parameter count,
best-epoch sheaf diagnostics, inference face-knockout Delta_face, and fixed-checkpoint
across-draw logit variance across 8 independent WISP draws.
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
from src.utils.misc import compute_classification_metrics, seed_everything


def _base_control(cell: str, data_root: str) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "data": {
            "dataset_name": cell,
            "root": data_root,
            "path_source": "wisp",
            "fact_layer": "tied",
            "feature_normalization": "none",
            "wisp_max_length": 4,
            "wisp_walks_per_anchor": 32,
            "wisp_stratified": False,
            "wisp_proposal": "uniform",
            "resample_paths": True,
            "eval_draws": 8,
            "face_sample_k": 50,
        },
        "model": {
            "propagation": "explicit_anchored",
            "arm": "full",
            "d": 32,
            "d_r": 16,
            "node_bottleneck_dim": 0,
            "featureless_init": "type_only",
            "feature_projection_policy": "type_specific",
            "explicit_layers": 8,
            "explicit_path_layers": 2,
            "explicit_map_type": "diag",
            "explicit_path_transport": "tanh",
            "explicit_path_mode": "full",
            "explicit_two_branch": True,
            "explicit_readout_mode": "multi_view",
            "explicit_aug_degree": True,
            "explicit_rel_norm": True,
            "explicit_rel_norm_mode": "scalar",
            "explicit_static_maps": False,
            "explicit_share_weight": True,
            "explicit_no_weight": False,
            "explicit_free_beta": False,
            "explicit_fixed_lphp": False,
            "explicit_edge_mlp_hidden_dim": 64,
            "face_mlp_hidden_dim": 64,
            "classifier_hidden_dim": 128,
            "classifier_type": "linear",
            "input_dropout": 0.70,
            "encoder_dropout": 0.60,
            "explicit_layer_dropout": 0.15,
            "classifier_dropout": 0.10,
            "use_label_reuse": False,
            "label_channel_hops": 0,
            "orthogonal_map": "fasthpp",
            "tau_init": 1.0,
        },
        "ablation": {"coupling": "symmetric"},
        "optim": {
            "name": "adamw",
            "lr": 0.002,
            "weight_decay": 0.01,
            "scalar_lr_scale": 3.0,
            "scheduler": "none",
        },
        "epochs": 150,
        "early_stopping_patience": 35,
        "checkpoint_metric": "macro_f1",
        "checkpoint_mode": "max",
        "checkpoint_smoothing": 1,
        "log_every": 10,
        "device": "cuda",
    }
    if cell == "acm":
        cfg["data"]["acm_val_ratio"] = 0.2
        cfg["data"]["acm_split_seed"] = 42
    return cfg


def build_arms(cell: str, data_root: str) -> list[tuple[str, dict[str, Any]]]:
    b0 = _base_control(cell, data_root)

    def mod(base: dict[str, Any], *, data: dict[str, Any] | None = None, model: dict[str, Any] | None = None):
        out = copy.deepcopy(base)
        if data:
            out["data"].update(data)
        if model:
            out["model"].update(model)
        return out

    a1 = mod(b0, model={"explicit_path_transport": "unit"})
    a2 = mod(b0, model={"explicit_map_type": "ortho2"})
    a3 = mod(a2, model={"explicit_static_maps": True})
    a4 = mod(a3, model={"feature_projection_policy": "shared_feature_space"})
    a5 = mod(a3, data={"wisp_stratified": True})
    a6 = mod(a3, model={"arm": "no_path_cells"})
    a7 = mod(a3, model={"explicit_readout_mode": "sum"})
    a8 = mod(a4, data={"wisp_stratified": True})

    arms = [("B0", b0), ("A1", a1), ("A2", a2), ("A3", a3)]
    if cell != "dblp":
        arms.append(("A4", a4))
    arms.extend([("A5", a5), ("A6", a6), ("A7", a7)])
    if cell != "dblp":
        arms.append(("A8", a8))
    return arms


def _eval_checkpoint_diagnostics(exp_dir: Path, device: str) -> dict[str, Any]:
    """Load saved best.pt and compute:
    - exact test/val macro-F1 (8-draw mean)
    - inference face-knockout Delta_face = M_test(G, F) - M_test(G, empty)
    - fixed-checkpoint across-draw logit variance across 8 independent WISP draws
    - parameter count and best-epoch logged sheaf diagnostics
    """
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
    n_params = sum(p.numel() for p in model.parameters())

    prepared_dev = data.to(cfg.device)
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
    with torch.no_grad():
        for d_k in draws:
            out_k = model(d_k)
            lk = out_k.logits[test_mask]
            draw_logits.append(lk)
            draw_probs.append(torch.softmax(lk, dim=-1))
        mean_probs = torch.stack(draw_probs, dim=0).mean(dim=0)
        m_full = compute_classification_metrics(mean_probs.clamp_min(1e-12).log(), y_test)["macro_f1"]
        logit_var = float(torch.stack(draw_logits, dim=0).var(dim=0, unbiased=True).mean()) if len(draw_logits) > 1 else 0.0

        # Face knockout: pass empty face_groups on the same checkpoint
        d_nf = replace(prepared_dev, face_groups=())
        logits_nf = model(d_nf).logits[test_mask]
        m_nf = compute_classification_metrics(logits_nf, y_test)["macro_f1"]

    # Read best epoch metrics + diagnostics from metrics.jsonl
    best_ep = -1
    best_diag: dict[str, float] = {}
    ml = exp_dir / "metrics.jsonl"
    if ml.exists():
        rows = [json.loads(line) for line in ml.read_text(encoding="utf-8").splitlines() if line.strip()]
        if rows:
            best_row = max(rows, key=lambda r: r["val"]["macro_f1"])
            best_ep = int(best_row["epoch"])
            tr = best_row["train"]
            for k in (
                "effective_edge_update_rms", "effective_path_update_rms",
                "edge_update_rms", "path_update_rms", "beta_abs_sum_mean",
                "two_branch_path_w_mean", "target_path_gate_mean", "target_path_gate_std",
                "transport_norm_L2", "transport_norm_L3", "transport_norm_L4",
                "explicit_alpha",
            ):
                if k in tr:
                    best_diag[k] = float(tr[k])
            best_diag["best_train_f1"] = float(tr["macro_f1"])
            best_diag["best_val_loss"] = float(best_row["val"]["loss"])
            best_diag["end_train_f1"] = float(rows[-1]["train"]["macro_f1"])
            best_diag["end_val_loss"] = float(rows[-1]["val"]["loss"])

    return {
        "n_params": int(n_params),
        "eval_test_f1": float(m_full),
        "knockout_test_f1": float(m_nf),
        "delta_face_knockout": float(m_full - m_nf),
        "across_draw_logit_var": float(logit_var),
        "best_epoch_metrics": best_ep,
        "diag": best_diag,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["acm", "dblp"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", type=str, nargs="*", default=None)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    arms = build_arms(args.cell, args.data_root)
    if args.arms:
        allow = set(args.arms)
        arms = [(name, cfg) for name, cfg in arms if name in allow]

    summary_path = args.out / f"summary_{args.cell}.jsonl"
    arm_results: dict[str, dict[str, Any]] = {}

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
            diag = _eval_checkpoint_diagnostics(exp_dir, args.device)
            per_seed[seed] = {
                "failed": False,
                "best_epoch": int(bt.get("best_epoch", -1)),
                "val_f1": float(bt.get("val_macro_f1", bt.get("val_smoothed_score", 0.0))),
                "test_f1": float(bt.get("test_macro_f1", 0.0)),
                **diag,
            }
            print(
                f"  {exp_name}: test={per_seed[seed]['test_f1']*100:.2f}% "
                f"val={per_seed[seed]['val_f1']*100:.2f}% "
                f"d_face={per_seed[seed].get('delta_face_knockout', 0)*100:+.2f}pp "
                f"var={per_seed[seed].get('across_draw_logit_var', 0):.5f} "
                f"params={per_seed[seed].get('n_params', 0)}",
                flush=True,
            )

        ok_seeds = [s for s in args.seeds if s in per_seed and not per_seed[s].get("failed")]
        tests = [per_seed[s]["test_f1"] for s in ok_seeds]
        vals = [per_seed[s]["val_f1"] for s in ok_seeds]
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
            "delta_face_mean": statistics.mean(dfaces) if dfaces else 0.0,
            "logit_var_mean": statistics.mean(lvars) if lvars else 0.0,
            "n_params": per_seed[ok_seeds[0]].get("n_params", 0) if ok_seeds else 0,
            "per_seed": {str(s): per_seed[s] for s in ok_seeds},
            "seconds": round(time.time() - t0, 1),
        }
        # Paired deltas vs B0 and A3
        for ref_name in ("B0", "A3"):
            if ref_name in arm_results:
                ref_ps = arm_results[ref_name]["per_seed"]
                paired = [per_seed[s]["test_f1"] - ref_ps[str(s)]["test_f1"]
                          for s in ok_seeds if str(s) in ref_ps]
                if paired:
                    rec[f"paired_delta_vs_{ref_name}"] = statistics.mean(paired)
        arm_results[arm_name] = rec
        with summary_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[SUMMARY] {args.cell} {arm_name}: test={rec['test_mean']*100:.2f}+/-{rec['test_std']*100:.2f}% "
            f"val={rec['val_mean']*100:.2f}+/-{rec['val_std']*100:.2f}% "
            f"d_face={rec['delta_face_mean']*100:+.2f}pp var={rec['logit_var_mean']:.5f} "
            f"dB0={rec.get('paired_delta_vs_B0', 0)*100:+.2f}pp dA3={rec.get('paired_delta_vs_A3', 0)*100:+.2f}pp "
            f"params={rec['n_params']} ({rec['seconds']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
