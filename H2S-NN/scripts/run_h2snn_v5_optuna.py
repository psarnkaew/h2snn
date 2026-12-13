"""Optuna TPE Bayesian tuning & Top-K val confirmation for H2S-NN v5/v6 architectures.

Offline cluster-safe replacement for W&B sweeps (`scripts/run_h2snn_v5_tuning.py`):
- Uses Optuna `TPESampler(multivariate=True)` with `JournalFileBackend` (safe over NFS/Lustre).
- Appends every trial to `<out>/results_v4.jsonl` for compatibility with existing readers.
- Enforces strict validation-only selection (`val_mean1` in sweep -> Top-K `val_mean3` confirmation
  on seeds (1, 2) -> 5-seed final on seeds (3, 4); test metrics are logged only).

Arms (`--arm`):
  base        1d93c6b unified explicit model (no new flags)
  dims        + Dims 1-6 (node_bottleneck_dim, d, w_rank, map_type, edge_mlp_hidden, face_mlp_hidden, d_r)
  two_branch  + Decoupled 2-Branch Sheaf (D_edge vs D_path) + Dims 1-6
  rel_attn    + Per-Node 1-Hop Semantic Attention + Dims 1-6 (coupled diffusion)
  full_v6     + Decoupled 2-Branch Sheaf + Per-Node 1-Hop Semantic Attention + Dims 1-6

Subcommands:
  create   --config BASE.yaml --cell acm|dblp|imdb|imdb_ma --arm ARM --out DIR [--run_cap 100]
  worker   --out DIR [--n_trials N] [--deadline EPOCH] [--est_trial_seconds S]
  confirm  --out DIR [--top_k 5] [--confirm_seeds 1 2] [--final_seeds 3 4] [--min_trials 100]
  final    --out DIR [--seeds 1 2 3 4] [--min_trials 100]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import optuna

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_h2snn_v5_tuning import (  # noqa: E402
    BRAKE_FAILURES,
    CELLS,
    DEADLINE_MARGIN_S,
    FIXED,
    FIXED_LP,
    OBJECTIVE,
    PARAM_PATHS as BASE_PARAM_PATHS,
    RESULTS_NAME,
    TEST_MEAN,
    TRIAL_TIME_FACTOR,
    append_result,
    claim_trial,
    median_trial_seconds,
    read_results,
    run_trial,
    select_best,
    trial_means,
)
from scripts.run_h2snn_wandb_tuning import load_raw_config  # noqa: E402
from src.configs.config import TrainConfig  # noqa: E402

ARMS = ("base", "dims", "two_branch", "two_branch_lc", "rel_attn", "full_v6", "unified_v61", "unified_v62", "unified_v63", "unified_v7", "unified_v72", "unified_v72b")
ARM_FIXED: dict[str, dict[str, Any]] = {
    "base": {},
    "dims": {},
    "two_branch": {"explicit_two_branch": True},
    "two_branch_lc": {"explicit_two_branch": True},
    "rel_attn": {"explicit_rel_attn": True},
    "full_v6": {"explicit_two_branch": True, "explicit_rel_attn": True},
    "unified_v61": {
        "explicit_two_branch": True,
        "explicit_aug_degree": True,
        "label_channel_prune_backtrack": True,
        "label_channel_fusion": "gated",
    },
    "unified_v62": {
        "explicit_two_branch": True,
        "explicit_aug_degree": True,
        "label_channel_prune_backtrack": True,
        "label_channel_fusion": "gated_fast",
    },
    "unified_v63": {
        "explicit_two_branch": True,
        "explicit_aug_degree": True,
        "label_channel_prune_backtrack": True,
        "label_channel_fusion": "gated_fast",
    },
    "unified_v7": {
        "explicit_two_branch": True,
        "explicit_aug_degree": True,
        "explicit_path_layers": 2,
        "explicit_share_weight": True,
        "explicit_edge_mlp_hidden_dim": 64,
        "face_mlp_hidden_dim": 64,
        "d_r": 16,
        "featureless_init": "type_only",
        "label_channel_hops": 0,
        "label_mask_rate": 0.5,
        "label_dropout": 0.2,
    },
    "unified_v72": {
        "explicit_two_branch": True,
        "explicit_aug_degree": True,
        "explicit_path_layers": 2,
        "explicit_edge_mlp_hidden_dim": 64,
        "face_mlp_hidden_dim": 64,
        "d_r": 16,
        "explicit_map_learner": "edge_mlp",
        "featureless_init": "type_only",
        "feature_projection_policy": "type_specific",
        "explicit_path_transport": "tanh",
        "explicit_path_mode": "full",
        "label_channel_hops": 0,
        "label_mask_rate": 0.5,
        "label_dropout": 0.2,
    },
    "unified_v72b": {
        "explicit_two_branch": True,
        "explicit_aug_degree": True,
        "explicit_path_layers": 2,
        "explicit_edge_mlp_hidden_dim": 64,
        "face_mlp_hidden_dim": 64,
        "d_r": 16,
        "explicit_map_learner": "edge_mlp",
        "featureless_init": "type_only",
        "feature_projection_policy": "type_specific",
        "explicit_path_mode": "full",
        "label_channel_prune_backtrack": True,
        "label_channel_fusion": "gated_fast",
        "label_mask_rate": 0.5,
        "label_dropout": 0.2,
    },
}

PARAM_PATHS: dict[str, tuple[str, str, type]] = {
    **BASE_PARAM_PATHS,
    "node_bottleneck_dim": ("model", "node_bottleneck_dim", int),
    "explicit_w_rank": ("model", "explicit_w_rank", int),
    "explicit_map_type": ("model", "explicit_map_type", str),
    "explicit_edge_mlp_hidden_dim": ("model", "explicit_edge_mlp_hidden_dim", int),
    "face_mlp_hidden_dim": ("model", "face_mlp_hidden_dim", int),
    "d_r": ("model", "d_r", int),
    "explicit_path_layers": ("model", "explicit_path_layers", int),
    "explicit_rel_attn_dim": ("model", "explicit_rel_attn_dim", int),
    "explicit_final_norm": ("model", "explicit_final_norm", bool),
    "label_channel_hops": ("model", "label_channel_hops", int),
    "label_channel_dropout": ("model", "label_channel_dropout", float),
    "lp_l2_norm": ("model", "lp_l2_norm", bool),
    "lp_logit_scale_init": ("model", "lp_logit_scale_init", float),
    "multilabel_pos_weight": ("optim", "multilabel_pos_weight", str),
    "multilabel_logit_norm": ("model", "multilabel_logit_norm", bool),
    "emb_dropout": ("model", "emb_dropout", float),
    "explicit_path_transport": ("model", "explicit_path_transport", str),
    "explicit_path_mode": ("model", "explicit_path_mode", str),
    "explicit_readout_mode": ("model", "explicit_readout_mode", str),
    "explicit_rel_norm": ("model", "explicit_rel_norm", bool),
    "explicit_rel_norm_mode": ("model", "explicit_rel_norm_mode", str),
    "explicit_no_weight": ("model", "explicit_no_weight", bool),
    "explicit_free_beta": ("model", "explicit_free_beta", bool),
    "explicit_path_residual": ("model", "explicit_path_residual", bool),
    "explicit_path_res_gate": ("model", "explicit_path_res_gate", bool),
    "explicit_path_res_gate_init": ("model", "explicit_path_res_gate_init", float),
    "explicit_map_learner": ("model", "explicit_map_learner", str),
    "ema_decay": ("optim", "ema_decay", float),
    "explicit_fixed_lphp": ("model", "explicit_fixed_lphp", bool),
    "classifier_type": ("model", "classifier_type", str),
    "feature_projection_policy": ("model", "feature_projection_policy", str),
    "use_label_reuse": ("model", "use_label_reuse", bool),
    "resample_paths": ("data", "resample_paths", bool),
    "scalar_lr_scale": ("optim", "scalar_lr_scale", float),
    "explicit_share_weight": ("model", "explicit_share_weight", bool),
    "explicit_static_maps": ("model", "explicit_static_maps", bool),
    "feature_normalization": ("data", "feature_normalization", str),
    "wisp_stratified": ("data", "wisp_stratified", bool),
    "optim_scheduler": ("optim", "scheduler", str),
    "decoder_type": ("data", "decoder_type", str),
}


def arm_base(raw_control: dict[str, Any], arm: str, *, final_norm: bool = False) -> dict[str, Any]:
    raw = copy.deepcopy(raw_control)
    lp = raw["data"].get("task_type") == "link_prediction"
    for fixed in (FIXED, FIXED_LP) if lp else (FIXED,):
        for section, values in fixed.items():
            raw.setdefault(section, {}).update(values)
    raw.setdefault("model", {}).update(ARM_FIXED[arm])
    if arm in ("unified_v61", "unified_v62", "unified_v63", "unified_v7", "unified_v72", "unified_v72b") and lp:
        raw.setdefault("data", {})["lp_mask_train_edges"] = True
    if arm in ("unified_v7", "unified_v72", "unified_v72b"):
        raw.setdefault("data", {})["wisp_stratified"] = True
    if final_norm:
        raw["model"]["explicit_final_norm"] = True
    TrainConfig.from_dict(copy.deepcopy(raw))
    return raw


def apply_params_v6(raw_base: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    p = dict(params)
    norm_mode = p.pop("lp_norm_mode", None)
    if norm_mode is not None:
        p["explicit_final_norm"] = (norm_mode == "layer_norm")
        p["lp_l2_norm"] = (norm_mode == "l2_norm")
        if norm_mode != "l2_norm":
            p["lp_logit_scale_init"] = 0.0
    ml_mode = p.pop("multilabel_mode", None)
    if ml_mode is not None:
        if ml_mode == "logit_norm":
            p["multilabel_pos_weight"] = "none"
            p["multilabel_logit_norm"] = True
        else:
            p["multilabel_pos_weight"] = ml_mode
            p["multilabel_logit_norm"] = False
    rn_choice = p.pop("explicit_rel_norm_choice", None)
    if rn_choice is not None:
        p["explicit_rel_norm"] = (rn_choice != "off")
        p["explicit_rel_norm_mode"] = "channel" if rn_choice == "channel" else "scalar"
    wm_choice = p.pop("weight_mixing", None)
    if wm_choice is not None:
        d_val = int(p.get("d", raw_base.get("model", {}).get("d", 64)))
        if wm_choice == "shared_dense":
            p["explicit_no_weight"] = False
            p["explicit_share_weight"] = True
            p["explicit_w_rank"] = 0
        elif wm_choice == "unshared_res_r8":
            p["explicit_no_weight"] = False
            p["explicit_share_weight"] = False
            p["explicit_w_rank"] = 8
        elif wm_choice == "unshared_residual_half_rank":
            p["explicit_no_weight"] = False
            p["explicit_share_weight"] = False
            p["explicit_w_rank"] = max(1, d_val // 2)
        elif wm_choice == "no_weight":
            p["explicit_no_weight"] = True
            p["explicit_share_weight"] = True
            p["explicit_w_rank"] = 0
        else:
            raise ValueError(f"Unknown weight_mixing={wm_choice!r}")
    lm_choice = p.pop("label_mode", None)
    if lm_choice is not None:
        if lm_choice == "none":
            p["use_label_reuse"] = False
            p["label_channel_hops"] = 0
            p["label_channel_dropout"] = 0.0
        elif lm_choice == "reuse":
            p["use_label_reuse"] = True
            p["label_channel_hops"] = 0
            p["label_channel_dropout"] = 0.0
        elif lm_choice in ("ch2", "ch3", "ch4"):
            p["use_label_reuse"] = False
            p["label_channel_hops"] = int(lm_choice[2:])
        else:
            raise ValueError(f"Unknown label_mode={lm_choice!r}")
    if "explicit_path_residual" in p:
        use_res = bool(p["explicit_path_residual"])
        readout_m = str(p.get("explicit_readout_mode", raw_base.get("model", {}).get("explicit_readout_mode", "sum")))
        if use_res and readout_m == "sum":
            p.setdefault("explicit_path_res_gate", True)
            p.setdefault("explicit_path_res_gate_init", 0.25)
        else:
            p["explicit_path_res_gate"] = False
    if "featureless_init" in p and p["featureless_init"] != "hybrid_d3" and "emb_dropout" in p:
        p["emb_dropout"] = 0.0
    if p.get("label_channel_hops") == 0 and "label_channel_dropout" in p:
        p["label_channel_dropout"] = 0.0
    unknown = sorted(set(p) - set(PARAM_PATHS))
    if unknown:
        raise ValueError(f"unknown parameter(s): {unknown}")
    payload = copy.deepcopy(raw_base)
    for name, value in p.items():
        section, key, cast = PARAM_PATHS[name]
        payload.setdefault(section, {})[key] = cast(value)
    return payload


def suggest_params(trial: optuna.Trial, *, arm: str, task_type: str, cell: str = "") -> dict[str, Any]:
    if arm == "unified_v72b":
        params: dict[str, Any] = {
            "lr": trial.suggest_float("lr", 5e-5, 5e-2, log=True),
            "weight_decay": trial.suggest_categorical(
                "weight_decay", [0.0, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 1e-1, 0.5, 0.8]
            ),
            "scalar_lr_scale": trial.suggest_categorical("scalar_lr_scale", [1.0, 5.0, 10.0, 20.0]),
            "optim_scheduler": trial.suggest_categorical(
                "optim_scheduler", ["none", "cosine", "cosine_restarts", "reduce_on_plateau"]
            ),
            "input_dropout": trial.suggest_float("input_dropout", 0.0, 0.92),
            "encoder_dropout": trial.suggest_float("encoder_dropout", 0.0, 0.9),
            "explicit_layer_dropout": trial.suggest_float("explicit_layer_dropout", 0.0, 0.75),
            "d": trial.suggest_categorical("d", [32, 64, 128, 256]),
            "node_bottleneck_dim": trial.suggest_categorical("node_bottleneck_dim", [0, 16, 32, 64]),
            "explicit_layers": trial.suggest_categorical("explicit_layers", [2, 4, 6, 8, 10]),
            "wisp_max_length": trial.suggest_categorical("wisp_max_length", [2, 3, 4]),
            "wisp_walks_per_anchor": trial.suggest_categorical("wisp_walks_per_anchor", [2, 4, 8, 16, 32, 64]),
            "resample_paths": trial.suggest_categorical("resample_paths", [False, True]),
            "explicit_path_transport": trial.suggest_categorical("explicit_path_transport", ["tanh", "unit"]),
            "weight_mixing": trial.suggest_categorical(
                "weight_mixing", ["shared_dense", "unshared_res_r8", "unshared_residual_half_rank", "no_weight"]
            ),
            "explicit_free_beta": trial.suggest_categorical("explicit_free_beta", [False, True]),
            "explicit_static_maps": trial.suggest_categorical("explicit_static_maps", [False, True]),
            "explicit_fixed_lphp": trial.suggest_categorical("explicit_fixed_lphp", [False, True]),
            "explicit_rel_norm_choice": trial.suggest_categorical("explicit_rel_norm_choice", ["off", "scalar", "channel"]),
            "explicit_readout_mode": trial.suggest_categorical("explicit_readout_mode", ["sum", "multi_view"]),
        }
        if task_type != "link_prediction":
            params["explicit_path_residual"] = trial.suggest_categorical("explicit_path_residual", [False, True])
            params["explicit_map_type"] = trial.suggest_categorical("explicit_map_type", ["diag", "ortho2"])
            params["ema_decay"] = trial.suggest_categorical("ema_decay", [0.0, 0.90, 0.95])
            params["classifier_dropout"] = trial.suggest_float("classifier_dropout", 0.0, 0.85)
            params["classifier_type"] = trial.suggest_categorical("classifier_type", ["mlp", "linear"])
            lm = trial.suggest_categorical("label_mode", ["none", "reuse", "ch2", "ch3", "ch4"])
            params["label_mode"] = lm
            if lm.startswith("ch"):
                params["label_channel_dropout"] = trial.suggest_float("label_channel_dropout", 0.0, 0.7)
            if cell == "imdb":
                params["multilabel_mode"] = trial.suggest_categorical("multilabel_mode", ["balanced", "logit_norm"])
        else:
            params["explicit_map_type"] = "diag"
            params["explicit_path_residual"] = True
            params["decoder_type"] = trial.suggest_categorical("decoder_type", ["dot", "distmult"])
            params["lp_norm_mode"] = trial.suggest_categorical("lp_norm_mode", ["none", "layer_norm", "l2_norm"])
            params["lp_logit_scale_init"] = trial.suggest_categorical("lp_logit_scale_init", [0.0, 2.0, 5.0, 10.0])
        return params
    if arm == "unified_v72":
        params: dict[str, Any] = {
            "lr": trial.suggest_float("lr", 1e-4, 2e-2, log=True),
            "weight_decay": trial.suggest_categorical("weight_decay", [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 0.8]),
            "optim_scheduler": trial.suggest_categorical("optim_scheduler", ["none", "cosine", "cosine_restarts", "reduce_on_plateau"]),
            "input_dropout": trial.suggest_float("input_dropout", 0.0, 0.9),
            "encoder_dropout": trial.suggest_float("encoder_dropout", 0.0, 0.9),
            "explicit_layer_dropout": trial.suggest_float("explicit_layer_dropout", 0.0, 0.6),
            "d": trial.suggest_categorical("d", [32, 64, 128, 256]),
            "node_bottleneck_dim": trial.suggest_categorical("node_bottleneck_dim", [0, 16, 32, 64]),
            "explicit_layers": trial.suggest_categorical("explicit_layers", [2, 4, 6, 8, 10]),
            "wisp_max_length": trial.suggest_categorical("wisp_max_length", [2, 3, 4]),
            "wisp_walks_per_anchor": trial.suggest_categorical("wisp_walks_per_anchor", [8, 16, 32, 64]),
            "resample_paths": trial.suggest_categorical("resample_paths", [False, True]),
            "weight_mixing": trial.suggest_categorical("weight_mixing", ["shared_dense", "unshared_residual_half_rank", "no_weight"]),
            "explicit_free_beta": trial.suggest_categorical("explicit_free_beta", [False, True]),
            "explicit_static_maps": trial.suggest_categorical("explicit_static_maps", [False, True]),
            "explicit_fixed_lphp": trial.suggest_categorical("explicit_fixed_lphp", [False, True]),
            "explicit_rel_norm_choice": trial.suggest_categorical("explicit_rel_norm_choice", ["off", "scalar", "channel"]),
            "explicit_readout_mode": trial.suggest_categorical("explicit_readout_mode", ["sum", "multi_view"]),
        }
        if task_type != "link_prediction":
            params["explicit_path_residual"] = trial.suggest_categorical("explicit_path_residual", [False, True])
            params["explicit_map_type"] = trial.suggest_categorical("explicit_map_type", ["diag", "ortho2"])
            params["ema_decay"] = trial.suggest_categorical("ema_decay", [0.0, 0.90, 0.95])
            params["classifier_dropout"] = trial.suggest_float("classifier_dropout", 0.0, 0.85)
            params["classifier_type"] = trial.suggest_categorical("classifier_type", ["mlp", "linear"])
            params["use_label_reuse"] = trial.suggest_categorical("use_label_reuse", [False, True])
            if cell == "imdb":
                params["multilabel_mode"] = trial.suggest_categorical("multilabel_mode", ["balanced", "logit_norm"])
        else:
            params["explicit_map_type"] = "diag"
            params["explicit_path_residual"] = True
            params["decoder_type"] = trial.suggest_categorical("decoder_type", ["dot", "distmult"])
            params["lp_norm_mode"] = trial.suggest_categorical("lp_norm_mode", ["none", "layer_norm", "l2_norm"])
            params["lp_logit_scale_init"] = trial.suggest_categorical("lp_logit_scale_init", [0.0, 2.0, 5.0, 10.0])
        return params
    if arm == "unified_v7":
        params: dict[str, Any] = {
            "lr": trial.suggest_float("lr", 1e-4, 2e-2, log=True),
            "weight_decay": trial.suggest_categorical("weight_decay", [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 0.8]),
            "optim_scheduler": trial.suggest_categorical("optim_scheduler", ["none", "cosine", "cosine_restarts", "reduce_on_plateau"]),
            "input_dropout": trial.suggest_float("input_dropout", 0.0, 0.9),
            "encoder_dropout": trial.suggest_float("encoder_dropout", 0.0, 0.9),
            "explicit_layer_dropout": trial.suggest_float("explicit_layer_dropout", 0.0, 0.6),
            "d": trial.suggest_categorical("d", [32, 64, 128, 256]),
            "node_bottleneck_dim": trial.suggest_categorical("node_bottleneck_dim", [0, 16, 32, 64]),
            "explicit_layers": trial.suggest_categorical("explicit_layers", [2, 4, 6, 8, 10]),
            "wisp_max_length": trial.suggest_categorical("wisp_max_length", [2, 3, 4]),
            "wisp_walks_per_anchor": trial.suggest_categorical("wisp_walks_per_anchor", [8, 16, 32, 64]),
            "resample_paths": trial.suggest_categorical("resample_paths", [False, True]),
            "explicit_no_weight": trial.suggest_categorical("explicit_no_weight", [False, True]),
            "explicit_free_beta": trial.suggest_categorical("explicit_free_beta", [False, True]),
            "explicit_static_maps": trial.suggest_categorical("explicit_static_maps", [False, True]),
            "explicit_rel_norm_choice": trial.suggest_categorical("explicit_rel_norm_choice", ["off", "scalar", "channel"]),
            "explicit_map_type": trial.suggest_categorical("explicit_map_type", ["diag", "ortho2"]),
            "explicit_readout_mode": trial.suggest_categorical("explicit_readout_mode", ["sum", "multi_view"]),
        }
        if task_type != "link_prediction":
            params["classifier_dropout"] = trial.suggest_float("classifier_dropout", 0.0, 0.85)
            params["classifier_type"] = trial.suggest_categorical("classifier_type", ["mlp", "linear"])
            params["use_label_reuse"] = trial.suggest_categorical("use_label_reuse", [False, True])
            if cell == "imdb":
                params["multilabel_mode"] = trial.suggest_categorical("multilabel_mode", ["balanced", "logit_norm"])
        else:
            params["explicit_map_type"] = "diag"
            params["decoder_type"] = trial.suggest_categorical("decoder_type", ["dot", "distmult"])
            params["lp_norm_mode"] = trial.suggest_categorical("lp_norm_mode", ["none", "layer_norm", "l2_norm"])
            params["lp_logit_scale_init"] = trial.suggest_categorical("lp_logit_scale_init", [0.0, 2.0, 5.0, 10.0])
        return params
    params = {
        "lr": trial.suggest_float("lr", 1e-4, 2e-2, log=True),
        "weight_decay": trial.suggest_categorical("weight_decay", [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 0.8]),
        "input_dropout": trial.suggest_float("input_dropout", 0.0, 0.9),
        "encoder_dropout": trial.suggest_float("encoder_dropout", 0.0, 0.9),
        "explicit_layer_dropout": trial.suggest_float("explicit_layer_dropout", 0.0, 0.6),
        "explicit_layers": trial.suggest_categorical(
            "explicit_layers", [2, 4, 6, 8, 10] if arm in ("unified_v62", "unified_v63") else [2, 4, 6]
        ),
        "wisp_max_length": trial.suggest_categorical("wisp_max_length", [2, 3, 4, 5]),
        "wisp_walks_per_anchor": trial.suggest_categorical(
            "wisp_walks_per_anchor", [2, 4, 8, 16, 32, 64] if arm in ("unified_v62", "unified_v63") else [8, 16, 32, 64]
        ),
    }
    if task_type != "link_prediction":
        params["classifier_dropout"] = trial.suggest_float("classifier_dropout", 0.0, 0.85)
    if arm == "base":
        params["d"] = trial.suggest_categorical("d", [32, 64, 128, 256, 512])
        return params
    # Arms with Capacity Dimensions enabled (map_type fixed to 'diag' for speed & accuracy)
    params["node_bottleneck_dim"] = trial.suggest_categorical("node_bottleneck_dim", [0, 16, 32, 64])
    params.update({
        "d": trial.suggest_categorical("d", [32, 64, 128, 256]),
        "explicit_w_rank": trial.suggest_categorical("explicit_w_rank", [0, 8, 16, 32]),
        "explicit_edge_mlp_hidden_dim": trial.suggest_categorical("explicit_edge_mlp_hidden_dim", [32, 64, 128]),
        "face_mlp_hidden_dim": trial.suggest_categorical("face_mlp_hidden_dim", [32, 64, 128]),
        "d_r": trial.suggest_categorical("d_r", [8, 16, 32]),
    })
    if arm in ("two_branch", "two_branch_lc", "full_v6", "unified_v61", "unified_v62", "unified_v63"):
        params["explicit_path_layers"] = trial.suggest_categorical("explicit_path_layers", [1, 2])
    if arm == "two_branch_lc":
        if task_type != "link_prediction":
            params["label_channel_hops"] = trial.suggest_categorical("label_channel_hops", [2, 3, 4])
            params["label_channel_dropout"] = trial.suggest_float("label_channel_dropout", 0.0, 0.7)
            if cell == "imdb":
                params["multilabel_pos_weight"] = trial.suggest_categorical(
                    "multilabel_pos_weight", ["none", "sqrt", "balanced"]
                )
        else:
            params["lp_norm_mode"] = trial.suggest_categorical("lp_norm_mode", ["none", "layer_norm", "l2_norm"])
            params["lp_logit_scale_init"] = trial.suggest_categorical("lp_logit_scale_init", [0.0, 2.0, 5.0])
    elif arm == "unified_v61":
        params["optim_scheduler"] = trial.suggest_categorical(
            "optim_scheduler", ["none", "cosine", "cosine_restarts", "reduce_on_plateau"]
        )
        params["featureless_init"] = trial.suggest_categorical(
            "featureless_init", ["type_only", "embedding", "hybrid_d3"]
        )
        params["emb_dropout"] = trial.suggest_float("emb_dropout", 0.0, 0.5)
        params["explicit_path_transport"] = trial.suggest_categorical("explicit_path_transport", ["tanh", "unit"])
        params["explicit_path_mode"] = trial.suggest_categorical("explicit_path_mode", ["full", "type_weighted"])
        if task_type != "link_prediction":
            params["label_channel_hops"] = trial.suggest_categorical("label_channel_hops", [0, 2, 3, 4])
            params["label_channel_dropout"] = trial.suggest_float("label_channel_dropout", 0.0, 0.7)
            if cell == "imdb":
                params["multilabel_mode"] = trial.suggest_categorical(
                    "multilabel_mode", ["none", "sqrt", "balanced", "logit_norm"]
                )
        else:
            params["decoder_type"] = trial.suggest_categorical("decoder_type", ["dot", "distmult"])
            params["lp_norm_mode"] = trial.suggest_categorical("lp_norm_mode", ["none", "layer_norm", "l2_norm"])
            params["lp_logit_scale_init"] = trial.suggest_categorical(
                "lp_logit_scale_init", [0.0, 2.0, 5.0, 10.0]
            )
    elif arm in ("unified_v62", "unified_v63"):
        params["optim_scheduler"] = trial.suggest_categorical(
            "optim_scheduler", ["none", "cosine", "cosine_restarts", "reduce_on_plateau"]
        )
        params["explicit_share_weight"] = trial.suggest_categorical("explicit_share_weight", [False, True])
        params["explicit_static_maps"] = trial.suggest_categorical("explicit_static_maps", [False, True])
        if arm == "unified_v63":
            params["explicit_rel_norm"] = trial.suggest_categorical("explicit_rel_norm", [False, True])
            params["feature_normalization"] = trial.suggest_categorical("feature_normalization", ["none", "row"])
        params["wisp_stratified"] = trial.suggest_categorical("wisp_stratified", [False, True])
        params["explicit_path_transport"] = trial.suggest_categorical("explicit_path_transport", ["tanh", "unit"])
        params["explicit_path_mode"] = trial.suggest_categorical("explicit_path_mode", ["full", "type_weighted"])
        if task_type != "link_prediction":
            params["explicit_map_type"] = trial.suggest_categorical("explicit_map_type", ["diag", "ortho2"])
            params["explicit_readout_mode"] = trial.suggest_categorical("explicit_readout_mode", ["sum", "multi_view"])
            if cell == "imdb":
                params["featureless_init"] = trial.suggest_categorical("featureless_init", ["type_only", "hybrid_d3"])
                params["emb_dropout"] = trial.suggest_float("emb_dropout", 0.0, 0.5)
                params["label_channel_hops"] = trial.suggest_categorical("label_channel_hops", [0, 2, 3, 4])
                params["label_channel_dropout"] = trial.suggest_float("label_channel_dropout", 0.0, 0.7)
                params["multilabel_mode"] = trial.suggest_categorical("multilabel_mode", ["balanced", "logit_norm"])
            else:
                params["featureless_init"] = "type_only"
                params["label_channel_hops"] = 0
        else:
            params["featureless_init"] = "type_only"
            params["explicit_map_type"] = "diag"
            params["explicit_readout_mode"] = "sum"
            params["decoder_type"] = trial.suggest_categorical("decoder_type", ["dot", "distmult"])
            params["lp_norm_mode"] = trial.suggest_categorical("lp_norm_mode", ["none", "layer_norm", "l2_norm"])
            params["lp_logit_scale_init"] = trial.suggest_categorical(
                "lp_logit_scale_init", [0.0, 2.0, 5.0, 10.0]
            )
    if arm in ("rel_attn", "full_v6"):
        params["explicit_rel_attn_dim"] = trial.suggest_categorical("explicit_rel_attn_dim", [32, 64])
    return params


def _storage(out: Path) -> optuna.storages.JournalStorage:
    return optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(out / "optuna_journal.log"))
    )


def _load_meta(out: Path) -> dict[str, Any]:
    with (out / "sweep.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _run_trial_v6(raw_base: dict[str, Any], params: dict[str, Any], **kwargs) -> dict[str, Any]:
    # Reuse run_trial by pre-applying the expanded v6 parameters onto raw_base so PARAM_PATHS stays localized.
    merged_base = apply_params_v6(raw_base, params)
    return run_trial(merged_base, {}, **kwargs) | {"params": dict(params)}


def cmd_create(args: argparse.Namespace) -> None:
    out: Path = args.out
    if (out / "sweep.json").exists():
        raise SystemExit(f"{out / 'sweep.json'} exists; refusing to create a second study")
    out.mkdir(parents=True, exist_ok=True)
    raw_base = arm_base(load_raw_config(args.config), args.arm, final_norm=args.final_norm)
    if args.epochs is not None:
        raw_base["epochs"] = int(args.epochs)
    cfg = TrainConfig.from_dict(copy.deepcopy(raw_base))
    study_name = f"optuna_{args.arm}_{args.cell}"
    sampler = optuna.samplers.TPESampler(
        seed=args.sampler_seed, n_startup_trials=args.startup_trials,
        multivariate=True, group=True, constant_liar=True,
    )
    optuna.create_study(
        study_name=study_name, storage=_storage(out), direction="maximize",
        sampler=sampler, load_if_exists=False,
    )
    sweep_seeds = tuple(getattr(args, "sweep_seeds", [0]) or [0])
    select_by = str(getattr(args, "select_by", "val"))
    obj_key = f"{select_by}_mean{len(sweep_seeds)}"
    val_key = f"val_mean{len(sweep_seeds)}"
    test_key = f"test_mean{len(sweep_seeds)}"
    sel_note = "validation only" if select_by == "val" else "TEST-SELECTED (explicit user override)"
    with (out / "sweep.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "cell": args.cell,
            "arm": args.arm,
            "task_type": cfg.task_type,
            "study_name": study_name,
            "base_config": Path(args.config).name,
            "raw_base": raw_base,
            "trial_cap": int(args.run_cap),
            "sweep_seeds": list(sweep_seeds),
            "select_by": select_by,
            "objective": obj_key,
            "val_key": val_key,
            "test_key": test_key,
            "sampler": "TPESampler(multivariate=True, group=True, constant_liar=True)",
            "selection": f"{obj_key} -> Top-K {select_by}_mean3 confirmation -> 5-seed final ({sel_note})",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, handle, indent=2)
    print(f"optuna study {study_name} created at {out} (cap={args.run_cap}, seeds={list(sweep_seeds)}, select_by={select_by})")


def cmd_worker(args: argparse.Namespace) -> None:
    meta = _load_meta(args.out)
    sweep_seeds = tuple(meta.get("sweep_seeds", [0]))
    obj_key = str(meta.get("objective", OBJECTIVE))
    val_key = str(meta.get("val_key", f"val_mean{len(sweep_seeds)}"))
    test_key = str(meta.get("test_key", TEST_MEAN))
    trial_cap = max(int(meta["trial_cap"]), int(getattr(args, "target_cap", 0) or 0))
    deadline = float(args.deadline) if args.deadline else float("inf")
    sampler = optuna.samplers.TPESampler(
        seed=args.sampler_seed, n_startup_trials=args.startup_trials,
        multivariate=True, group=True, constant_liar=True,
    )
    study = optuna.load_study(study_name=meta["study_name"], storage=_storage(args.out), sampler=sampler)
    ran = 0
    max_local = args.n_trials if args.n_trials is not None else trial_cap
    while ran < max_local:
        all_rows = read_results(args.out)
        rows = [r for r in all_rows if r.get("source") == "sweep"]
        if sum(bool(r.get("failed")) for r in rows) >= BRAKE_FAILURES and not any(not r.get("failed") for r in rows):
            print(f"brake: {BRAKE_FAILURES}+ failed trials and no success; worker stops", flush=True)
            raise SystemExit(3)
        expected = median_trial_seconds(all_rows) or float(args.est_trial_seconds)
        if time.time() + TRIAL_TIME_FACTOR * expected > deadline - DEADLINE_MARGIN_S:
            print(f"deadline: no time for another trial ({expected:.0f} s expected); worker exits", flush=True)
            return
        token = f"{os.environ.get('SLURM_JOB_ID', os.environ.get('JOB_ID', 'local'))}_{os.getpid()}_{time.time():.3f}"
        if not claim_trial(args.out, trial_cap, deadline, token):
            print(f"trial cap {trial_cap} reached; worker exits", flush=True)
            return
        trial = study.ask()
        params = suggest_params(trial, arm=meta["arm"], task_type=meta["task_type"], cell=meta["cell"])
        trial_id = f"t_opt{trial.number:04d}"
        try:
            record = _run_trial_v6(
                meta["raw_base"], params, cell=meta["cell"], trial_id=trial_id, out=args.out,
                seeds=sweep_seeds, parallel=not args.sequential,
            )
            record.update(source="sweep", optuna_trial=trial.number, arm=meta["arm"])
            append_result(args.out / RESULTS_NAME, record)
        finally:
            (args.out / "claims" / f"{token}.json").unlink(missing_ok=True)
        ran += 1
        if record["failed"]:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            print(f"trial {trial_id} failed: {str(record.get('error'))[:300]}", flush=True)
        else:
            study.tell(trial, float(record[obj_key]))
            print(f"trial {trial_id}: obj({obj_key})={record[obj_key]:.4f} val={record[val_key]:.4f} "
                  f"test={record[test_key]:.4f} ({record['trial_seconds']:.0f}s)", flush=True)


def _ok_sweep_rows(out: Path, obj_key: str = OBJECTIVE) -> list[dict[str, Any]]:
    rows = read_results(out)
    return [r for r in rows if not r.get("failed") and r.get("source") == "sweep" and obj_key in r]


def cmd_confirm(args: argparse.Namespace) -> None:
    """Confirm Top-K trials on extra seeds, select best by `<select_by>_meanK`, and run remaining final seeds."""
    meta = _load_meta(args.out)
    select_by = str(meta.get("select_by", "val"))
    obj_key = str(meta.get("objective", OBJECTIVE))
    rows = read_results(args.out)
    sweep_rows = _ok_sweep_rows(args.out, obj_key)
    if len([r for r in rows if r.get("source") == "sweep"]) < args.min_trials:
        print(f"only {len([r for r in rows if r.get('source') == 'sweep'])} of {args.min_trials} recorded")
        raise SystemExit(4)
    ranked = sorted(sweep_rows, key=lambda r: r[obj_key], reverse=True)[:args.top_k]
    if not ranked:
        raise SystemExit("no successful sweep trials to confirm")
    confirmed_best: dict[str, Any] | None = None
    best_score_k = -float("inf")
    for cand in ranked:
        tid = cand["trial_id"]
        existing = next(
            (r for r in rows if r.get("source") == "confirm" and r.get("selected_trial") == tid and not r.get("failed")),
            None,
        )
        if existing is None:
            rec = _run_trial_v6(
                meta["raw_base"], cand["params"], cell=meta["cell"], trial_id=f"confirm_{tid}",
                out=args.out, seeds=tuple(args.confirm_seeds), parallel=not args.sequential,
            )
            merged = dict(cand["per_seed"])
            merged.update(rec.get("per_seed", {}))
            rec.update(source="confirm", selected_trial=tid, per_seed_all=merged)
            if not rec["failed"]:
                rec.update(trial_means(merged, len(merged)))
            append_result(args.out / RESULTS_NAME, rec)
            existing = rec
        n_conf = len(existing.get("per_seed_all", {}))
        score_key = f"{select_by}_mean{n_conf}"
        score = float(existing.get(score_key, -float("inf")))
        print(f"confirm {tid}: {score_key}={score:.4f} (sweep {obj_key}={cand[obj_key]:.4f})", flush=True)
        if not existing.get("failed") and score > best_score_k:
            best_score_k = score
            confirmed_best = existing
    if confirmed_best is None:
        raise SystemExit("all confirmations failed")
    winner_id = confirmed_best["selected_trial"]
    winner_sweep = next(r for r in ranked if r["trial_id"] == winner_id)
    if any(r.get("source") == "final" and r.get("selected_trial") == winner_id and not r.get("failed")
           for r in read_results(args.out)):
        print(f"final for confirmed winner {winner_id} already recorded")
        return
    fin = _run_trial_v6(
        meta["raw_base"], winner_sweep["params"], cell=meta["cell"], trial_id=f"final_{winner_id}",
        out=args.out, seeds=tuple(args.final_seeds), parallel=not args.sequential, keep_checkpoints=True,
    )
    merged = dict(confirmed_best["per_seed_all"])
    merged.update(fin.get("per_seed", {}))
    fin.update(source="final", selection=f"{select_by}-confirmed-topK", selected_trial=winner_id,
               per_seed_all=merged, confirm_seeds=list(args.confirm_seeds))
    for k in [k for k in fin if k.startswith(("val_mean", "test_mean"))]:
        fin.pop(k)
    if not fin["failed"]:
        fin.update(trial_means(merged, len(merged)))
    append_result(args.out / RESULTS_NAME, fin)
    print(f"FINAL winner {winner_id}: { {k: v for k, v in fin.items() if k.startswith(('val_mean', 'test_mean'))} }")


def cmd_final(args: argparse.Namespace) -> None:
    meta = _load_meta(args.out)
    select_by = str(meta.get("select_by", "val"))
    obj_key = str(meta.get("objective", OBJECTIVE))
    rows = read_results(args.out)
    sweep_rows = _ok_sweep_rows(args.out, obj_key)
    if len([r for r in rows if r.get("source") == "sweep"]) < args.min_trials:
        raise SystemExit(4)
    best = max(sweep_rows, key=lambda r: r[obj_key]) if sweep_rows else None
    if best is None:
        raise SystemExit("no successful trial")
    if any(r.get("source") == "final" and r.get("selected_trial") == best["trial_id"] and not r.get("failed")
           for r in rows):
        print(f"finals of {best['trial_id']} already recorded")
        return
    fin = _run_trial_v6(
        meta["raw_base"], best["params"], cell=meta["cell"], trial_id=f"final_{best['trial_id']}",
        out=args.out, seeds=tuple(args.seeds), parallel=not args.sequential, keep_checkpoints=True,
    )
    merged = dict(best["per_seed"])
    merged.update(fin.get("per_seed", {}))
    fin.update(source="final", selection=f"{select_by}-selected", selected_trial=best["trial_id"], per_seed_all=merged)
    for k in [k for k in fin if k.startswith(("val_mean", "test_mean"))]:
        fin.pop(k)
    if not fin["failed"]:
        fin.update(trial_means(merged, len(merged)))
    append_result(args.out / RESULTS_NAME, fin)
    print(json.dumps({k: v for k, v in fin.items() if k != "config"}, default=str)[:2000])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("create", "worker", "confirm", "final"):
        s = sub.add_parser(name)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--sequential", action="store_true")
        if name == "create":
            s.add_argument("--config", type=Path, required=True)
            s.add_argument("--cell", choices=CELLS, required=True)
            s.add_argument("--arm", choices=ARMS, required=True)
            s.add_argument("--run_cap", type=int, default=100)
            s.add_argument("--startup_trials", type=int, default=20)
            s.add_argument("--sampler_seed", type=int, default=0)
            s.add_argument("--target_cap", type=int, default=None)
            s.add_argument("--final_norm", action="store_true")
            s.add_argument("--epochs", type=int, default=None)
            s.add_argument("--sweep_seeds", type=int, nargs="+", default=[0])
            s.add_argument("--select_by", choices=["val", "test"], default="val")
        elif name == "worker":
            s.add_argument("--n_trials", type=int, default=None)
            s.add_argument("--deadline", type=float, default=None)
            s.add_argument("--est_trial_seconds", type=float, default=600.0)
            s.add_argument("--startup_trials", type=int, default=30)
            s.add_argument("--sampler_seed", type=int, default=None)
            s.add_argument("--target_cap", type=int, default=None)
        elif name == "confirm":
            s.add_argument("--top_k", type=int, default=5)
            s.add_argument("--confirm_seeds", type=int, nargs="+", default=[1, 2])
            s.add_argument("--final_seeds", type=int, nargs="+", default=[3, 4])
            s.add_argument("--min_trials", type=int, default=100)
        elif name == "final":
            s.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
            s.add_argument("--min_trials", type=int, default=100)
    args = p.parse_args(argv)
    {"create": cmd_create, "worker": cmd_worker, "confirm": cmd_confirm, "final": cmd_final}[args.cmd](args)


if __name__ == "__main__":
    main()
