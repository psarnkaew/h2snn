from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping


def _reject_unknown_keys(section: str, raw: Mapping[str, Any], config_class: type) -> None:
    """Fail loudly on keys the dataclass does not define (e.g. removed v1 settings)."""
    unknown = sorted(set(raw) - set(config_class.__dataclass_fields__))
    if unknown:
        raise ValueError(
            f"Unknown {section} key(s): {', '.join(unknown)}. They are not settings of the "
            "current model; remove them (v1 and AMPSS settings were deleted, see "
            "docs/H2S-NN_v2_plan.md D6)."
        )


# Legacy-removal card (v1/v2; decisions log "Legacy removal", B1-B5): settings of the removed v2 model.
# A configuration (YAML, dict, tuning space) that names a removed key, or a removed value of a kept key,
# raises `ValueError` naming the setting (fail-closed, never ignored).
REMOVED_BY_LEGACY_CARD = "removed by the legacy-removal card (v1/v2)"
REMOVED_KEYS: dict[str, tuple[str, ...]] = {
    "model": ("K", "layer_dropout", "eta_init", "gamma_init", "coupling_gate_init", "encoder",
              "node_edge_memory_guard_fraction"),
    "ablation": ("no_path_cells", "free_path_maps", "endpoint_edges", "holonomy_edges",
                 "per_side_scale", "identity_maps"),
}
REMOVED_VALUES: dict[tuple[str, str], tuple[str, ...]] = {
    ("model", "propagation"): ("chebyshev",),
    ("model", "path_weight"): ("sigmoid_gamma",),
    ("model", "map_family"): ("dense",),
    ("ablation", "coupling"): ("cooperative", "listen_only", "pair_attention"),
    ("data", "path_sampler"): ("uniform_instance",),
}
_REMOVED_KEY_NAMES = frozenset(key for keys in REMOVED_KEYS.values() for key in keys)
# Spec 1.25 (model change TD-1): keys of the method removed by the 1.25 change (Z1: the relational context
# `c`; Z2: the Householder instance maps). A configuration or search space that names one raises.
REMOVED_BY_SPEC_125: dict[str, dict[str, str]] = {
    "model": {"geometry_context": "Z1", "householder_k": "Z2"},
    "ablation": {"path_weight_context": "Z1"},
}
_REMOVED_125_REASONS = {
    "Z1": "the relational context c is removed: maps, fact weights and g read h0 only",
    "Z2": "the Householder instance maps are replaced by TD-1 (model.map_rank, fixed at 4)",
}
_REMOVED_125_KEY_NAMES = {key: item for keys in REMOVED_BY_SPEC_125.values()
                          for key, item in keys.items()}


def removed_by_spec_125_message(section: str, key: str) -> str:
    item = REMOVED_BY_SPEC_125[section][key]
    return (f"{section}.{key} is removed by spec 1.25 {item} ({_REMOVED_125_REASONS[item]}); a "
            "configuration that names it raises.")


def _reject_removed_value(section: str, key: str, value: Any) -> None:
    if str(value) in REMOVED_VALUES.get((section, key), ()):
        raise ValueError(f"{section}.{key}: {value} is {REMOVED_BY_LEGACY_CARD}; a configuration "
                         "that names it raises.")


def _reject_removed_settings(section: str, raw: Mapping[str, Any]) -> None:
    """Raise on a removed key or a removed value of `section` (legacy-removal card)."""
    for key in REMOVED_KEYS.get(section, ()):
        if key in raw:
            raise ValueError(f"{section}.{key} is {REMOVED_BY_LEGACY_CARD}; a configuration that "
                             "names it raises.")
    for key in REMOVED_BY_SPEC_125.get(section, {}):
        if key in raw:
            raise ValueError(removed_by_spec_125_message(section, key))
    for (value_section, key), _ in REMOVED_VALUES.items():
        if value_section == section and key in raw:
            _reject_removed_value(section, key, raw[key])


# Settings that are ablation controls only: reported as separate experiments and never part
# of a tuning search space, sweep config or tuning notebook (plan §9.1, §4.6).
NEVER_TUNED_DATA_KEYS: tuple[str, ...] = ("fact_layer",)
# The coupling is never a search-space parameter (v3-B has no gates: `symmetric` only).
NEVER_TUNED_MODEL_KEYS: tuple[str, ...] = ("coupling",)
# v3-B (spec v1.11 D-B1): no listen / broadcast gates; the D10/D11 modes are removed (legacy-removal B2).
COUPLING_MODES: tuple[str, ...] = ("symmetric",)
# D12 G0b diagnostic (gap ladder): never a search-space parameter (identity_maps removed, B1).
NEVER_TUNED_DIAGNOSTIC_KEYS: tuple[str, ...] = ("feature_normalization",)
# Part H (WISP, spec v1.3 §3.2): the path source and the WISP method constants are never tuned.
# Spec v1.15 J2 (card Part M, M10): the support `wisp_max_length` (l_max in {2, 3, 4, 5}) and the
# precision `wisp_walks_per_anchor` (r in {8, 16, 32, 64}) ARE tuned; they left this list.
PATH_SOURCES: tuple[str, ...] = ("schemas", "wisp")
NEVER_TUNED_WISP_KEYS: tuple[str, ...] = ("path_source", "path_weight", "path_weight_init",
                                           "path_weight_input", "wisp_proposal")
# Spec v1.15 J3 / experiment_settings.html §4.2 (second table): keys that are not components of
# the method are never in H2S-NN's search space (the tuner refuses them by exact name).
NEVER_TUNED_LEGACY_KEYS: tuple[str, ...] = (
    "K", "layer_dropout", "eta_init", "gamma_init", "coupling_gate_init", "encoder", "coupling",
    "path_sampler", "face_sample_k", "exclude_identity_metapaths", "metapath_templates",
    "feature_normalization", "per_side_scale", "identity_maps", "h0_only_readout",
    "direction_blind_maps", "free_path_maps", "endpoint_edges", "holonomy_edges",
    "ego_head",  # spec 1.25 Z3: an arm switch (C18), never a search key
    "no_path_cells", "uniform_path_gate", "num_label_prop_steps",
    "compute_relation_diagnostics", "checkpointing", "node_edge_memory_guard_fraction",
    "overlap_sampling", "resample_paths")
# Part H3: q = p ("uniform") or the adaptive defensive proposal (variance only; fixed by a gate).
WISP_PROPOSALS: tuple[str, ...] = ("uniform", "adaptive")

# Part MB (spec v1.21 §6; decisions MB1-MB3, N4, N5): training mode per dataset, never per trial.
TRAINING_MODES: tuple[str, ...] = ("full_batch", "minibatch")
#: Batch sizes tuned on the H2GB node-classification datasets (MB2; the same range every method).
MINIBATCH_BATCH_SIZES: tuple[int, ...] = (32, 256, 1024)
#: One epoch on the H2GB datasets = 8,192 training targets (`8192 / B` optimizer steps; MB2).
MINIBATCH_EPOCH_TARGETS: int = 8192
#: Targets per evaluation batch (N5); the metric is over the whole split (MB3).
EVAL_BATCH_TARGETS: int = 1024
#: Datasets on which `data.training_mode: minibatch` is the L5/C5 analysis flag (N4).
MINIBATCH_ANALYSIS_DATASETS: tuple[str, ...] = ("acm", "dblp")
#: The two large link-prediction tasks (mini-batch, MB4 of the design; data pending).
LARGE_LP_DATASETS: tuple[str, ...] = ("ogbn-mag_pp", "h-pokec_uu")


def default_training_mode(task_type: str, dataset_name: str) -> str:
    """The training mode of a dataset (MB1): mini-batch on the eight H2GB node-classification
    datasets and the two large link-prediction tasks; full batch / per graph elsewhere."""
    name = dataset_name.lower()
    if (task_type == "node_classification" and name in H2GB_NC_DATASETS) or (
            task_type == "link_prediction" and name in LARGE_LP_DATASETS):
        return "minibatch"
    return "full_batch"


def default_eval_period(dataset_name: str) -> int:
    """Epochs between evaluations in mini-batch: H2GB's `eval_period` (4; OAG 2); 1 for the
    analysis flag on ACM/DBLP (HGB evaluates every epoch)."""
    name = dataset_name.lower()
    if name in ("oag-cs", "oag-eng", "oag-chem"):
        return 2
    return 4 if name in H2GB_NC_DATASETS else 1
# Cell weight (Part H): "exp" = w_f = exp(g(xi_f)), gamma removed (it is the bias of g; spec v1.3
# §3.2c). The D11/D12 `sigmoid_gamma` was removed by the legacy-removal card.
PATH_WEIGHTS: tuple[str, ...] = ("exp",)
# The C2 weight ladder (spec v1.3 §5): inputs of g, nested restrictions on identical cells.
PATH_WEIGHT_INPUTS: tuple[str, ...] = ("full", "endpoints", "schema", "uniform")
FEATURE_NORMALIZATIONS: tuple[str, ...] = ("none", "row")
# v3-B (spec v1.11 R13, §6; card Part L): "anchored" = one anchored quadratic solve
# `(P^T P + tau L_hat) Y* = P^T h0` on the three-level sheaf energy (PCG, implicit backward). The v2
# `chebyshev` propagation was removed by the legacy-removal card. Never tuned.
PROPAGATIONS: tuple[str, ...] = ("anchored",)
# Spec v1.15 §6 GC (J6): pooling before the one Linear layer of the graph readout; tuned (M10).
GRAPH_POOLINGS: tuple[str, ...] = ("mean", "max", "add", "attention")
# v3-B arms (spec §6): every arm is a configuration of the one model under `propagation: anchored`
# (same WISP draw, maps, anchor, head). Comparison rows; "full" is the model; never tuned.
V3B_ARMS: tuple[str, ...] = ("full", "covering_only", "hub_A", "closure_only", "no_path_cells",
                             "instance_features", "free_cell_maps")
# Card §3: the solver tolerance, its schedule, T_max and tau's initialisation are fixed, never in a
# search space; the propagation and the arm are comparison switches.
NEVER_TUNED_V3B_KEYS: tuple[str, ...] = ("propagation", "arm", "tau_init", "solver_tolerance",
                                         "solver_warmup_tolerance", "solver_warmup_epochs",
                                         "solver_max_iterations", "tau_stop",
                                         "log_weight_range_stop")
# Spec 1.25 (Z2, Z-18): the TD-1 map rank m is a fixed method constant (4), never in a search space;
# a tuning base config must carry 4 (other values exist for unit tests only).
MAP_RANK: int = 4
# Spec 1.25 Z4 (Z-35 - Z-38): log w_f = L tanh(g / L), L = 10 fixed, never tuned.
PATH_LOG_WEIGHT_BOUND: float = 10.0
NEVER_TUNED_TD1_KEYS: tuple[str, ...] = ("map_rank", "path_log_weight_bound")
# Spec 1.25 Z2 / pre-registration §4.3 N2c: the type-only read-out (C_e = 0) is an evaluation switch of
# analysis scripts; refused in any training forward (the model raises) and in any tuning setup.
EVALUATION_ONLY_KEYS: tuple[str, ...] = ("type_only_maps", "knockout_nodes")
# Spec 1.23 X-11 (card 4 K1): `ablation.fact_maps_identity` = false (the model) or true (every fact map's
# orthogonal factor I, hence every transport I): S2 = arm full with identity maps, S0 = arm
# no_path_cells with identity maps. A comparison arm: refused in a tuning base config and never a
# search-space parameter, like `model.arm`.
IDENTITY_MAP_ARMS: tuple[str, ...] = ("full", "no_path_cells")
# Every arm key of a v3-B comparison arm, (section, key, value of the full model).
ARM_KEYS: tuple[tuple[str, str, str], ...] = (("model", "arm", "full"),
                                              ("ablation", "path_weight_input", "full"),
                                              ("ablation", "fact_maps_identity", "False"),
                                              # spec 1.24 Y4 (card 4b L3): two more arm switches
                                              ("ablation", "direction_blind_maps", "False"),
                                              ("ablation", "h0_only_readout", "False"),
                                              # spec 1.25 Z3 (C18): an arm of configuration (a),
                                              # not tuned on its own (no tuning.arm mode)
                                              ("ablation", "ego_head", "False"))
# Spec 1.23 X-6a / pre-registration §1 configuration (b) (card 4 K6, arm-tuning mode): the five arms
# tuned on their own (plus, 1.24 Y4, the two arm switches' own modes), and the one (section, key,
# value) each may set in a tuning base config.
ARM_TUNING_KEYS: dict[str, tuple[str, str, str]] = {
    "endpoints": ("ablation", "path_weight_input", "endpoints"),
    "closure_only": ("model", "arm", "closure_only"),
    "instance_features": ("model", "arm", "instance_features"),
    "no_path_cells": ("model", "arm", "no_path_cells"),
    "S2": ("ablation", "fact_maps_identity", "True"),
    # spec 1.24 Y4 (card 4b L3): accepted only in their own arm mode (not configuration (b) arms of
    # the pre-registration; the mode exists so that each arm switch has exactly one accepted place)
    "direction_blind_maps": ("ablation", "direction_blind_maps", "True"),
    "h0_only": ("ablation", "h0_only_readout", "True"),
}
# Spec 1.24 Y4 (card 4b L2): search keys with no effect in an arm-tuning sweep, dropped from that arm's
# space by the tuning launcher (they keep the base config's value, which is never read). Each entry is
# shown unread by `tests/test_card4b_prefreeze.py` (the arm's outputs do not change with the key).
# `no_path_cells`: cells are not in the solve and g's weights are unused (`h2snn_model.py`
# `cells_in_solve`), so l_max and r only change the unused draw. The main table drops nothing.
ARM_INERT_SEARCH_KEYS: dict[str, tuple[str, ...]] = {
    "endpoints": (),
    "closure_only": (),
    "instance_features": (),
    "no_path_cells": ("wisp_max_length", "wisp_walks_per_anchor"),
    "S2": (),
    "direction_blind_maps": (),
    "h0_only": (),
}


def arm_search_space(parameters: Mapping[str, Any], tuning_arm: str) -> dict[str, Any]:
    """The search space of an arm-tuning sweep: `parameters` without the arm's inert keys
    (`ARM_INERT_SEARCH_KEYS`). Refused without an arm (a main-table sweep drops nothing)."""
    if not tuning_arm:
        raise ValueError("dropping search keys is for arm-tuning sweeps only (tuning.arm); a "
                         "main-table sweep keeps every key (spec 1.24 Y4).")
    if tuning_arm not in ARM_INERT_SEARCH_KEYS:
        raise ValueError(f"tuning.arm must be one of {tuple(ARM_INERT_SEARCH_KEYS)}, got "
                         f"{tuning_arm!r}.")
    inert = ARM_INERT_SEARCH_KEYS[tuning_arm]
    missing = [key for key in inert if key not in parameters]
    if missing:
        raise ValueError(f"inert keys {missing} of arm {tuning_arm!r} are not in the search space.")
    return {key: value for key, value in parameters.items() if key not in inert}


#: Spec v1.22 W2 (decisions log 2026-11-13, "H2S-NN LP decoder"): the refusal of `concat_mlp`.
REMOVED_DECODER_MESSAGE = (
    "{where}: concat_mlp is removed from tuning and runs (spec v1.22 W2); H2S-NN's LP decoder is "
    "tuned in {{dot, distmult}}, the LP head shared with every baseline.")


def reject_never_tuned_settings(
    raw_config: Mapping[str, Any] | None,
    search_parameters: Any = (),
) -> None:
    """Refuse a tuning setup that touches a never-tuned ablation control.

    Raises if the base config sets `data.fact_layer: untied`, or if any search-space
    parameter name mentions `fact_layer` (with any values). The model's default is the tied
    layer, so the untied control is reachable only by setting it explicitly.
    """
    data = (raw_config or {}).get("data") or {}
    # Legacy-removal card: removed v1/v2 settings raise first, in the base config and in the space.
    for section in ("model", "ablation", "data"):
        _reject_removed_settings(section, (raw_config or {}).get(section) or {})
    for name in search_parameters:
        if str(name).split(".")[-1] in _REMOVED_KEY_NAMES:
            raise ValueError(f"tuning search space contains {name!r}: {REMOVED_BY_LEGACY_CARD}.")
        last = str(name).split(".")[-1]
        if last in _REMOVED_125_KEY_NAMES:
            section = next(s for s, keys in REMOVED_BY_SPEC_125.items() if last in keys)
            raise ValueError(f"tuning search space contains {name!r}: "
                             + removed_by_spec_125_message(section, last))
    optim = (raw_config or {}).get("optim") or {}
    # Spec v1.15 §6 (J4): no learning-rate scheduler and no gradient clipping for any method.
    if str(optim.get("scheduler", "none")) != "none" or float(optim.get("grad_clip", 0.0)) > 0:
        raise ValueError(
            f"optim.scheduler {optim.get('scheduler')!r} / optim.grad_clip {optim.get('grad_clip')!r}: "
            "the shared protocol has no scheduler and no gradient clipping (spec v1.15 §6); "
            "remove them from a tuning base config.")
    if str(data.get("fact_layer", "")).lower() == "untied":
        raise ValueError(
            "data.fact_layer: untied is an ablation control and must not be used in tuning "
            "(plan §9.1); tune the tied model and report untied separately."
        )
    model = (raw_config or {}).get("model") or {}
    # Spec 1.25 Z2 (Z-18): m = 4 is fixed; N2c's type-only switch is evaluation-only.
    if "map_rank" in model and model.get("map_rank") != MAP_RANK:
        raise ValueError(f"model.map_rank: {model.get('map_rank')!r} in a tuning base config; the TD-1 "
                         f"rank is fixed at {MAP_RANK} and never tuned (spec 1.25 Z2, Z-18).")
    if ("path_log_weight_bound" in model
            and float(model.get("path_log_weight_bound")) != PATH_LOG_WEIGHT_BOUND):
        raise ValueError(f"model.path_log_weight_bound: {model.get('path_log_weight_bound')!r} in a "
                         f"tuning base config; L is fixed at {PATH_LOG_WEIGHT_BOUND} and never tuned "
                         "(spec 1.25 Z4, Z-38).")
    evaluation = (raw_config or {}).get("evaluation") or {}
    if evaluation.get("type_only_maps", False) is not False:
        raise ValueError("evaluation.type_only_maps is the N2c type-only read-out (pre-registration "
                         "§4.3), set only by evaluation and analysis scripts; refused in tuning.")
    if evaluation.get("knockout_nodes"):
        raise ValueError("evaluation.knockout_nodes is the F3 face knockout at evaluation (ablation plan "
                         "v2, card 5 U2), set only by analysis scripts; refused in tuning.")
    # Card 4 K6 (b), spec 1.23 X-6a: `tuning.arm` names one of the five separately tuned arms; then
    # exactly that arm's key (and value) is accepted, every other arm key is still refused. Without
    # it (the main table) every arm key is refused.
    arm_mode = str(((raw_config or {}).get("tuning") or {}).get("arm", ""))
    if arm_mode and arm_mode not in ARM_TUNING_KEYS:
        raise ValueError(f"tuning.arm must be one of {tuple(ARM_TUNING_KEYS)}, got {arm_mode!r}.")
    allowed = ARM_TUNING_KEYS.get(arm_mode)
    sections = {"model": model, "ablation": (raw_config or {}).get("ablation") or {}}
    for section, key, default in ARM_KEYS:
        value = str(sections[section].get(key, default))
        if value == default or (allowed is not None and (section, key, value) == allowed):
            continue
        if section == "model":
            raise ValueError(
                f"model.arm: {value} is a v3-B comparison arm (spec v1.11 §6) and must not be used "
                "in tuning; tune the full model and report the arm separately (or tune that arm "
                "on its own with tuning.arm, spec 1.23).")
        if key == "path_weight_input":
            raise ValueError(
                "ablation.path_weight_input other than full is a C2 ladder arm and must not be used "
                "in tuning (endpoints only under tuning.arm: endpoints).")
        if key == "fact_maps_identity":
            raise ValueError(
                "ablation.fact_maps_identity: true is the maps = I comparison arm (S2/S0, spec 1.23) "
                "and must not be used in tuning; tune the full model and report the arm separately "
                "(S2 only under tuning.arm: S2).")
        raise ValueError(
            f"ablation.{key}: true is a comparison arm and must not be used in a main-table tuning "
            "base config (spec 1.24 Y4); only under its own tuning.arm.")
    if allowed is not None:
        section, key, value = allowed
        if str(sections[section].get(key, "")) != value:
            raise ValueError(f"tuning.arm: {arm_mode} needs {section}.{key}: {value} in the base "
                             "config (the arm being tuned).")
    for name in search_parameters:
        if str(name).split(".")[-1] == "fact_maps_identity":
            raise ValueError(f"tuning search space contains {name!r}: ablation.fact_maps_identity (maps = I arm, "
                             "spec 1.23) is a comparison switch, never tuned.")
    dataset = str(data.get("dataset_name", "acm")).lower()
    node_classification = (str(data.get("task_type", "")) or DATASET_TASK_TYPES.get(dataset, "")
                           ) == "node_classification"
    if str(data.get("path_source", "")) == "schemas" and node_classification:
        raise ValueError(
            "data.path_source: schemas is the fixed-literature-schema comparison row for node "
            "classification (spec v1.4 E7) and must not be used in tuning."
        )
    # Spec v1.15 J2: l_max and r are tuned (no pre-registered value, no calibrated-r rule in a
    # tuning base config); the proposal stays fixed (spec §6 WISP settings).
    # Part MB (MB4; decisions MB1, MB2, N4): the training mode is per dataset, never a trial value;
    # the mini-batch analysis flag (ACM, DBLP) and the epoch definition are refused by the tuner;
    # the batch size is tuned on the H2GB node-classification datasets only.
    if str(data.get("training_mode", "")) == "minibatch" and dataset not in H2GB_NC_DATASETS:
        raise ValueError(
            "data.training_mode: minibatch outside the H2GB datasets is the L5/C5 analysis flag "
            "(decision N4) and must not be used in tuning.")
    if data.get("epoch_targets"):
        raise ValueError("data.epoch_targets is resolved per dataset (8,192 training targets on "
                         "the H2GB datasets, decision MB2); it is never set by the tuner.")
    if str(data.get("wisp_proposal", "uniform")) != "uniform":
        raise ValueError("data.wisp_proposal: adaptive is not the pre-registered proposal "
                         "(spec §6) and must not be used in a tuning base config.")
    # Spec v1.22 W2: H2S-NN's LP decoder is tuned in {dot, DistMult}, the LP head shared with every
    # baseline; `concat_mlp` (removed from the model and refused by `DataConfig` validation, M3a-fix)
    # is refused in a base config, in a search space and in a trial's values.
    if str(data.get("decoder_type", "dot")) == "concat_mlp":
        raise ValueError(REMOVED_DECODER_MESSAGE.format(where="data.decoder_type in the base config"))
    if isinstance(search_parameters, Mapping):
        for name, spec in search_parameters.items():
            if str(name).split(".")[-1] != "decoder_type":
                continue
            values = spec.get("values", [spec.get("value")]) if isinstance(spec, Mapping) else (
                list(spec) if isinstance(spec, (list, tuple)) else [spec])
            if "concat_mlp" in [str(v) for v in values]:
                raise ValueError(REMOVED_DECODER_MESSAGE.format(
                    where=f"tuning search space / trial value {name!r}"))
    for name in search_parameters:
        last = str(name).split(".")[-1]
        if last in ("training_mode", "epoch_targets", "eval_period"):
            raise ValueError(f"tuning search space contains {name!r}: the training mode, epoch "
                             "and evaluation period are fixed per dataset (decisions MB1, MB2).")
        if last == "batch_size" and dataset not in H2GB_NC_DATASETS:
            raise ValueError(f"tuning search space contains {name!r} on {dataset!r}: the batch "
                             "size is tuned on the H2GB node-classification datasets only (MB2).")
        if any(key in str(name) for key in NEVER_TUNED_DIAGNOSTIC_KEYS):
            raise ValueError(
                f"tuning search space contains {name!r}: feature_normalization "
                "are D12 diagnostics, never tuned."
            )
        if str(name).split(".")[-1] in NEVER_TUNED_TD1_KEYS + EVALUATION_ONLY_KEYS:
            raise ValueError(
                f"tuning search space contains {name!r}: the TD-1 rank m (= {MAP_RANK}), the weight "
                f"bound L (= {PATH_LOG_WEIGHT_BOUND}) and the N2c type-only read-out are never tuned "
                "(spec 1.25 Z2, Z4, Z-18, Z-38; pre-registration §4.3).")
        if str(name).split(".")[-1] in NEVER_TUNED_V3B_KEYS:
            raise ValueError(
                f"tuning search space contains {name!r}: the v3-B propagation, arm, tau init and "
                f"solver settings ({', '.join(NEVER_TUNED_V3B_KEYS)}) are fixed, never tuned "
                "(card Part L §3)."
            )
        if str(name).split(".")[-1] in NEVER_TUNED_LEGACY_KEYS:
            raise ValueError(
                f"tuning search space contains {name!r}: not a component of the method (spec "
                "v1.15 J3; experiment_settings.html §4.2); never in H2S-NN's search space.")
        if str(name).split(".")[-1] in NEVER_TUNED_WISP_KEYS:
            raise ValueError(
                f"tuning search space contains {name!r}: the WISP settings "
                f"({', '.join(NEVER_TUNED_WISP_KEYS)}) are pre-registered or comparison arms, "
                "never tuned (spec v1.4 §6)."
            )
        if any(key in str(name) for key in NEVER_TUNED_DATA_KEYS):
            raise ValueError(
                f"tuning search space contains {name!r}: fact_layer is never tuned (plan §9.1)."
            )
        if any(key in str(name) for key in NEVER_TUNED_MODEL_KEYS):
            raise ValueError(
                f"tuning search space contains {name!r}: ablation.coupling is never tuned "
                "(plan §10.5)."
            )


@dataclass(slots=True)
class MetaPathConfig:
    name: str
    node_types: tuple[str, ...]
    sample_per_anchor: int | None = None
    # Optional explicit hops [(relation_name, "+" | "-"), ...], one per node-type
    # transition (D7). Needed when a transition resolves to more than one (relation,
    # direction) under the active fact layer, e.g. ACM paper -> paper (cite +, cite -).
    hops: tuple[tuple[str, str], ...] | None = None

    def __post_init__(self) -> None:
        if self.hops is None:
            return
        hops = tuple((str(hop[0]), str(hop[1])) for hop in self.hops)
        if any(len(hop) != 2 for hop in self.hops) or any(s not in {"+", "-"} for _, s in hops):
            raise ValueError(
                f"metapath {self.name!r}: hops must be [relation_name, '+' | '-'] pairs, "
                f"got {self.hops!r}."
            )
        if len(hops) != len(self.node_types) - 1:
            raise ValueError(
                f"metapath {self.name!r}: {len(hops)} hops for {len(self.node_types)} node types."
            )
        self.hops = hops

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MetaPathConfig":
        _reject_unknown_keys("data.metapath_templates[]", raw, cls)
        hops = raw.get("hops")
        return cls(
            name=str(raw["name"]),
            node_types=tuple(str(value) for value in raw["node_types"]),
            sample_per_anchor=raw.get("sample_per_anchor"),
            hops=None if hops is None else tuple(tuple(hop) for hop in hops),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "node_types": list(self.node_types),
            "sample_per_anchor": self.sample_per_anchor,
            "hops": None if self.hops is None else [list(hop) for hop in self.hops],
        }


NODE_CLASSIFICATION_PRESETS: dict[str, dict[str, Any]] = {
    "acm": {
        "target_node_type": "paper",
        "metapath_templates": (
            MetaPathConfig(name="PAP", node_types=("paper", "author", "paper")),
            MetaPathConfig(name="PSP", node_types=("paper", "subject", "paper")),
        ),
    },
    "dblp": {
        "target_node_type": "author",
        "metapath_templates": (
            MetaPathConfig(name="APA", node_types=("author", "paper", "author")),
            MetaPathConfig(
                name="APTPA",
                node_types=("author", "paper", "term", "paper", "author"),
                sample_per_anchor=50,
            ),
        ),
    },
    "imdb": {
        "target_node_type": "movie",
        "metapath_templates": (
            MetaPathConfig(name="MAM", node_types=("movie", "actor", "movie")),
            MetaPathConfig(name="MDM", node_types=("movie", "director", "movie")),
        ),
    },
    # HGB Freebase (Part P P3): target book, no node features. No old preset list existed for
    # Freebase; the legacy schema rows do not run on it (the literature row uses
    # LITERATURE_METAPATHS["freebase"]).
    "freebase": {
        "target_node_type": "book",
        "metapath_templates": (),
    },
    # H2GB NC (Part M3b B2): H2GB's `dataset.task_entity` of each config (`src/data/h2gb_nc.py`
    # H2GB_NC_SPECS); no meta-path list (WISP reads none; no fixed-literature-schema row on H2GB).
    **{name: {"target_node_type": target, "metapath_templates": ()} for name, target in (
        ("ogbn-mag", "paper"), ("mag-year", "paper"), ("oag-cs", "paper"), ("oag-eng", "paper"),
        ("oag-chem", "paper"), ("ieee-cis-g", "transaction"), ("h-pokec", "user"),
        ("pdns", "domain_node"))},  # PDNS: card baselines-h2gb C2 (H2GB task_entity, PDNS-*.yaml)
}

# The literature meta-path list of the fixed-literature-schema row and of the schema read-out
# (spec v1.19 §6, O-1 = (a), author 2026-11-13; card Part O O2/O3). One table: its source and its
# per-dataset entries. HGB's published meta-path table, the paths that start at the target type,
# on ACM, DBLP, IMDB and Freebase only (no row on H2GB datasets). Relation-level definitions from
# HGB's code (docs/predefined_metapaths.md §2): MAGNN NC/benchmark/methods/MAGNN/run_ACM.py:20
# (ACM [2,3] [4,5] [0,2,3] [0,4,5] [1,2,3] [1,4,5] over link ids 0 paper-cite-paper, 1
# paper-ref-paper, 2/3 paper-author, 4/5 paper-subject), run_DBLP.py:20, run_IMDB.py:19 (target
# movie: [0,1] [2,3]); HAN NC/benchmark/methods/HAN/utils.py:234 for Freebase (DGL edge names: 'ab'
# = link a->b stored, a reversed link otherwise, utils.py:180-201). Hops name the relations as
# PyG's HGBDataset names them (`<src>__<rel>__<dst>`; IMDB's movie->actor is `movie__>actorh__actor`
# in HGB's info.dat); '+' along the stored relation, '-' against it. The old
# `NODE_CLASSIFICATION_PRESETS` lists stay for the legacy schema rows only (`resolved()`).
LITERATURE_SCHEMA_SOURCE: str = (
    "HGB published meta-path table, paths starting at the target type (spec v1.19 §6); relation "
    "level from HGB's code (MAGNN run_ACM.py:20, run_DBLP.py:20, run_IMDB.py:19; HAN "
    "utils.py:234 for Freebase; docs/predefined_metapaths.md §2)")


def _literature_path(name: str, node_types: tuple[str, ...],
                     hops: tuple[tuple[str, str], ...]) -> MetaPathConfig:
    return MetaPathConfig(name=name, node_types=node_types, hops=hops)


LITERATURE_METAPATHS: dict[str, tuple[MetaPathConfig, ...]] = {
    "acm": (  # target paper
        _literature_path("PAP", ("paper", "author", "paper"),
                         (("paper__to__author", "+"), ("author__to__paper", "+"))),
        _literature_path("PSP", ("paper", "subject", "paper"),
                         (("paper__to__subject", "+"), ("subject__to__paper", "+"))),
        _literature_path("PcPAP", ("paper", "paper", "author", "paper"),
                         (("paper__cite__paper", "+"), ("paper__to__author", "+"),
                          ("author__to__paper", "+"))),
        _literature_path("PcPSP", ("paper", "paper", "subject", "paper"),
                         (("paper__cite__paper", "+"), ("paper__to__subject", "+"),
                          ("subject__to__paper", "+"))),
        _literature_path("PrPAP", ("paper", "paper", "author", "paper"),
                         (("paper__ref__paper", "+"), ("paper__to__author", "+"),
                          ("author__to__paper", "+"))),
        _literature_path("PrPSP", ("paper", "paper", "subject", "paper"),
                         (("paper__ref__paper", "+"), ("paper__to__subject", "+"),
                          ("subject__to__paper", "+"))),
    ),
    "dblp": (  # target author
        _literature_path("APA", ("author", "paper", "author"),
                         (("author__to__paper", "+"), ("paper__to__author", "+"))),
        _literature_path("APTPA", ("author", "paper", "term", "paper", "author"),
                         (("author__to__paper", "+"), ("paper__to__term", "+"),
                          ("term__to__paper", "+"), ("paper__to__author", "+"))),
        _literature_path("APVPA", ("author", "paper", "venue", "paper", "author"),
                         (("author__to__paper", "+"), ("paper__to__venue", "+"),
                          ("venue__to__paper", "+"), ("paper__to__author", "+"))),
    ),
    "imdb": (  # target movie
        _literature_path("MDM", ("movie", "director", "movie"),
                         (("movie__to__director", "+"), ("director__to__movie", "+"))),
        _literature_path("MAM", ("movie", "actor", "movie"),
                         (("movie__>actorh__actor", "+"), ("actor__to__movie", "+"))),
    ),
    "freebase": (  # target book; HAN's codes ['00','00'] ['01','10'] ['05','52','20'] ['04','40']
        # ['04','43','30'] ['06','61','10'] ['07','70'] (utils.py:234)
        _literature_path("BB", ("book", "book", "book"),
                         (("book__and__book", "+"), ("book__and__book", "+"))),
        _literature_path("BFB", ("book", "film", "book"),
                         (("book__to__film", "+"), ("book__to__film", "-"))),
        _literature_path("BLMB", ("book", "location", "music", "book"),
                         (("book__on__location", "+"), ("music__on__location", "-"),
                          ("music__in__book", "+"))),
        _literature_path("BPB", ("book", "people", "book"),
                         (("people__to__book", "-"), ("people__to__book", "+"))),
        _literature_path("BPSB", ("book", "people", "sports", "book"),
                         (("people__to__book", "-"), ("people__to__sports", "+"),
                          ("book__on__sports", "-"))),
        _literature_path("BOFB", ("book", "organization", "film", "book"),
                         (("book__about__organization", "+"), ("organization__in__film", "+"),
                          ("book__to__film", "-"))),
        _literature_path("BUB", ("book", "business", "book"),
                         (("business__about__book", "-"), ("business__about__book", "+"))),
    ),
}


def literature_walk_split(walks_per_anchor: int, num_paths: int) -> tuple[int, ...]:
    """Walks per anchor of each listed meta-path in the fixed-literature-schema row (spec v1.19
    §6, O-2): the tuned r split evenly over the listed paths, at least one each. With r = q k + s
    (0 <= s < k) the first s paths (table order) get q + 1 and the rest q, so the walks sum to r.
    Raises when r < k (one walk each would exceed r; unreachable for r in {8, 16, 32, 64})."""
    if num_paths < 1:
        raise ValueError("the literature list is empty.")
    if walks_per_anchor < num_paths:
        raise ValueError(
            f"walks per anchor r = {walks_per_anchor} cannot give each of the {num_paths} listed "
            "meta-paths at least one walk while summing to r (spec v1.19 §6).")
    base, extra = divmod(walks_per_anchor, num_paths)
    return tuple(base + (1 if i < extra else 0) for i in range(num_paths))


def literature_lengths(dataset_name: str) -> tuple[int, ...]:
    """Distinct lengths (hops) of the dataset's listed meta-paths, ascending."""
    return tuple(sorted({len(t.node_types) - 1
                         for t in LITERATURE_METAPATHS[dataset_name.lower()]}))

# Backward-compatible alias — kept because it's the name older configs/tooling import.
# r (walks per anchor) by dataset and l_max, by the H1/H6 incidence rule: the smallest r whose
# evaluation-draw incidences (seed 42) reach the dataset's schemas-run budget (ACM 403,122, DBLP
# 862,788, IMDB 143,052). docs/WISP_evidence/k3_calibrate_r.json (spec v1.6 E11). DBLP has no
# entry at l_max 2: even every walk (revisits allowed) gives at most 511,887 incidences.
WISP_WALKS_PER_ANCHOR: dict[str, dict[int, int]] = {
    "acm": {2: 64, 3: 47, 4: 42, 5: 38, 6: 36},
    "dblp": {3: 93, 4: 65, 5: 55, 6: 48},
    "imdb": {2: 25, 3: 13, 4: 12, 5: 11, 6: 11},
}

DATASET_PRESETS = NODE_CLASSIFICATION_PRESETS

LINK_PREDICTION_PRESETS: dict[str, dict[str, Any]] = {
    # Derived tasks (Part J; spec v1.8): fixed split files under data/LP/lp_derived/<task>;
    # targets as recorded in scripts/lp/write_hgb_negatives.py:44-47 and each task's
    # split_meta.json `target_relation` (Part P P2: the bundles build them by name).
    "acm_pa": {"target_relation": ("paper", "rel_2", "author"),
               "neg_sampling_mode": "resample_each_epoch"},
    "acm_pp": {"target_relation": ("paper", "rel_0", "paper"),
               "neg_sampling_mode": "resample_each_epoch"},
    "dblp_ap": {"target_relation": ("author", "rel_0", "paper"),
                "neg_sampling_mode": "resample_each_epoch"},
    "imdb_ma": {"target_relation": ("movie", "rel_2", "actor"),
                "neg_sampling_mode": "resample_each_epoch"},
    "freebase_bb": {"target_relation": ("book", "rel_0", "book"),
                    "neg_sampling_mode": "resample_each_epoch"},
    "lastfm": {
        # HGB local-format LastFM (data/LP/LastFM): node.dat/link.dat/link.dat.test,
        # relation 0 is "user-artist" — the sole relation in link.dat.test.
        "target_relation": ("user", "rel_0", "artist"),
        "neg_sampling_mode": "resample_each_epoch",
        "link_val_ratio": 0.10,
    },
    "amazonbook": {
        "target_relation": ("user", "rates", "book"),
        "neg_sampling_mode": "resample_each_epoch",
        "link_val_ratio": 0.09,
        "link_test_ratio": 0.10,
    },
    "pubmed": {
        "target_relation": ("disease", "rel_2", "disease"),
        "neg_sampling_mode": "resample_each_epoch",
        "link_val_ratio": 0.10,
    },
    "youtube": {
        "target_relation": ("user", "rel_0", "user"),
        "neg_sampling_mode": "resample_each_epoch",
        "link_val_ratio": 0.10,
    },
    # card 2 D4b: the large LP tasks' target relations, as `src/data/large_lp.py: LARGE_LP_TASKS` (a test checks
    # they are equal); split, negatives and message graph are the task files' (`LargeLinkBundle`), never these ratios.
    "ogbn-mag_pp": {"target_relation": ("paper", "cites", "paper"),
                    "neg_sampling_mode": "resample_each_epoch"},
    "h-pokec_uu": {"target_relation": ("user", "has_friend", "user"),
                   "neg_sampling_mode": "resample_each_epoch"},
    "amazon": {
        # HGB's official Amazon LP benchmark (data/amazon): single node type
        # "product", two relations (rel_0 = co-view, rel_1 = co-purchase) both
        # pooled as one "product-product" target — see target_relation_ids in
        # _LOCAL_HGB_LINK_DATASETS. target_relation here names the first one;
        # the loader pools both.
        "target_relation": ("product", "rel_0", "product"),
        "neg_sampling_mode": "resample_each_epoch",
        # HGB holds out a validation edge with probability 1 - train_ratio = 0.10
        # (HGB/LP/benchmark/scripts/data_loader.py:44), which is what LastFM, PubMed, and
        # YouTube above already use. Amazon was the one dataset left at 0.09, so it was
        # the one dataset whose split could not be described as HGB's.
        #
        # The rate is not the realised fraction: `_split_edge_index_hgb_by_head` keeps
        # the first edge of every head node in train unconditionally, exactly as HGB
        # does, so the draw only applies to the remainder and the realised validation
        # share lands below 0.10.
        "link_val_ratio": 0.10,
        "link_test_ratio": 0.10,
    },
}

#: Shared by every graph-classification dataset.
#
# HINPool's evaluation protocol (references/background/HINPOOL.pdf, and hinpool/utils/utils.py:18-48):
# a stratified 80/10/10 holdout repeated over five seeded runs, with 100-epoch early
# stopping on validation. They argue explicitly against 10-fold CV as usually practised,
# because reporting the best test score reached during training leaks through model
# selection -- which is what tud_benchmark's inner loop does
# (gnn_evaluation.py: `if val_acc > best_val_acc: best_test = test(test_loader)`).
# Their four datasets are ours, so matching their protocol makes the numbers directly
# comparable to their Table 2.
_GRAPH_HOLDOUT_PRESET: dict[str, Any] = {
    "split_protocol": "stratified_holdout",
    "num_runs": 5,
}

# Spec v1.15 §6 GC (HetSheaf's protocol in every point, author D7): one random 80/10/10 split
# (`torch.randperm` with seed 42; not stratified, not CV), the same for every training seed;
# hetsheaf/datasets/graph_classification.py:240-251 (commit 6964e1e).
_GRAPH_HETSHEAF_PRESET: dict[str, Any] = {
    "split_protocol": "hetsheaf_random",
    "split_seed": 42,
}

GRAPH_CLASSIFICATION_PRESETS: dict[str, dict[str, Any]] = {
    "mutag": _GRAPH_HETSHEAF_PRESET,
    "proteins": _GRAPH_HETSHEAF_PRESET,
    "enzymes": _GRAPH_HETSHEAF_PRESET,
    "nci1": _GRAPH_HETSHEAF_PRESET,
}

# Spec v1.15 §6, J4 (card Part M, M9): epochs, early stopping and the selection metric per task
# and source protocol, shared by H2S-NN and every baseline (src/baselines/budget.py reads this
# table). `patience: None` = no early stopping (the best validation epoch is selected).
# Card 16 part 2 (author 2026-11-22; docs/ops_evidence/epoch_budget_2026-11-22): tuned cells of HGB NC, LP
# and H2GB NC train at most 500 epochs with patience 40 (was HGB NC 300/30, LP 40/40, H2GB NC 500 without
# early stopping); H2GB loops check it at their evaluations (every eval_period epochs), patience counting
# epochs. Published-configuration cells keep their source's budget. GC: HetSheaf (early stopping on
# validation LOSS, patience 50, test with the final weights; epochs 200 = HetSheaf's gc_config.yaml,
# 500 = its sweep and the H2S-NN GC configs, card 13).
# NC/LP monitor the validation metric (NC Macro-F1, LP ROC-AUC), not the validation loss.
@dataclass(frozen=True, slots=True)
class ProtocolBudget:
    source: str
    epochs: int
    patience: int | None
    monitor: str
    mode: str


PROTOCOL_BUDGETS: dict[tuple[str, str], ProtocolBudget] = {
    ("node_classification", "hgb"): ProtocolBudget("hgb", 500, 40, "macro_f1", "max"),
    ("node_classification", "h2gb"): ProtocolBudget("h2gb", 500, 40, "macro_f1", "max"),
    ("link_prediction", "hgb"): ProtocolBudget("hgb", 500, 40, "auroc", "max"),
    ("graph_classification", "hetsheaf"): ProtocolBudget("hetsheaf", 200, 50, "loss", "min"),
}
# H2GB node-classification datasets (spec v1.15 §6; data pending, M11).
H2GB_NC_DATASETS: tuple[str, ...] = ("ogbn-mag", "mag-year", "oag-cs", "oag-eng", "oag-chem",
                                     "ieee-cis-g", "h-pokec", "pdns")


def protocol_budget(task_type: str, dataset_name: str = "") -> ProtocolBudget:
    """The budget of `task_type` under its source protocol (H2GB for the H2GB NC datasets)."""
    if task_type == "node_classification":
        source = "h2gb" if dataset_name.lower() in H2GB_NC_DATASETS else "hgb"
    elif task_type == "link_prediction":
        source = "hgb"
    elif task_type == "graph_classification":
        source = "hetsheaf"
    else:
        raise ValueError(f"Unsupported task {task_type!r}.")
    return PROTOCOL_BUDGETS[(task_type, source)]


#: Positive links per optimizer step in link prediction (HGB's 8,192; design §6, MB4), full graph and large.
LP_POSITIVES_PER_STEP: int = 8192


@dataclass(frozen=True, slots=True)
class BatchBudget:
    """How a dataset class is batched, the same for H2S-NN and every baseline (spec §6; MB1-MB4; card Part M3b
    B8). With `PROTOCOL_BUDGETS` (epochs, patience, monitor) this is the one budget table; `budget_table()`
    lists both per (task, dataset class)."""

    dataset_class: str
    mode: str                              # "full_batch" | "minibatch"
    batch_sizes: tuple[int, ...] | None    # the tuned range (None: not tuned)
    epoch: str                             # what one epoch is
    epoch_targets: int | None              # NC mini-batch: training targets per epoch
    positives_per_step: int | None         # LP: positive links per step (1:1 negatives)
    evaluation: str


BATCH_BUDGETS: dict[tuple[str, str], BatchBudget] = {
    ("node_classification", "hgb"): BatchBudget(
        "hgb_nc", "full_batch", None, "one full-graph step", None, None, "whole split, every epoch"),
    ("node_classification", "h2gb"): BatchBudget(
        "h2gb_nc", "minibatch", MINIBATCH_BATCH_SIZES, f"{MINIBATCH_EPOCH_TARGETS:,} training targets "
        "(epoch_targets / B steps)", MINIBATCH_EPOCH_TARGETS, None,
        "whole split in batches, every eval_period epochs (H2GB's: 4; OAG 2)"),
    ("link_prediction", "hgb"): BatchBudget(
        "local_lp", "full_batch", None, "one pass over the training positives", None, LP_POSITIVES_PER_STEP,
        "all validation/test links, every epoch"),
    ("link_prediction", "large"): BatchBudget(
        "large_lp", "minibatch", None, "one pass over the training positives", None, LP_POSITIVES_PER_STEP,
        "all validation/test links, every epoch (endpoint scopes once per evaluation)"),
    ("graph_classification", "hetsheaf"): BatchBudget(
        "gc", "per_graph", None, "one pass over the training graphs", None, None, "as HetSheaf"),
}


def budget_class(task_type: str, dataset_name: str = "") -> tuple[str, str]:
    """(task, source) of a dataset: the key of `PROTOCOL_BUDGETS` and `BATCH_BUDGETS`."""
    name = dataset_name.lower()
    if task_type == "node_classification":
        return task_type, ("h2gb" if name in H2GB_NC_DATASETS else "hgb")
    if task_type == "link_prediction":
        return task_type, ("large" if name in LARGE_LP_DATASETS else "hgb")
    if task_type == "graph_classification":
        return task_type, "hetsheaf"
    raise ValueError(f"Unsupported task {task_type!r}.")


def batch_budget(task_type: str, dataset_name: str = "") -> BatchBudget:
    """The batch range and epoch definition of a dataset (one place: H2S-NN, the registry, the adapters)."""
    return BATCH_BUDGETS[budget_class(task_type, dataset_name)]


def budget_table() -> list[dict[str, Any]]:
    """One row per (task, dataset class): epochs, patience, monitor (`PROTOCOL_BUDGETS`) and batching
    (`BATCH_BUDGETS`); the large LP tasks share the HGB LP epochs and patience."""
    rows = []
    for (task, source), batch in BATCH_BUDGETS.items():
        protocol = PROTOCOL_BUDGETS[(task, "hgb" if source == "large" else source)]
        rows.append({"task": task, "class": batch.dataset_class, "epochs": protocol.epochs,
                     "patience": protocol.patience, "monitor": protocol.monitor, "mode": batch.mode,
                     "batch_sizes": batch.batch_sizes, "epoch": batch.epoch,
                     "positives_per_step": batch.positives_per_step, "evaluation": batch.evaluation})
    return rows


DATASET_TASK_TYPES: dict[str, str] = {
    "acm": "node_classification",
    "dblp": "node_classification",
    "imdb": "node_classification",
    "freebase": "node_classification",  # HGB Freebase NC (Part P P3)
    # H2GB NC with a loader (Part M3b B2; PDNS: B5)
    **{name: "node_classification" for name in ("ogbn-mag", "mag-year", "oag-cs", "oag-eng",
                                                 "oag-chem", "ieee-cis-g", "h-pokec", "pdns")},
    "lastfm": "link_prediction",
    "acm_pa": "link_prediction",
    "acm_pp": "link_prediction",
    "dblp_ap": "link_prediction",
    "imdb_ma": "link_prediction",
    "freebase_bb": "link_prediction",
    "amazonbook": "link_prediction",
    "pubmed": "link_prediction",
    "youtube": "link_prediction",
    "amazon": "link_prediction",
    # card 2 D4b: the two large LP tasks (mini-batch, MB1; data from the baselines' LargeLinkBundle)
    **{name: "link_prediction" for name in LARGE_LP_DATASETS},
    "mutag": "graph_classification",
    "proteins": "graph_classification",
    "enzymes": "graph_classification",
    "nci1": "graph_classification",
}


@dataclass(slots=True)
class DataConfig:
    dataset_name: str = "acm"
    root: Path = Path("data")
    task_type: str = ""   # "" -> inferred from DATASET_TASK_TYPES in resolved()

    # --- node classification ---
    target_node_type: str = ""
    metapath_templates: tuple[MetaPathConfig, ...] = field(default_factory=tuple)
    num_label_prop_steps: int = 3
    acm_val_ratio: float = 0.2
    acm_split_seed: int = 42
    face_sample_k: int = 50
    exclude_identity_metapaths: bool = True
    # Per-relation agreement statistics used only for reporting (see
    # src/data/preprocessing.py: compute_relation_diagnostics). Off by default: the model
    # does not consume them, and computing the structural atoms costs a Python-level
    # per-node two-hop pass. scripts/h2snn_paper_studies.py turns it on.
    compute_relation_diagnostics: bool = False
    # Input-feature preprocessing (D12 G0b diagnostic): "none" = raw HGB features (default,
    # unchanged behaviour); "row" = PyG NormalizeFeatures per node type before stacking (what
    # HetSheaf applies). Node classification only; never tuned (`reject_never_tuned_settings`).
    feature_normalization: str = "none"
    # Win-plan card D (author decision 2026-11-29): labels as an additional input. 0 (default) = off.
    # 1 / 2 = for every node-type meta-path of <= hops hops from the target type back to it, the
    # one-hot (multi-hot) TRAINING labels propagated by row-normalised adjacency, each node's own
    # label removed (diagonal of the path operator), concatenated to the target's raw features.
    # Val/test labels never enter. Node classification only.
    label_input_hops: int = 0
    # Label trick for the input above: each training epoch this fraction of the training targets
    # is the loss set (labels withheld from the input), the rest feed the input. Evaluation reads
    # all training labels.
    label_input_loss_fraction: float = 0.5
    # Win-plan card MPF: SeHGNN-style meta-path pre-propagated feature input. 0 (default) = off.
    # 1..3 = for every node-type meta-path of 1..hops hops from the target type, the end type's
    # input features (raw, or card D's fixed features on all-featureless graphs; types without
    # features are skipped) averaged along the path (row-normalised type adjacency, products along
    # the path), one block per meta-path, read by `model.metapath_feature_*`. Features only, no
    # labels. Node classification, full batch only. Optional cache dir ("" = no cache).
    metapath_feature_hops: int = 0
    metapath_feature_cache: str = ""

    # --- all tasks: fact layer (plan §9.1) ---
    # "tied": one oriented 1-cell per fact, rho from exact edge-set equality (the model).
    # "untied": every stored edge is its own 1-cell (ablation control; never tuned, see
    # `reject_never_tuned_settings`).
    fact_layer: str = "tied"
    # Path-cell builder (plan §9.2): "walk" (r walks per anchor and schema, merged weights,
    # the model), "dfs" (pre-D7 seeded DFS with a quota; untied only; `uniform_instance` was
    # removed by the legacy-removal card). Baseline bundles pin untied + dfs +
    # no resampling in src/baselines/bundles.py::_base_config (plan §9.5, option A).
    path_sampler: str = "walk"
    # Protocol (plan §9.2): training redraws the path cells every epoch (seed = seed +
    # epoch); validation and test always use the draw with seed `seed`.
    resample_paths: bool = True
    # Path source (Part H; spec v1.15 J1): "wisp" = schema-free walks from the stated target
    # measure (spec §3.2), the path source of every task (anchors: NC target type, LP both
    # endpoint types on the message graph, GC every node); "schemas" = the D8 walk sampler over the
    # literature presets (NC comparison row) or, for LP/GC, the baseline bundles' pinned DFS row.
    # "" (unset) resolves to wisp. `wisp_max_length` is the support l_max; `wisp_walks_per_anchor`
    # is r (precision): 0 (unset) resolves for NC to the calibrated table; LP and GC must set it.
    path_source: str = ""
    wisp_max_length: int = 4
    wisp_walks_per_anchor: int = 0
    # Training draws from 1/2 p + 1/2 q with q from the previous epoch's path mass ("adaptive",
    # Part H3) or q = p ("uniform"); the evaluation draw always uses p. Never tuned.
    wisp_proposal: str = "uniform"
    # Part I (I6): build epoch e+1's training draw in a worker thread while epoch e trains
    # (node-classification trainer, resample_paths only). Changes no result: the seed schedule
    # and the proposal inputs are those of the sequential path (bit-identity test).
    overlap_sampling: bool = True
    # Card 23 C4: K evaluation draws (full-batch NC trainer only). Draw 0 is the evaluation draw
    # (seed `seed`), draw k >= 1 has seed `seed + EVAL_DRAW_SEED_STRIDE * k`; validation and test
    # read the mean of the K forwards' probabilities. 1 (default) = the single evaluation draw.
    eval_draws: int = 1
    # Part MB (MB4): training mode ("" = the dataset's, `default_training_mode`), batch size B
    # (mini-batch only; tuned in MINIBATCH_BATCH_SIZES on H2GB NC), epoch = `epoch_targets`
    # training targets (0 = MINIBATCH_EPOCH_TARGETS), evaluation every `eval_period` epochs
    # (0 = `default_eval_period`). Mini-batch fields are refused in full batch.
    training_mode: str = ""
    batch_size: int = 0
    epoch_targets: int = 0
    eval_period: int = 0

    # --- link prediction ---
    target_relation: tuple[str, str, str] = ("", "", "")
    decoder_type: str = "dot"                    # "dot" | "distmult" (spec v1.22 W2)
    # HGB's runner re-draws its training negatives every epoch (spec v1.16 K3): the default.
    neg_sampling_mode: str = "resample_each_epoch"   # "resample_each_epoch" | "fixed"
    neg_sampling_ratio: int = 1
    # Positive links per optimizer step (spec v1.15 §6, J5: HGB's LP default 8,192; not tuned).
    # For H2S-NN one step is one solve on the whole message graph.
    link_batch_size: int = LP_POSITIVES_PER_STEP
    link_val_ratio: float = 0.09
    link_test_ratio: float = 0.10

    # --- graph classification ---
    # "hetsheaf_random" (the protocol, spec v1.15 §6) | legacy: "stratified_holdout" |
    # "precomputed_folds" | "stratified_kfold" | "repeated_kfold"
    split_protocol: str = "stratified_holdout"
    num_folds: int = 10
    fold_index: int = 0
    num_repetitions: int = 1
    repetition_index: int = 0
    split_seed: int = 42
    num_runs: int = 5
    run_index: int = 0
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    # Graphs per batch (spec v1.15 §6: batch size 1 as HetSheaf; not tuned).
    graph_batch_size: int = 1

    def __post_init__(self) -> None:
        """Value checks that need no task (review MINOR-7): direct construction cannot bypass
        them. The task-dependent resolution of path_source and r stays in `resolved()`."""
        if self.path_source not in ("",) + PATH_SOURCES:
            raise ValueError(
                f"data.path_source must be one of {PATH_SOURCES} (or unset), got {self.path_source!r}."
            )
        if self.wisp_max_length < 2:
            raise ValueError(f"data.wisp_max_length must be >= 2, got {self.wisp_max_length}.")
        if self.wisp_walks_per_anchor < 0:
            raise ValueError("data.wisp_walks_per_anchor must be >= 1, or 0 for the dataset's "
                             f"calibrated r; got {self.wisp_walks_per_anchor}.")
        if self.wisp_proposal not in WISP_PROPOSALS:
            raise ValueError(
                f"data.wisp_proposal must be one of {WISP_PROPOSALS}, got {self.wisp_proposal!r}."
            )
        if not isinstance(self.overlap_sampling, bool):
            raise ValueError(
                f"data.overlap_sampling must be a boolean, got {self.overlap_sampling!r}.")
        if isinstance(self.eval_draws, bool) or not isinstance(self.eval_draws, int) or self.eval_draws < 1:
            raise ValueError(f"data.eval_draws must be an integer >= 1, got {self.eval_draws!r}.")
        # path_source: schemas with r >= 1 is the fixed-literature-schema row (spec v1.19 §6; card
        # Part O O3): the tuned `full` configuration with only the path source changed, so its
        # tuned l_max is carried along (not read by the schema draw) and r is the row's walk
        # budget. With r = 0 it is the legacy schema row (old presets, `face_sample_k` quotas).
        if self.path_source == "schemas" and (
            (self.wisp_walks_per_anchor == 0 and self.wisp_max_length != 4)
            or self.wisp_proposal != "uniform"
        ):
            raise ValueError(
                "data.wisp_max_length and wisp_proposal configure path_source: wisp; under "
                "path_source: schemas the proposal must be uniform and, without r (the legacy "
                "schema row), l_max must stay unset (got "
                f"{self.wisp_max_length}, {self.wisp_walks_per_anchor}, {self.wisp_proposal!r})."
            )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DataConfig":
        _reject_removed_settings("data", raw)
        _reject_unknown_keys("data", raw, cls)
        config = cls(
            dataset_name=str(raw.get("dataset_name", "acm")).lower(),
            root=Path(raw.get("root", "data")),
            task_type=str(raw.get("task_type", "")),
            target_node_type=str(raw.get("target_node_type", "")),
            metapath_templates=tuple(
                MetaPathConfig.from_dict(item)
                for item in raw.get("metapath_templates", [])
            ),
            num_label_prop_steps=int(raw.get("num_label_prop_steps", 3)),
            acm_val_ratio=float(raw.get("acm_val_ratio", 0.2)),
            acm_split_seed=int(raw.get("acm_split_seed", 42)),
            face_sample_k=int(raw.get("face_sample_k", 50)),
            exclude_identity_metapaths=bool(
                raw.get("exclude_identity_metapaths", True)
            ),
            compute_relation_diagnostics=bool(
                raw.get("compute_relation_diagnostics", False)
            ),
            feature_normalization=str(raw.get("feature_normalization", "none")),
            label_input_hops=int(raw.get("label_input_hops", 0)),
            label_input_loss_fraction=float(raw.get("label_input_loss_fraction", 0.5)),
            metapath_feature_hops=int(raw.get("metapath_feature_hops", 0)),
            metapath_feature_cache=str(raw.get("metapath_feature_cache", "")),
            fact_layer=str(raw.get("fact_layer", "tied")),
            path_sampler=str(raw.get("path_sampler", "walk")),
            resample_paths=raw.get("resample_paths", True),
            path_source=str(raw.get("path_source", "")),
            wisp_max_length=int(raw.get("wisp_max_length", 4)),
            wisp_walks_per_anchor=int(raw.get("wisp_walks_per_anchor", 0)),
            wisp_proposal=str(raw.get("wisp_proposal", "uniform")),
            # Not cast with bool(): a string such as "false" must fail validation.
            overlap_sampling=raw.get("overlap_sampling", True),
            # Not cast with int(): 2.9 or `true` must fail validation.
            eval_draws=raw.get("eval_draws", 1),
            training_mode=str(raw.get("training_mode", "")),
            batch_size=int(raw.get("batch_size", 0)),
            epoch_targets=int(raw.get("epoch_targets", 0)),
            eval_period=int(raw.get("eval_period", 0)),
            target_relation=tuple(raw.get("target_relation", ("", "", ""))),
            decoder_type=str(raw.get("decoder_type", "dot")),
            neg_sampling_mode=str(raw.get("neg_sampling_mode", "resample_each_epoch")),
            neg_sampling_ratio=int(raw.get("neg_sampling_ratio", 1)),
            link_val_ratio=float(raw.get("link_val_ratio", 0.09)),
            link_test_ratio=float(raw.get("link_test_ratio", 0.10)),
            link_batch_size=int(raw.get("link_batch_size", LP_POSITIVES_PER_STEP)),
            split_protocol=str(raw.get("split_protocol", "stratified_holdout")),
            num_folds=int(raw.get("num_folds", 10)),
            fold_index=int(raw.get("fold_index", 0)),
            num_repetitions=int(raw.get("num_repetitions", 1)),
            repetition_index=int(raw.get("repetition_index", 0)),
            split_seed=int(raw.get("split_seed", 42)),
            num_runs=int(raw.get("num_runs", 5)),
            run_index=int(raw.get("run_index", 0)),
            train_ratio=float(raw.get("train_ratio", 0.8)),
            val_ratio=float(raw.get("val_ratio", 0.1)),
            test_ratio=float(raw.get("test_ratio", 0.1)),
            graph_batch_size=int(raw.get("graph_batch_size", 1)),
        )
        # The raw keys travel as an argument rather than a field: a dataset preset
        # may only fill in what the caller left unset, and persisting that on the
        # dataclass would put it in every saved config and in the W&B resume
        # fingerprint.
        return config.resolved(frozenset(raw))

    def resolved(self, explicit: frozenset[str] = frozenset()) -> "DataConfig":
        """Infer the task, validate, and fill unset fields from the dataset preset.

        ``explicit`` names the keys the caller supplied. Anything listed there keeps
        its value; only the rest may be filled from a preset. An empty set means
        'nothing was named', so the preset applies throughout -- the behaviour every
        caller had before graph classification acquired a preset that disagrees with
        the dataclass defaults.
        """
        dataset_name = self.dataset_name.lower()
        if self.face_sample_k <= 0:
            raise ValueError("data.face_sample_k must be positive.")
        if self.fact_layer not in {"tied", "untied"}:
            raise ValueError(
                f"data.fact_layer must be 'tied' or 'untied', got {self.fact_layer!r}."
            )
        _reject_removed_value("data", "path_sampler", self.path_sampler)
        if self.path_sampler not in {"walk", "dfs"}:
            raise ValueError(
                f"data.path_sampler must be 'walk' or 'dfs', got {self.path_sampler!r}."
            )
        if not isinstance(self.resample_paths, bool):
            raise ValueError(
                f"data.resample_paths must be a boolean, got {self.resample_paths!r}."
            )
        if self.resample_paths and self.path_sampler == "dfs":
            raise ValueError(
                "data.resample_paths needs a sampler with a draw seed (walk); path_sampler: "
                "dfs keeps its fixed seed."
            )
        if self.fact_layer == "tied" and self.path_sampler == "dfs":
            raise ValueError(
                "data.path_sampler: dfs walks stored out-edges only and cannot follow tied "
                "facts; use path_sampler: walk (or fact_layer: untied for the old behaviour)."
            )
        task_type = self.task_type or DATASET_TASK_TYPES.get(dataset_name, "")
        if not task_type:
            raise ValueError(
                f"Unknown dataset '{self.dataset_name}'; set data.task_type explicitly."
            )
        # Spec v1.15 J1: WISP is the path source of every task; unset path_source resolves to
        # wisp. Unset r resolves to the calibrated table for node classification only; link
        # prediction and graph classification have no table and must name r (it is tuned, J2).
        path_source = self.path_source or "wisp"
        if path_source not in PATH_SOURCES:
            raise ValueError(
                f"data.path_source must be one of {PATH_SOURCES}, got {self.path_source!r}."
            )
        walks = self.wisp_walks_per_anchor
        # LP/GC: r stays 0 (unset) here, so data-only uses (negatives, validation files) load;
        # building a WISP draw with r unset raises (`src/data/wisp_tasks.py`).
        if path_source == "wisp" and walks == 0 and task_type == "node_classification":
            table = WISP_WALKS_PER_ANCHOR.get(dataset_name, {})
            if self.wisp_max_length not in table:
                raise ValueError(
                    f"no calibrated data.wisp_walks_per_anchor for dataset {dataset_name!r} at "
                    f"wisp_max_length {self.wisp_max_length} (calibrated: {sorted(table)}); set r "
                    "explicitly (spec v1.6 E11).")
            walks = table[self.wisp_max_length]
        if self.wisp_max_length < 2:
            raise ValueError(f"data.wisp_max_length must be >= 2, got {self.wisp_max_length}.")
        if walks < (1 if path_source == "wisp" and task_type == "node_classification" else 0):
            raise ValueError(
                f"data.wisp_walks_per_anchor must be >= 1 under path_source: wisp (0 = the "
                f"dataset's calibrated r), got {walks} for dataset {self.dataset_name!r}."
            )
        if self.wisp_proposal not in WISP_PROPOSALS:
            raise ValueError(
                f"data.wisp_proposal must be one of {WISP_PROPOSALS}, got {self.wisp_proposal!r}."
            )
        if self.wisp_proposal == "adaptive" and (path_source != "wisp"
                                                 or not self.resample_paths):
            raise ValueError("data.wisp_proposal: adaptive changes the training draws of "
                             "path_source: wisp; it needs resample_paths: true.")
        if path_source == "schemas" and task_type != "node_classification" and (
                self.path_sampler != "dfs"):
            raise ValueError(
                "data.path_source: schemas for link prediction and graph classification exists "
                "only as the baseline bundles' pinned pre-D7 DFS row (path_sampler: dfs; their "
                "adapters never read path cells). The length-2 schema-free walks were replaced by "
                "WISP (spec v1.15 J1): use path_source: wisp.")
        if path_source == "schemas" and walks >= 1:  # the fixed-literature-schema row
            if task_type != "node_classification":
                raise ValueError("the fixed-literature-schema row (path_source: schemas with "
                                 "wisp_walks_per_anchor r >= 1) exists for node classification "
                                 "only (spec v1.19 §6).")
            listed = LITERATURE_METAPATHS.get(dataset_name, ())
            if not listed:
                raise ValueError(
                    f"no literature meta-path list for dataset {dataset_name!r}: the "
                    "fixed-literature-schema row exists on "
                    f"{sorted(LITERATURE_METAPATHS)} only (spec v1.19 §6).")
            if self.metapath_templates:
                raise ValueError(
                    "the fixed-literature-schema row draws the list LITERATURE_METAPATHS "
                    f"({LITERATURE_SCHEMA_SOURCE}); data.metapath_templates must stay unset.")
            if self.fact_layer != "tied" or self.path_sampler != "walk":
                raise ValueError("the fixed-literature-schema row is the main model with another "
                                 "path source: fact_layer tied, path_sampler walk.")
            literature_walk_split(walks, len(listed))  # raises when r < number of paths
        if path_source == "wisp":
            if self.fact_layer != "tied":
                raise ValueError("data.path_source: wisp needs fact_layer: tied (it walks facts in "
                                 "both directions); the untied and dfs rows name "
                                 "path_source: schemas.")
            if self.path_sampler != "walk":
                raise ValueError("data.path_sampler selects the schema sampler's variant; it must stay "
                                 "'walk' under path_source: wisp.")
        if self.label_input_hops not in (0, 1, 2):
            raise ValueError(f"data.label_input_hops must be 0, 1 or 2, got {self.label_input_hops}.")
        if self.label_input_hops and task_type != "node_classification":
            raise ValueError("data.label_input_hops is implemented for node classification only.")
        if self.feature_normalization not in FEATURE_NORMALIZATIONS:
            raise ValueError(
                f"data.feature_normalization must be one of {FEATURE_NORMALIZATIONS}, "
                f"got {self.feature_normalization!r}."
            )
        mode_default = default_training_mode(task_type, dataset_name)
        mode = self.training_mode or mode_default
        if mode not in TRAINING_MODES:
            raise ValueError(f"data.training_mode must be one of {TRAINING_MODES}, got {mode!r}.")
        if self.label_input_hops and mode != "full_batch":
            raise ValueError("data.label_input_hops is implemented for the full-batch trainer only.")
        if self.metapath_feature_hops not in (0, 1, 2, 3):
            raise ValueError(f"data.metapath_feature_hops must be 0, 1, 2 or 3, got {self.metapath_feature_hops}.")
        if self.metapath_feature_hops and (task_type != "node_classification" or mode != "full_batch"):
            raise ValueError("data.metapath_feature_hops is implemented for full-batch node classification only.")
        if not 0.0 < self.label_input_loss_fraction < 1.0:
            raise ValueError("data.label_input_loss_fraction must be in (0, 1), got "
                             f"{self.label_input_loss_fraction}.")
        if mode != mode_default and not (
                mode == "minibatch" and task_type == "node_classification"
                and dataset_name in MINIBATCH_ANALYSIS_DATASETS):
            raise ValueError(
                f"data.training_mode {mode!r} on {dataset_name!r}: the mode is fixed per dataset "
                f"({mode_default}; MB1); mini-batch elsewhere only as the analysis flag on "
                f"{MINIBATCH_ANALYSIS_DATASETS} (N4).")
        epoch_targets, eval_period = self.epoch_targets, self.eval_period
        if mode == "minibatch" and task_type == "node_classification":
            # Part MB-fix MF2 (author 2026-11-13): the ACM/DBLP analysis flag with B and the epoch
            # unset (0) means B = every training target and 1 epoch = one pass = one step; the
            # trainer resolves them from the graph (the training-target count is not known here).
            whole_pass = mode != mode_default and self.batch_size == 0
            if whole_pass:
                if epoch_targets:
                    raise ValueError("the analysis flag without data.batch_size trains on whole "
                                     "passes; data.epoch_targets needs an explicit batch_size.")
            else:
                if self.batch_size < 1:
                    raise ValueError("data.batch_size (B) is required in mini-batch training.")
                epoch_targets = epoch_targets or MINIBATCH_EPOCH_TARGETS
                if epoch_targets % self.batch_size:
                    raise ValueError(f"data.epoch_targets {epoch_targets} is not a multiple of "
                                     f"data.batch_size {self.batch_size}.")
            eval_period = eval_period or default_eval_period(dataset_name)
        elif self.batch_size or self.epoch_targets or self.eval_period:
            raise ValueError("data.batch_size, epoch_targets and eval_period belong to "
                             "mini-batch node classification only.")
        if (mode, epoch_targets, eval_period) != (self.training_mode, self.epoch_targets,
                                                  self.eval_period):
            return replace(self, training_mode=mode, epoch_targets=epoch_targets,
                           eval_period=eval_period).resolved(explicit)
        if not self.overlap_sampling and task_type != "node_classification":
            raise ValueError("data.overlap_sampling belongs to the node-classification trainer; "
                             "link prediction and graph classification do not read it.")
        if self.feature_normalization != "none" and task_type != "node_classification":
            raise ValueError("data.feature_normalization is implemented for node classification only.")

        if (path_source, walks) != (self.path_source, self.wisp_walks_per_anchor):
            return replace(self, path_source=path_source,
                           wisp_walks_per_anchor=walks).resolved(explicit)
        if task_type == "node_classification":
            if not 0.0 < self.acm_val_ratio < 1.0:
                raise ValueError("data.acm_val_ratio must be in (0, 1).")
            return self._resolved_node_classification(dataset_name, task_type)
        if task_type == "link_prediction":
            # Spec v1.22 W2 (M3a-fix F1): concat_mlp is removed; the decoder is dot or DistMult.
            if self.decoder_type == "concat_mlp":
                raise ValueError(REMOVED_DECODER_MESSAGE.format(where="data.decoder_type"))
            if self.decoder_type not in {"dot", "distmult"}:
                raise ValueError("Unsupported data.decoder_type.")
            if self.link_batch_size < 1:
                raise ValueError("data.link_batch_size must be >= 1.")
            if not (
                0.0 < self.link_val_ratio < 1.0
                and 0.0 < self.link_test_ratio < 1.0
                and self.link_val_ratio + self.link_test_ratio < 1.0
            ):
                raise ValueError(
                    "Link validation/test ratios must be positive and sum to less than 1."
                )
            return self._resolved_link_prediction(dataset_name, task_type, explicit)
        if task_type == "graph_classification":
            if self.graph_batch_size < 1:
                raise ValueError("data.graph_batch_size must be >= 1.")
            supported_split_protocols = {
                "hetsheaf_random",
                "stratified_holdout",
                "precomputed_folds",
                "stratified_kfold",
                "repeated_kfold",
            }
            if self.split_protocol not in supported_split_protocols:
                raise ValueError(
                    f"Unsupported data.split_protocol '{self.split_protocol}'."
                )
            if min(self.train_ratio, self.val_ratio, self.test_ratio) <= 0.0:
                raise ValueError("Graph train/validation/test ratios must be positive.")
            if abs(self.train_ratio + self.val_ratio + self.test_ratio - 1.0) > 1e-8:
                raise ValueError("Graph train/validation/test ratios must sum to 1.")
            if self.split_protocol not in ("stratified_holdout", "hetsheaf_random"):
                if self.num_folds < 2:
                    raise ValueError("data.num_folds must be at least 2 for K-fold protocols.")
                if not 0 <= self.fold_index < self.num_folds:
                    raise ValueError(
                        "data.fold_index must be in [0, data.num_folds) for K-fold protocols."
                    )
            if self.split_protocol == "repeated_kfold":
                if self.num_repetitions <= 0:
                    raise ValueError("data.num_repetitions must be positive.")
                if self.split_seed < 0:
                    raise ValueError("data.split_seed must be non-negative.")
                if not 0 <= self.repetition_index < self.num_repetitions:
                    raise ValueError(
                        "data.repetition_index must be in [0, data.num_repetitions)."
                    )
            return self._resolved_graph_classification(
                dataset_name, task_type, explicit
            )
        raise ValueError(f"Unsupported task_type '{task_type}'.")

    def _resolved_node_classification(self, dataset_name: str, task_type: str) -> "DataConfig":
        if dataset_name not in NODE_CLASSIFICATION_PRESETS:
            raise ValueError(f"Unsupported node-classification dataset '{self.dataset_name}'.")

        preset = NODE_CLASSIFICATION_PRESETS[dataset_name]
        target_node_type = self.target_node_type or preset["target_node_type"]
        # Part O (O3): the old preset lists fill only the legacy schema rows (path_source:
        # schemas without r: the baseline bundles' pinned DFS row and the schema tests). WISP
        # reads no list (spec R8) and the fixed-literature-schema row reads LITERATURE_METAPATHS,
        # so neither carries the presets in its resolved (and saved) configuration.
        legacy_schemas = self.path_source == "schemas" and self.wisp_walks_per_anchor == 0
        if self.metapath_templates or not legacy_schemas:
            templates = self.metapath_templates
        else:
            templates = preset["metapath_templates"]

        templates = tuple(
            MetaPathConfig(
                name=template.name,
                node_types=template.node_types,
                sample_per_anchor=(
                    self.face_sample_k
                    if template.sample_per_anchor is None
                    else template.sample_per_anchor
                ),
                hops=template.hops,
            )
            for template in templates
        )
        if self.fact_layer == "untied" and any(
            sign == "-" for template in templates for _, sign in (template.hops or ())
        ):
            raise ValueError(
                "explicit '-' hops need fact_layer: tied; untied walks stored directions only."
            )

        return replace(
            self,
            dataset_name=dataset_name,
            task_type=task_type,
            target_node_type=target_node_type,
            metapath_templates=templates,
        )

    def _resolved_link_prediction(
        self, dataset_name: str, task_type: str, explicit: frozenset[str] = frozenset()
    ) -> "DataConfig":
        preset = LINK_PREDICTION_PRESETS.get(dataset_name, {})
        target_relation = (
            self.target_relation
            if any(self.target_relation)
            else preset.get("target_relation", ("", "", ""))
        )
        if not any(target_relation):
            raise ValueError(
                f"No target_relation for link-prediction dataset '{self.dataset_name}'; "
                "set data.target_relation explicitly."
            )
        # An explicitly supplied key wins; the preset only fills gaps. Comparing against
        # the dataclass default instead -- as this did -- silently discards a config that
        # asks for the same number the default happens to hold, which is how a deliberate
        # `link_val_ratio: 0.09` would have been overwritten the moment a preset moved to
        # 0.10. Same rule the graph-classification resolver already uses.
        def _pick(key: str, current: Any, fallback: Any) -> Any:
            if key in explicit:
                return current
            return preset.get(key, fallback)

        neg_sampling_mode = _pick(
            "neg_sampling_mode", self.neg_sampling_mode, "resample_each_epoch"
        )
        link_val_ratio = _pick("link_val_ratio", self.link_val_ratio, 0.09)
        link_test_ratio = _pick("link_test_ratio", self.link_test_ratio, 0.10)
        return replace(
            self,
            dataset_name=dataset_name,
            task_type=task_type,
            target_relation=tuple(target_relation),
            neg_sampling_mode=neg_sampling_mode,
            link_val_ratio=link_val_ratio,
            link_test_ratio=link_test_ratio,
            metapath_templates=(),
        )

    def _resolved_graph_classification(
        self, dataset_name: str, task_type: str, explicit: frozenset[str]
    ) -> "DataConfig":
        preset = GRAPH_CLASSIFICATION_PRESETS.get(dataset_name, {})

        def resolve(key: str, current: object) -> object:
            # An explicitly named value always wins; the preset only fills gaps.
            # Without this a config asking for stratified_holdout -- the dataclass
            # default -- is indistinguishable from one that said nothing, and the
            # preset silently overrides a deliberate choice.
            if key in explicit:
                return current
            return preset.get(key, current)

        return replace(
            self,
            dataset_name=dataset_name,
            task_type=task_type,
            split_protocol=str(resolve("split_protocol", self.split_protocol)),
            num_runs=int(resolve("num_runs", self.num_runs)),
            split_seed=int(resolve("split_seed", self.split_seed)),
            metapath_templates=(),
        )
        num_folds = self.num_folds if self.num_folds != 10 else preset.get("num_folds", 10)
        num_repetitions = (
            self.num_repetitions
            if self.num_repetitions != 1
            else preset.get("num_repetitions", 1)
        )
        return replace(
            self,
            dataset_name=dataset_name,
            task_type=task_type,
            split_protocol=split_protocol,
            num_folds=num_folds,
            num_repetitions=num_repetitions,
            metapath_templates=(),
        )


@dataclass(slots=True)
class ModelConfig:
    """H2S-NN (plan §4): node diffusion with the vertex-2-cell sheaf Laplacian.

    The task heads (node, link, graph) are chosen by `data.task_type`; ablations live in
    `AblationConfig`.
    """

    d: int = 64
    d_r: int = 16
    encoder_dropout: float = 0.1
    # Card 23 C1: dropout on each featured type's raw input features, before its Linear
    # (`TypeSpecificNodeEncoder`); 0 (default) = off, no RNG drawn.
    input_dropout: float = 0.0
    # Win-plan card B (B3): the input layer of a graph whose every node type is featureless
    # (`in_channels == 0`, Freebase). "embedding" (default) = one nn.Embedding(N, d) at PyTorch's
    # N(0, 1) init, h0 = its rows (the path of fe25277). "hgb_linear" = HGB GCN's one-hot -> Linear:
    # per type, rows at Xavier-normal init (gain 1.414, fan_in n_t, fan_out d) plus a per-type bias at
    # nn.Linear's default init, h0 = row + bias of the node's type.
    featureless_input: str = "embedding"
    # Card B search knobs, all-featureless graphs only (off = bit-identical): a multiplier on the
    # init std of the per-node rows (hgb_linear / type_encoder), a LayerNorm on h0, and dropout on h0
    # (the live counterpart of encoder_dropout, which only TypeSpecificNodeEncoder reads).
    # "type_encoder" = the TypeSpecificNodeEncoder that featureless types of ACM/DBLP/IMDB get
    # (Embedding + LayerNorm + type embedding + GELU + encoder_dropout).
    featureless_init_scale: float = 1.0
    featureless_layernorm: bool = False
    featureless_dropout: float = 0.0
    # Win-plan card D: `featureless_input` "structural" (D3), "structural_metapath" (D4) and
    # "structural_metapath_label" (D5) replace the free rows by fixed features
    # (src/data/featureless_features.py), read by the ordinary TypeSpecificNodeEncoder. Meta-path hops
    # (D4/D5) and an optional cache dir for the computed features ("" = no cache).
    featureless_metapath_hops: int = 2
    featureless_feature_cache: str = ""
    # What D4/D5 propagate along meta-paths: "full" D3 vector, "compact" (type fractions + log
    # degree) or "mixed" (full on 1 hop, compact on 2 hops).
    featureless_metapath_base: str = "full"
    # Hidden width of the node->edge map MLPs (and of the free-map ablation's MLP).
    edge_mlp_hidden_dim: int = 128
    # Hidden width of the positional path encoder that feeds the path gate w_f.
    face_mlp_hidden_dim: int = 128
    classifier_hidden_dim: int = 128
    classifier_dropout: float = 0.1
    # Graph classification readout (spec v1.15 §6, J6): pooling before one Linear layer
    # ("mean" | "max" | "add" | "attention" = HetSheaf's AttentionPooling); tuned (M10).
    graph_pooling: str = "mean"
    orthogonal_map: str = "fasthpp"
    # Node->edge restriction maps: "factorized" = matrix-free TD-1 maps (spec 1.25 Z2),
    # F_src = c I, F_tgt = c R_r exp(U_r C_e U_r^T) (the dense family was removed by the legacy-removal
    # card, B4; the Householder instance maps by spec 1.25 Z2).
    map_family: str = "factorized"
    # TD-1 rank m: U_r in R^{d x m}, C_e in so(m). Fixed at 4, never tuned (spec 1.25 Z2, Z-18);
    # 2 <= m <= d accepted for unit tests.
    map_rank: int = MAP_RANK
    # Lower bound eps of the conformal scale c = softplus(.) + eps.
    map_scale_eps: float = 0.1
    # Activation checkpointing of the matrix-free map and Laplacian applications.
    checkpointing: bool = True
    # Part H (spec v1.3 §3.2c): "exp" = w_f = exp(g(xi_f)) with the bias b of g initialised to
    # log(path_weight_init) and no gamma (`sigmoid_gamma` removed by the legacy-removal card).
    path_weight: str = "exp"
    path_weight_init: float = 0.5
    # Spec 1.25 Z4: bounded cell weights, log w_f = L tanh(g(xi_f) / L) with L = path_log_weight_bound
    # (10, fixed, never tuned): the log-weight range is at most 2L = 20 < log_weight_range_stop.
    path_log_weight_bound: float = PATH_LOG_WEIGHT_BOUND
    # v3-B (spec v1.11 R13; card Part L): "anchored", Y* = argmin 1/2||x - h0||^2 + tau/2 Y^T L_hat Y
    # on the three-level energy (nodes, facts, cells), solved by PCG with an implicit backward. The
    # only value (the v2 `chebyshev` propagation was removed by the legacy-removal card); the key
    # stays so that v3-B configurations parse. Never tuned.
    propagation: str = "anchored"
    # v3-B arm under `propagation: anchored` (spec §6): full | covering_only (no node-cell term) |
    # hub_A (fact states eliminated, no fact-cell term) | closure_only (holonomy edges, no cells) |
    # no_path_cells (beta = 0) | instance_features (beta = 0 in the solve, cell features to the head)
    # | free_cell_maps (free R_{e,f}; Thm 3 control). Comparison rows; never tuned.
    arm: str = "full"
    # tau = exp(theta), theta initialised to log(tau_init); own optimizer group (D-B4). Fixed.
    tau_init: float = 1.0
    # PCG relative tolerance (spec §6: 1e-3 for the first `solver_warmup_epochs` epochs, then 1e-4;
    # a fixed schedule) and T_max (a stop condition: the solve raises when it is reached). Fixed,
    # never tuned (card §3).
    solver_tolerance: float = 1e-4
    solver_warmup_tolerance: float = 1e-3
    solver_warmup_epochs: int = 10
    solver_max_iterations: int = 100
    # Stop conditions (spec v1.15 §3, §6; J10): tau > tau_stop and a log-weight range of g above
    # log_weight_range_stop raise (StopConditionError), as T_max does. Fixed, never tuned.
    tau_stop: float = 50.0
    log_weight_range_stop: float = 30.0
    # Win-plan card F (capacity; all off by default = bit-identical to fe25277):
    # F2 `sheaf_channels` k: k independent stalk blocks of width d / k, each with its own TD-1 maps
    # (block-diagonal maps), solved as k decoupled anchored systems with the shared tau and cell
    # weights; x* is their concatenation. 1 = the current model (one block).
    sheaf_channels: int = 1
    # F3 `classifier_layers`: Linear layers of the NC head (2 = Linear-GELU-Dropout-Linear, current).
    classifier_layers: int = 2
    # F4 `encoder_layers`: 2 adds a shared Linear(d, d)-LayerNorm-GELU after the per-type input layer,
    # before the encoder dropout (1 = current).
    encoder_layers: int = 1
    # Win-plan card MPF (read only when data.metapath_feature_hops > 0): each meta-path block gets
    # its own Linear(w, d) (after `metapath_feature_input_dropout` on the block), the blocks are fused
    # ("mean", or "attention" = SeHGNN's semantic transformer over the blocks, residual gamma at 0,
    # then the mean), then LayerNorm-GELU-Dropout(`metapath_feature_dropout`); the result is added to
    # the target nodes' h0 and, with `metapath_feature_to_classifier`, also concatenated to the
    # classifier input. WISP and the sheaf diffusion are unchanged.
    metapath_feature_fusion: str = "mean"
    metapath_feature_to_classifier: bool = False
    metapath_feature_dropout: float = 0.5
    metapath_feature_input_dropout: float = 0.0

    def __post_init__(self) -> None:
        for name, lower in (("sheaf_channels", 1), ("classifier_layers", 2), ("encoder_layers", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < lower:
                raise ValueError(f"model.{name} must be an integer >= {lower}, got {value!r}.")
        if self.metapath_feature_fusion not in ("mean", "attention"):
            raise ValueError("model.metapath_feature_fusion must be 'mean' or 'attention', got "
                             f"{self.metapath_feature_fusion!r}.")
        for name in ("metapath_feature_dropout", "metapath_feature_input_dropout"):
            if not 0.0 <= getattr(self, name) < 1.0:
                raise ValueError(f"model.{name} must be in [0, 1), got {getattr(self, name)}.")
        if self.encoder_layers > 2:
            raise ValueError(f"model.encoder_layers must be 1 or 2, got {self.encoder_layers}.")
        if self.d % self.sheaf_channels:
            raise ValueError(f"model.sheaf_channels={self.sheaf_channels} must divide d={self.d}.")
        if self.sheaf_channels > 1 and not 2 <= self.map_rank <= self.d // self.sheaf_channels:
            raise ValueError(f"model.map_rank must be <= d / sheaf_channels, got {self.map_rank}.")
        if self.graph_pooling not in GRAPH_POOLINGS:
            raise ValueError(
                f"model.graph_pooling must be one of {GRAPH_POOLINGS}, got {self.graph_pooling!r}.")
        for key in ("propagation", "path_weight", "map_family"):
            _reject_removed_value("model", key, getattr(self, key))
        if self.propagation not in PROPAGATIONS:
            raise ValueError(
                f"model.propagation must be one of {PROPAGATIONS}, got {self.propagation!r}."
            )
        if self.arm not in V3B_ARMS:
            raise ValueError(f"model.arm must be one of {V3B_ARMS}, got {self.arm!r}.")
        if not self.tau_init > 0.0:
            raise ValueError(f"model.tau_init must be positive, got {self.tau_init}.")
        for name in ("tau_stop", "log_weight_range_stop"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"model.{name} must be positive, got {getattr(self, name)}.")
        for name in ("solver_tolerance", "solver_warmup_tolerance"):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"model.{name} must be in (0, 1), got {value}.")
        for name, lower in (("solver_warmup_epochs", 0), ("solver_max_iterations", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < lower:
                raise ValueError(f"model.{name} must be an integer >= {lower}, got {value!r}.")
        if self.path_weight not in PATH_WEIGHTS:
            raise ValueError(
                f"model.path_weight must be one of {PATH_WEIGHTS}, got {self.path_weight!r}."
            )
        if not self.path_log_weight_bound > 0.0:
            raise ValueError(f"model.path_log_weight_bound must be positive, got "
                             f"{self.path_log_weight_bound}.")
        if not self.path_weight_init > 0.0:
            raise ValueError(
                f"model.path_weight_init must be positive, got {self.path_weight_init}."
            )
        if self.orthogonal_map != "fasthpp":
            raise ValueError(
                f"Unsupported model.orthogonal_map '{self.orthogonal_map}'. "
                "Only 'fasthpp' is implemented."
            )
        if self.map_family != "factorized":
            raise ValueError(
                f"Unsupported model.map_family '{self.map_family}'. Supported value: factorized."
            )
        if isinstance(self.map_rank, bool) or not isinstance(self.map_rank, int):
            raise ValueError(f"model.map_rank must be an integer, got {self.map_rank!r}.")
        if not 2 <= self.map_rank <= self.d:
            raise ValueError(f"model.map_rank must be in [2, d={self.d}], got {self.map_rank}.")
        if not self.map_scale_eps > 0.0:
            raise ValueError(f"model.map_scale_eps must be positive, got {self.map_scale_eps}.")
        if not isinstance(self.checkpointing, bool):
            raise ValueError(f"model.checkpointing must be a boolean, got {self.checkpointing!r}.")
        if not 0.0 <= self.input_dropout < 1.0:
            raise ValueError(f"model.input_dropout must be in [0, 1), got {self.input_dropout}.")
        if self.featureless_input not in ("embedding", "hgb_linear", "type_encoder", "structural",
                                          "structural_metapath", "structural_metapath_label"):
            raise ValueError("model.featureless_input must be 'embedding', 'hgb_linear', 'type_encoder', "
                             "'structural', 'structural_metapath' or 'structural_metapath_label', got "
                             f"{self.featureless_input!r}.")
        if self.featureless_metapath_base not in ("full", "compact", "mixed"):
            raise ValueError("model.featureless_metapath_base must be 'full', 'compact' or 'mixed', got "
                             f"{self.featureless_metapath_base!r}.")
        if self.featureless_metapath_hops not in (1, 2):
            raise ValueError(f"model.featureless_metapath_hops must be 1 or 2, got {self.featureless_metapath_hops}.")
        if not self.featureless_init_scale > 0.0:
            raise ValueError(f"model.featureless_init_scale must be positive, got {self.featureless_init_scale}.")
        if not 0.0 <= self.featureless_dropout < 1.0:
            raise ValueError(f"model.featureless_dropout must be in [0, 1), got {self.featureless_dropout}.")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelConfig":
        _reject_removed_settings("model", raw)
        _reject_unknown_keys("model", raw, cls)
        path_weight = str(raw.get("path_weight", "exp"))
        return cls(
            d=int(raw.get("d", 64)),
            d_r=int(raw.get("d_r", 16)),
            encoder_dropout=float(raw.get("encoder_dropout", 0.1)),
            input_dropout=float(raw.get("input_dropout", 0.0)),
            featureless_input=str(raw.get("featureless_input", "embedding")),
            featureless_init_scale=float(raw.get("featureless_init_scale", 1.0)),
            featureless_layernorm=bool(raw.get("featureless_layernorm", False)),
            featureless_dropout=float(raw.get("featureless_dropout", 0.0)),
            featureless_metapath_hops=int(raw.get("featureless_metapath_hops", 2)),
            featureless_feature_cache=str(raw.get("featureless_feature_cache", "")),
            featureless_metapath_base=str(raw.get("featureless_metapath_base", "full")),
            edge_mlp_hidden_dim=int(raw.get("edge_mlp_hidden_dim", 128)),
            face_mlp_hidden_dim=int(raw.get("face_mlp_hidden_dim", 128)),
            classifier_hidden_dim=int(raw.get("classifier_hidden_dim", 128)),
            classifier_dropout=float(raw.get("classifier_dropout", 0.1)),
            graph_pooling=str(raw.get("graph_pooling", "mean")),
            orthogonal_map=str(raw.get("orthogonal_map", "fasthpp")),
            map_family=str(raw.get("map_family", "factorized")),
            # Not cast with int(): 2.9 or `true` must fail validation, not become 2 or 1.
            map_rank=raw.get("map_rank", MAP_RANK),
            map_scale_eps=float(raw.get("map_scale_eps", 0.1)),
            # Not cast with bool(): a string such as "false" must fail validation.
            checkpointing=raw.get("checkpointing", True),
            path_weight=path_weight,
            path_weight_init=float(raw.get("path_weight_init", 0.5)),
            path_log_weight_bound=float(raw.get("path_log_weight_bound", PATH_LOG_WEIGHT_BOUND)),
            propagation=str(raw.get("propagation", "anchored")),
            arm=str(raw.get("arm", "full")),
            tau_init=float(raw.get("tau_init", 1.0)),
            solver_tolerance=float(raw.get("solver_tolerance", 1e-4)),
            solver_warmup_tolerance=float(raw.get("solver_warmup_tolerance", 1e-3)),
            # Not cast with int(): 2.9 or `true` must fail validation.
            solver_warmup_epochs=raw.get("solver_warmup_epochs", 10),
            solver_max_iterations=raw.get("solver_max_iterations", 100),
            tau_stop=float(raw.get("tau_stop", 50.0)),
            log_weight_range_stop=float(raw.get("log_weight_range_stop", 30.0)),
            # Not cast with int() (win-plan card F): 2.5 must fail validation.
            sheaf_channels=raw.get("sheaf_channels", 1),
            classifier_layers=raw.get("classifier_layers", 2),
            encoder_layers=raw.get("encoder_layers", 1),
            metapath_feature_fusion=str(raw.get("metapath_feature_fusion", "mean")),
            metapath_feature_to_classifier=bool(raw.get("metapath_feature_to_classifier", False)),
            metapath_feature_dropout=float(raw.get("metapath_feature_dropout", 0.5)),
            metapath_feature_input_dropout=float(raw.get("metapath_feature_input_dropout", 0.0)),
        )


@dataclass(slots=True)
class AblationConfig:
    """Switches of the v3-B model that are not arms (spec §6), all off by default (the full model).

    The v2 path switches (`no_path_cells`, `free_path_maps`, `endpoint_edges`, `holonomy_edges`,
    `per_side_scale`) and the sheaf-free `identity_maps` were removed by the legacy-removal card (B1);
    the v3-B arms (`model.arm`) are their counterparts. Naming one raises.
    """

    # Part H, the C2 weight ladder (spec v1.3 §5): the inputs of g. "full" = all nodes' geometry
    # and the actions; "endpoints" = v_0, v_L and the actions (hidden width matched to full's
    # parameter count within 5 %); "schema" = the actions only; "uniform" = no input (w_f = exp(b):
    # the former `uniform_path_gate`). Same cells, same transports. Never tuned.
    path_weight_input: str = "full"
    # Read out from h0 only (sanity control: is diffusion used at all?; D12 G0b diagnostic).
    h0_only_readout: bool = False
    # Every relation treated as one with rho(r) = r (spec 1.25 Z-13): no frame, antisymmetric C_e and
    # a symmetrized c_e for EVERY relation (shared roles everywhere; the analogue of DSNN's q = 0).
    direction_blind_maps: bool = False
    # Spec 1.25 Z3 (C18): the head reads [x*, h0] (the 1.24 readout, same widths) instead of x* alone.
    # An arm of configuration (a); refused in a main-table tuning base config; never tuned.
    ego_head: bool = False
    # v3-B has no listen / broadcast gates (spec v1.11 D-B1): `symmetric` is the only value (the
    # D10/D11 modes `cooperative`, `listen_only`, `pair_attention` were removed, legacy-removal B2).
    # Never tuned.
    coupling: str = "symmetric"
    # Spec 1.23 X-11: fact maps learned (false, the model) or identity (true; arm maps = I: S2 with model.arm
    # full, S0 with no_path_cells). Never tuned.
    fact_maps_identity: bool = False

    def __post_init__(self) -> None:
        for name in type(self).__dataclass_fields__:
            if name not in ("coupling", "path_weight_input") and not isinstance(
                    getattr(self, name), bool):
                raise ValueError(f"ablation.{name} must be a boolean, got {getattr(self, name)!r}.")
        if self.fact_maps_identity and (self.h0_only_readout or self.direction_blind_maps):
            raise ValueError("ablation.fact_maps_identity is one change from full / no_path_cells; it "
                             "cannot be combined with h0_only_readout or direction_blind_maps.")
        if self.ego_head and self.h0_only_readout:
            raise ValueError("ablation.ego_head (head reads [x*, h0]) and ablation.h0_only_readout (head "
                             "reads h0 only) are two different readout arms; they cannot be combined.")
        _reject_removed_value("ablation", "coupling", self.coupling)
        if self.coupling not in COUPLING_MODES:
            raise ValueError(
                f"ablation.coupling must be one of {COUPLING_MODES}, got {self.coupling!r}."
            )
        if self.path_weight_input not in PATH_WEIGHT_INPUTS:
            raise ValueError(
                f"ablation.path_weight_input must be one of {PATH_WEIGHT_INPUTS}, got "
                f"{self.path_weight_input!r}."
            )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AblationConfig":
        _reject_removed_settings("ablation", raw)
        _reject_unknown_keys("ablation", raw, cls)
        defaults = cls()
        # Not cast with bool(): a string such as "false" must fail validation.
        return cls(**{name: raw.get(name, getattr(defaults, name))
                      for name in cls.__dataclass_fields__})


@dataclass(slots=True)
class OptimConfig:
    name: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    # Spec v1.15 §6 (J4): no learning-rate scheduler and no gradient clipping for any method.
    # `grad_clip <= 0` means no clipping.
    scheduler: str = "none"
    grad_clip: float = 0.0
    # Learning rate of the scalars theta_tau and the bias b of g (`H2SNN.scalar_parameters`),
    # as a multiple of `lr` (own parameter group, no weight decay). Full-batch training takes one optimizer step
    # per epoch, so at the base rate these scalars barely move (plan §4.7).
    scalar_lr_scale: float = 10.0
    # Card 23 C5 (full-batch NC trainer only): EMA of every parameter after each optimizer step,
    # theta_ema <- beta theta_ema + (1 - beta) theta; evaluation, selection and the best checkpoint
    # use theta_ema. 0 (default) = off.
    ema_decay: float = 0.0

    def __post_init__(self) -> None:
        if not self.scalar_lr_scale > 0.0:
            raise ValueError(
                f"optim.scalar_lr_scale must be positive, got {self.scalar_lr_scale}."
            )
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(f"optim.ema_decay must be in [0, 1), got {self.ema_decay}.")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "OptimConfig":
        _reject_unknown_keys("optim", raw, cls)
        return cls(
            name=str(raw.get("name", "adamw")),
            lr=float(raw.get("lr", 1e-3)),
            weight_decay=float(raw.get("weight_decay", 1e-4)),
            scheduler=str(raw.get("scheduler", "none")),
            grad_clip=float(raw.get("grad_clip", 0.0)),
            scalar_lr_scale=float(raw.get("scalar_lr_scale", 10.0)),
            ema_decay=float(raw.get("ema_decay", 0.0)),
        )


@dataclass(slots=True)
class EvaluationConfig:
    """Evaluation-only switches (spec 1.25 Z2; pre-registration §4.3 N2c). `type_only_maps`: evaluate
    with `C_e = 0` (the relation frames alone) on a trained checkpoint; set only by evaluation and
    analysis scripts: a training forward raises (`H2SNN`) and the tuner refuses it.
    `knockout_nodes` (card 5 U2, ablation plan v2 F3): global node ids; in an evaluation forward every
    cell through one of them gets beta_f = 0 (empty = off); refused the same two ways."""

    type_only_maps: bool = False
    knockout_nodes: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.type_only_maps, bool):
            raise ValueError(f"evaluation.type_only_maps must be a boolean, got {self.type_only_maps!r}.")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in self.knockout_nodes):
            raise ValueError("evaluation.knockout_nodes must be non-negative integer node ids, got "
                             f"{self.knockout_nodes!r}.")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EvaluationConfig":
        _reject_unknown_keys("evaluation", raw, cls)
        return cls(type_only_maps=raw.get("type_only_maps", False),
                   knockout_nodes=tuple(raw.get("knockout_nodes", ()) or ()))


@dataclass(slots=True)
class TuningConfig:
    """Card 4 K6 (b), spec 1.23 X-6a: `arm` names one of the five arms tuned on their own
    (`ARM_TUNING_KEYS`); empty (default) = the main table, where every arm key is refused in a tuning
    base config (`reject_never_tuned_settings`). Read only by that validation."""

    arm: str = ""

    def __post_init__(self) -> None:
        if self.arm and self.arm not in ARM_TUNING_KEYS:
            raise ValueError(f"tuning.arm must be one of {tuple(ARM_TUNING_KEYS)}, got {self.arm!r}.")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TuningConfig":
        _reject_unknown_keys("tuning", raw, cls)
        return cls(arm=str(raw.get("arm", "")))


@dataclass(slots=True)
class TrainConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    epochs: int = 200
    seed: int = 42
    device: str = "cuda"
    exp_name: str = "h2snn"
    output_dir: Path = Path("experiments")
    log_every: int = 10
    checkpoint_metric: str = "acc"
    checkpoint_mode: str = "max"
    early_stopping_patience: int = 100
    # Card 23 C6 (full-batch NC trainer only): epoch e is scored by the mean of the checkpoint
    # metric over epochs max(0, e - w + 1)..e; 1 (default) = the epoch's own value.
    checkpoint_smoothing: int = 1
    use_wandb: bool = False
    wandb_project: str = "h2snn"
    wandb_entity: str = ""
    wandb_mode: str = "online"
    wandb_group: str = ""
    wandb_tags: tuple[str, ...] = field(default_factory=tuple)
    wandb_log_artifacts: bool = False

    def __post_init__(self) -> None:
        if self.tuning.arm:
            section, key, value = ARM_TUNING_KEYS[self.tuning.arm]
            current = str(getattr(getattr(self, section), key))
            if current != value:
                raise ValueError(f"tuning.arm: {self.tuning.arm} needs {section}.{key}: {value}, "
                                 f"got {current!r}.")
        if (isinstance(self.checkpoint_smoothing, bool) or not isinstance(self.checkpoint_smoothing, int)
                or self.checkpoint_smoothing < 1):
            raise ValueError(
                f"checkpoint_smoothing must be an integer >= 1, got {self.checkpoint_smoothing!r}.")
        if self.ablation.fact_maps_identity and self.model.arm not in IDENTITY_MAP_ARMS:
            raise ValueError(
                f"ablation.fact_maps_identity is defined for model.arm in {IDENTITY_MAP_ARMS} (S2, S0; "
                f"spec 1.23), got {self.model.arm!r}.")

    @property
    def exp_dir(self) -> Path:
        return self.output_dir / self.exp_name

    @property
    def task_type(self) -> str:
        return self.data.task_type

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TrainConfig":
        _reject_unknown_keys("top-level config", raw, cls)
        data = DataConfig.from_dict(raw.get("data", {}))
        # Spec v1.15 §6 (J4, M9): unset epochs, patience and selection metric come from the
        # task's source protocol; an explicit value is kept (smoke runs, tests).
        budget = protocol_budget(data.task_type, data.dataset_name)
        default_patience = budget.patience if budget.patience is not None else budget.epochs
        default_epochs = budget.epochs
        config = cls(
            data=data,
            model=ModelConfig.from_dict(raw.get("model", {})),
            ablation=AblationConfig.from_dict(raw.get("ablation", {})),
            optim=OptimConfig.from_dict(raw.get("optim", {})),
            tuning=TuningConfig.from_dict(raw.get("tuning", {}) or {}),
            evaluation=EvaluationConfig.from_dict(raw.get("evaluation", {}) or {}),
            epochs=int(raw.get("epochs", default_epochs)),
            seed=int(raw.get("seed", 42)),
            device=str(raw.get("device", "cuda")),
            exp_name=str(raw.get("exp_name", "h2snn")),
            output_dir=Path(raw.get("output_dir", "experiments")),
            log_every=int(raw.get("log_every", 10)),
            # GC selects configurations by validation Macro-F1 (its best.pt artifact too); its
            # early stopping on validation loss is the trainer's (M5).
            checkpoint_metric=str(raw.get("checkpoint_metric", budget.monitor
                                          if budget.monitor != "loss" else "macro_f1")),
            checkpoint_mode=str(raw.get("checkpoint_mode", "max")),
            early_stopping_patience=int(raw.get(
                "early_stopping_patience",
                default_patience if "epochs" not in raw or budget.patience is not None
                else int(raw["epochs"]))),
            # Not cast with int(): 2.9 or `true` must fail validation.
            checkpoint_smoothing=raw.get("checkpoint_smoothing", 1),
            use_wandb=bool(raw.get("use_wandb", False)),
            wandb_project=str(raw.get("wandb_project", "h2snn")),
            wandb_entity=str(raw.get("wandb_entity", "")),
            wandb_mode=str(raw.get("wandb_mode", "online")),
            wandb_group=str(raw.get("wandb_group", "")),
            wandb_tags=tuple(str(item) for item in raw.get("wandb_tags", [])),
            wandb_log_artifacts=bool(raw.get("wandb_log_artifacts", False)),
        )
        if config.early_stopping_patience <= 0:
            raise ValueError(
                "early_stopping_patience must be positive, "
                f"got {config.early_stopping_patience}."
            )
        return config


# ----------------------------------------------------------------- card 23 regularisation pack
#: Card 23 C4: evaluation draw k >= 1 has seed `seed + EVAL_DRAW_SEED_STRIDE * k`, so it never meets a
#: training draw's seed `seed + epoch`; draw 0 is the evaluation draw (seed `seed`).
EVAL_DRAW_SEED_STRIDE: int = 1_000_003
#: Card 23: every key of the regularisation pack with its off value (each off = bit-identical to b0f13fb).
#: C1 (`model.input_dropout`) acts in every trainer through the model; C4-C6 belong to the full-batch NC
#: trainer (`src/trainers/trainer.py`) and every other trainer refuses them (`reject_full_batch_nc_options`).
REGULARISATION_PACK_KEYS: tuple[tuple[tuple[str, ...], Any], ...] = (
    (("model", "input_dropout"), 0.0),
    (("data", "eval_draws"), 1),
    (("optim", "ema_decay"), 0.0),
    (("checkpoint_smoothing",), 1),
)
#: Win-plan card F capacity options with their off values: stripped from fingerprints like the pack.
CAPACITY_KEYS: tuple[tuple[tuple[str, ...], Any], ...] = (
    (("model", "sheaf_channels"), 1),
    (("model", "classifier_layers"), 2),
    (("model", "encoder_layers"), 1),
    (("data", "metapath_feature_hops"), 0),  # win-plan card MPF
    (("data", "metapath_feature_cache"), ""),
    (("model", "metapath_feature_fusion"), "mean"),
    (("model", "metapath_feature_to_classifier"), False),
    (("model", "metapath_feature_dropout"), 0.5),
    (("model", "metapath_feature_input_dropout"), 0.0),
)
FULL_BATCH_NC_ONLY_KEYS: tuple[tuple[tuple[str, ...], Any], ...] = REGULARISATION_PACK_KEYS[1:]


def pack_setting(cfg: Any, path: tuple[str, ...]) -> Any:
    """The value of the card-23 key `path` in `cfg`; its off value when `cfg` does not carry it (a
    stand-in configuration of a unit test)."""
    off = dict(REGULARISATION_PACK_KEYS)[path]
    value = cfg
    for name in path:
        value = getattr(value, name, None)
        if value is None:
            return off
    return value


def regularisation_pack_keys_set(cfg: "TrainConfig") -> tuple[str, ...]:
    """The card-23 keys `cfg` sets to a value other than off (dotted names); empty = the pack is off."""
    return tuple(".".join(path) for path, off in REGULARISATION_PACK_KEYS if pack_setting(cfg, path) != off)


def reject_full_batch_nc_options(cfg: "TrainConfig", trainer: str) -> None:
    """Card 23: C4-C6 (`data.eval_draws`, `optim.ema_decay`, `checkpoint_smoothing`) exist in the full-batch
    NC trainer only; `trainer` (any other) raises if one of them is set to a value other than off."""
    on = [".".join(path) for path, off in FULL_BATCH_NC_ONLY_KEYS if pack_setting(cfg, path) != off]
    if on:
        offs = ", ".join(".".join(path) + f": {off}" for path, off in FULL_BATCH_NC_ONLY_KEYS)
        raise ValueError(f"{', '.join(on)} (card 23 C4-C6) belong to the full-batch node-classification "
                         f"trainer only; {trainer} refuses them (leave them at {offs}).")


def without_default_pack_keys(payload: Mapping[str, Any]) -> dict[str, Any]:
    """A resolved configuration dict (`dataclass_to_dict`) without the card-23 keys that are at their off
    values: the view the tuning fingerprints hash, so a configuration without the pack keeps its
    `b0f13fb` fingerprint (existing sweeps resume unchanged). A key set to another value stays."""
    out = dict(payload)
    for path, off in REGULARISATION_PACK_KEYS + CAPACITY_KEYS:
        *sections, key = path
        parent: Any = out
        for name in sections:
            child = parent.get(name)
            if not isinstance(child, Mapping):
                parent = None
                break
            child = dict(child)  # copied: the caller's payload is not changed
            parent[name] = child
            parent = child
        if parent is not None and key in parent and parent[key] == off and not isinstance(parent[key], bool):
            del parent[key]
    return out


# ----------------------------------------------------------------- fixed-literature-schema row
# The row's run-name suffix (D-O6): its run directory never equals the `full` run's.
LITERATURE_ROW_SUFFIX: str = "__literature_row"


def is_literature_row(data: DataConfig) -> bool:
    """A resolved configuration of the fixed-literature-schema row (spec v1.19 §6): node
    classification, path_source: schemas, r >= 1 (the legacy schema rows have r = 0)."""
    return (data.task_type == "node_classification" and data.path_source == "schemas"
            and data.wisp_walks_per_anchor >= 1)


def _flatten(payload: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(payload, dict):
        out: dict[str, Any] = {}
        for key, value in payload.items():
            out.update(_flatten(value, f"{prefix}{key}."))
        return out
    return {prefix[:-1]: payload}


def fixed_literature_schema_config(full: TrainConfig) -> TrainConfig:
    """The fixed-literature-schema row of a tuned `full` configuration (spec v1.19 §6; card Part
    O O3): the same configuration with one change, `data.path_source: schemas`; the row then draws
    the dataset's `LITERATURE_METAPATHS` with the tuned r split evenly (`literature_walk_split`).
    Built through the saved-configuration round trip (`dataclass_to_dict` -> `from_dict`), the
    path a server run takes. Raises unless `full` is a resolved v3-B anchored `full` WISP node-
    classification configuration of a dataset with a list, and if any setting other than the path
    source and the run name differs between the two configurations. The row gets its own run name,
    `<exp_name>__literature_row` (D-O6, spec v1.20 U1), so it never writes into the `full` run's
    directory; `output_dir` is unchanged."""
    from src.utils.misc import dataclass_to_dict  # lazy: misc imports torch, config does not

    data = full.data
    if data.task_type != "node_classification" or data.path_source != "wisp":
        raise ValueError("the fixed-literature-schema row is built from a resolved WISP node-"
                         f"classification configuration (got {data.task_type!r}, "
                         f"{data.path_source!r}).")
    if full.model.propagation != "anchored" or full.model.arm != "full":
        raise ValueError("the fixed-literature-schema row is built from the v3-B main model "
                         f"(propagation anchored, arm full), got {full.model.propagation!r}, "
                         f"{full.model.arm!r}.")
    if data.dataset_name not in LITERATURE_METAPATHS:
        raise ValueError(f"no literature list for {data.dataset_name!r} "
                         f"(the row exists on {sorted(LITERATURE_METAPATHS)} only).")
    before = dataclass_to_dict(full)
    payload = dataclass_to_dict(full)
    payload["data"]["path_source"] = "schemas"
    payload["exp_name"] = f"{full.exp_name}{LITERATURE_ROW_SUFFIX}"
    row = TrainConfig.from_dict(payload)
    old, new = _flatten(before), _flatten(dataclass_to_dict(row))
    changed = sorted(key for key in set(old) | set(new) if old.get(key) != new.get(key))
    if changed != ["data.path_source", "exp_name"]:
        raise ValueError("the fixed-literature-schema row may differ from its full configuration "
                         f"in data.path_source and exp_name only; differing settings: {changed}.")
    return row
