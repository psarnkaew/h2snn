from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from src.configs.config import LITERATURE_METAPATHS, TrainConfig, is_literature_row
from src.data.data_layout import nc_root
from src.data.fact_layer import FactLayer, apply_fact_layer, build_fact_layer
from src.data.literature_paths import build_literature_path_groups
from src.data.path_sampler import build_schema_path_groups
from src.data.wisp_sampler import build_wisp_path_groups
from src.data.schemas import resolve_schemas
from src.data.hetero_flatten import flatten_edges, stack_node_features
from src.data.preprocessing import (
    compute_relation_diagnostics,
    deterministic_validation_split,
    enumerate_metapath_faces,
)
from src.data.featureless_features import FEATURELESS_FEATURE_MODES, build_featureless_features
from src.data.structures import FaceGroup, PreparedH2SData

if TYPE_CHECKING:
    from torch_geometric.data import HeteroData


def _load_hetero_data(config: TrainConfig) -> "HeteroData":
    dataset_name = config.data.dataset_name.lower()
    root = nc_root(Path(config.data.root))

    if dataset_name == "acm":
        from src.data.offline import offline_hgb_dataset  # never downloads (card baselines-h2gb C7)

        dataset = offline_hgb_dataset(root, "ACM")
        return dataset[0]
    if dataset_name == "dblp":
        from src.data.offline import offline_hgb_dataset  # never downloads (card baselines-h2gb C7)

        dataset = offline_hgb_dataset(root, "DBLP")
        return dataset[0]
    if dataset_name == "imdb":
        from src.data.offline import offline_hgb_dataset  # never downloads (card baselines-h2gb C7)

        dataset = offline_hgb_dataset(root, "IMDB")
        return dataset[0]
    if dataset_name == "freebase":
        # Part P P3: HGB Freebase (target book; no node features: every type gets the encoder's
        # learned per-node vectors; unlabelled books carry y = -1 and no mask, as PyG reads it).
        from src.data.offline import offline_hgb_dataset  # never downloads (card baselines-h2gb C7)

        dataset = offline_hgb_dataset(root, "Freebase")
        return dataset[0]
    from src.data.h2gb_nc import ALL_H2GB_NC_SPECS, load_h2gb_nc

    if dataset_name in ALL_H2GB_NC_SPECS:
        # Part M3b B2: H2GB's own loader on its processed files (offline; transform and split as H2GB).
        # PDNS (card baselines-h2gb C2): the split is drawn from the run seed, as H2GB/main.py:87-101.
        return load_h2gb_nc(dataset_name, config.data.root, seed=config.seed)
    raise ValueError(f"Unsupported dataset '{config.data.dataset_name}'.")


def _first_mask_column(mask: torch.Tensor | None) -> torch.Tensor | None:
    if mask is None:
        return None
    if mask.dim() == 1:
        return mask.bool()
    return mask[:, 0].bool()


def _prepare_target_labels(
    data: "HeteroData",
    node_slices: dict[str, tuple[int, int]],
    target_node_type: str,
    val_ratio: float,
    split_seed: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    bool,
]:
    target_store = data[target_node_type]
    raw_target_y = target_store.y
    is_multilabel = raw_target_y.dim() == 2
    target_y = raw_target_y.float() if is_multilabel else raw_target_y.long()
    target_indices = torch.arange(
        node_slices[target_node_type][0],
        node_slices[target_node_type][1],
        dtype=torch.long,
    )

    train_mask = _first_mask_column(getattr(target_store, "train_mask", None))
    val_mask = _first_mask_column(getattr(target_store, "val_mask", None))
    test_mask = _first_mask_column(getattr(target_store, "test_mask", None))

    if train_mask is None:
        raise ValueError(f"Dataset '{target_node_type}' is missing train_mask.")
    if val_mask is None or val_mask.sum() == 0:
        train_mask, val_mask = deterministic_validation_split(
            train_mask=train_mask,
            val_ratio=val_ratio,
            seed=split_seed,
        )
    if test_mask is None:
        test_mask = torch.zeros_like(train_mask, dtype=torch.bool)

    total_nodes = max(end for _, end in node_slices.values())
    if is_multilabel:
        num_classes = int(target_y.size(1))
        global_y = torch.zeros((total_nodes, num_classes), dtype=target_y.dtype)
        global_y[target_indices] = target_y
    else:
        global_y = torch.full((total_nodes,), -1, dtype=torch.long)
        global_y[target_indices] = target_y
        num_classes = int(target_y.max().item() + 1)

    global_train_mask = torch.zeros(total_nodes, dtype=torch.bool)
    global_val_mask = torch.zeros(total_nodes, dtype=torch.bool)
    global_test_mask = torch.zeros(total_nodes, dtype=torch.bool)
    global_train_mask[target_indices] = train_mask
    global_val_mask[target_indices] = val_mask
    global_test_mask[target_indices] = test_mask

    return (
        global_y,
        global_train_mask,
        global_val_mask,
        global_test_mask,
        target_indices,
        target_y,
        train_mask,
        num_classes,
        is_multilabel,
    )


def build_node_classification_paths(
    config: TrainConfig,
    fact_layer: FactLayer,
    node_slices,
    node_type: torch.Tensor,
    node_type_names: tuple[str, ...],
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    relation_tuples: tuple[tuple[str, str, str], ...],
    seed: int,
    proposal=None,
) -> tuple[FaceGroup, ...]:
    """Path cells of one draw: WISP (`path_source: wisp`, Part H: schema-free walks from every
    node of the target type, grouped by length), the walk sampler over the resolved schemas
    (D8; `seed` is the draw's seed), or the pre-D7 DFS (`path_sampler: dfs`, seeded by
    acm_split_seed)."""
    if config.data.path_source not in ("schemas", "wisp"):
        raise ValueError(
            f"data.path_source {config.data.path_source!r} is unresolved; build the config with "
            "TrainConfig.from_dict or DataConfig.resolved() (a directly built DataConfig resolves "
            "nothing).")
    if config.data.path_source == "wisp":
        start, end = node_slices[config.data.target_node_type]
        return build_wisp_path_groups(
            edge_index=edge_index,
            edge_type=edge_type,
            node_type=node_type,
            self_inverse=fact_layer.self_inverse,
            anchors=torch.arange(start, end),
            walks_per_anchor=config.data.wisp_walks_per_anchor,
            max_length=config.data.wisp_max_length,
            seed=seed,
            proposal=proposal,  # training draws only (Part H3); the evaluation draw uses p
        )
    if is_literature_row(config.data):
        # Part O (O3): the fixed-literature-schema row; the list is LITERATURE_METAPATHS, never
        # data.metapath_templates (the resolved row has none).
        templates = LITERATURE_METAPATHS[config.data.dataset_name]
        listed = resolve_schemas(templates, fact_layer, relation_tuples)
        if len(listed) != len(templates):
            raise ValueError("two listed meta-paths of the row resolve to one schema.")
        start, end = node_slices[config.data.target_node_type]
        return build_literature_path_groups(
            edge_index=edge_index,
            edge_type=edge_type,
            node_type=node_type,
            node_type_names=node_type_names,
            schemas=listed,
            self_inverse=fact_layer.self_inverse,
            target_node_type=config.data.target_node_type,
            anchors=torch.arange(start, end),
            walks_per_anchor=config.data.wisp_walks_per_anchor,
            seed=seed,
        )
    if config.data.path_sampler == "dfs":
        return enumerate_metapath_faces(
            node_slices=node_slices,
            edge_index=edge_index,
            edge_type=edge_type,
            relation_tuples=relation_tuples,
            templates=config.data.metapath_templates,
            exclude_identity_metapaths=config.data.exclude_identity_metapaths,
            split_seed=config.data.acm_split_seed,
        )
    schemas = resolve_schemas(config.data.metapath_templates, fact_layer, relation_tuples)

    def anchors_of(type_name: str) -> torch.Tensor:
        start, end = node_slices[type_name]
        return torch.arange(start, end)

    return build_schema_path_groups(
        edge_index=edge_index,
        edge_type=edge_type,
        node_type=node_type,
        node_type_names=node_type_names,
        schemas=schemas,
        self_inverse=fact_layer.self_inverse,
        tied=fact_layer.mode == "tied",
        anchors_of=anchors_of,
        default_walks=config.data.face_sample_k,
        seed=seed,
        sampler=config.data.path_sampler,
    )


def _append_label_input(config, raw_x, feature_dims, edge_index, node_slices, node_type_names,
                        target_indices, target_y, target_train_mask, num_classes):
    """Card D `data.label_input_hops`: the propagated training labels become extra columns of the
    target type's features, right after its own [0, d_t) prefix; other types are unchanged. `x`
    holds the evaluation columns (all training labels); the trainer rewrites them per training
    epoch (label trick, `LabelInput`)."""
    from src.data.featureless_features import build_label_input

    target = config.data.target_node_type
    d_t = int(feature_dims[target])
    label_input = build_label_input(
        edge_index, node_slices, node_type_names, target, config.data.label_input_hops,
        target_indices, target_y, target_train_mask, num_classes, col_offset=d_t)
    width = max(raw_x.size(1), d_t + label_input.num_columns)
    x = torch.zeros(raw_x.size(0), width, dtype=raw_x.dtype)
    x[:, :raw_x.size(1)] = raw_x
    x = label_input.write(x)
    feature_dims = dict(feature_dims)
    feature_dims[target] = d_t + label_input.num_columns
    print(f"[card D] label_input_hops {config.data.label_input_hops}: {len(label_input.factors)} meta-paths, "
          f"target width {d_t} -> {feature_dims[target]}", flush=True)
    return x, feature_dims, label_input


def build_dataset(config: TrainConfig) -> PreparedH2SData:
    data = _load_hetero_data(config)
    if config.data.feature_normalization == "row":
        # D12 G0b diagnostic: PyG NormalizeFeatures per node type, before stacking (HetSheaf's transform).
        from torch_geometric.transforms import NormalizeFeatures

        data = NormalizeFeatures()(data)
    raw_x, node_type, node_type_names, node_slices, feature_dims = stack_node_features(data)
    edge_index, edge_type, relation_names, relation_tuples = flatten_edges(data, node_slices)
    raw_edge_index, raw_edge_type, raw_relation_names = edge_index, edge_type, relation_names  # card D
    # Fact layer (D7): rho from exact edge-set equality, one 1-cell per fact when tied.
    fact_layer = build_fact_layer(edge_index, edge_type, relation_names, raw_x.size(0),
                                  config.data.fact_layer)
    edge_index, edge_type = apply_fact_layer(fact_layer, edge_index, edge_type)
    relation_names = fact_layer.kept_names
    relation_tuples = tuple(relation_tuples[r] for r in fact_layer.kept)

    (
        y,
        train_mask,
        val_mask,
        test_mask,
        target_indices,
        target_y,
        target_train_mask,
        num_classes,
        is_multilabel,
    ) = _prepare_target_labels(
        data=data,
        node_slices=node_slices,
        target_node_type=config.data.target_node_type,
        val_ratio=config.data.acm_val_ratio,
        split_seed=config.data.acm_split_seed,
    )

    if (config.model.featureless_input in FEATURELESS_FEATURE_MODES
            and raw_x.size(1) == 0):  # win-plan card D: fixed features replace the free rows
        raw_x, feature_dims, feature_info = build_featureless_features(
            mode=config.model.featureless_input, hops=config.model.featureless_metapath_hops,
            edge_index=raw_edge_index, edge_type=raw_edge_type, num_relations=len(raw_relation_names),
            node_type=node_type, node_type_names=node_type_names, node_slices=node_slices,
            target_node_type=config.data.target_node_type, target_indices=target_indices,
            target_y=target_y, target_train_mask=target_train_mask, num_classes=num_classes,
            cache_dir=config.model.featureless_feature_cache,
            metapath_base=config.model.featureless_metapath_base,
            cache_key=f"{config.data.dataset_name}|{config.data.acm_val_ratio}|{config.data.acm_split_seed}")
        print(f"[card D] featureless_input {config.model.featureless_input}: widths {feature_dims}, "
              f"info {feature_info}", flush=True)

    metapath_features = None
    if config.data.metapath_feature_hops > 0:  # win-plan card MPF: features only, before label columns
        from src.data.metapath_features import build_metapath_features

        metapath_features, mp_names, mp_info = build_metapath_features(
            raw_x, dict(feature_dims), raw_edge_index, node_slices, node_type_names,
            config.data.target_node_type, config.data.metapath_feature_hops,
            cache_dir=config.data.metapath_feature_cache,
            cache_key=f"{config.data.dataset_name}|{config.data.feature_normalization}")
        print(f"[card MPF] metapath_feature_hops {config.data.metapath_feature_hops}: blocks "
              f"{[f'{n}:{b.size(1)}' for n, b in zip(mp_names, metapath_features)]}, info {mp_info}",
              flush=True)

    label_input = None
    if config.data.label_input_hops > 0:  # card D: training labels as an extra target input
        raw_x, feature_dims, label_input = _append_label_input(
            config, raw_x, feature_dims, raw_edge_index, node_slices, node_type_names,
            target_indices, target_y, target_train_mask, num_classes)

    target_val_mask = val_mask[target_indices]
    target_test_mask = test_mask[target_indices]
    train_indices = target_indices[target_train_mask]
    train_labels = target_y[target_train_mask]

    if config.data.training_mode == "minibatch":
        # Part MB (MB4): mini-batch draws are made per batch and per run on the targets' anchors
        # (src/trainers/minibatch_trainer.py); no whole-graph draw is built.
        face_groups: tuple[FaceGroup, ...] = ()
    else:
        face_groups = build_node_classification_paths(
            config=config,
            fact_layer=fact_layer,
            node_slices=node_slices,
            node_type=node_type,
            node_type_names=node_type_names,
            edge_index=edge_index,
            edge_type=edge_type,
            relation_tuples=relation_tuples,
            seed=config.seed,
        )

    # Reporting-only statistics; never concatenated onto node features. See
    # compute_relation_diagnostics for why appending a global vector to every node
    # would be a no-op for the type-specific encoder.
    if config.data.compute_relation_diagnostics:
        metrics = compute_relation_diagnostics(
            raw_x=raw_x,
            node_type=node_type,
            edge_index=edge_index,
            edge_type=edge_type,
            train_indices=train_indices,
            train_labels=train_labels,
            num_classes=num_classes,
            num_relations=len(relation_names),
            face_groups=face_groups,
            num_label_prop_steps=config.data.num_label_prop_steps,
        )
    else:
        metrics = torch.zeros(0)

    return PreparedH2SData(
        x=raw_x,
        y=y,
        node_type=node_type,
        node_type_names=node_type_names,
        node_slices=node_slices,
        feature_dims=feature_dims,
        edge_index=edge_index,
        edge_type=edge_type,
        relation_names=relation_names,
        relation_tuples=relation_tuples,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        target_node_type=config.data.target_node_type,
        target_indices=target_indices,
        target_y=target_y,
        target_train_mask=target_train_mask,
        target_val_mask=target_val_mask,
        target_test_mask=target_test_mask,
        num_classes=num_classes,
        is_multilabel=is_multilabel,
        face_groups=face_groups,
        metrics=metrics,
        fact_layer=fact_layer,
        label_input=label_input,
        metapath_features=metapath_features,
    )
