from __future__ import annotations

import torch

from src.configs.config import LARGE_LP_DATASETS, TrainConfig
from src.data.dataset import build_dataset
from src.data.graph_classification_dataset import (
    GraphClassificationFold,
    build_graph_classification_dataset,
)
from src.data.link_pred_structures import PreparedLinkPredData
from src.data.link_prediction_dataset import build_link_prediction_dataset
from src.data.structures import PreparedH2SData
from src.models.h2snn_model import (
    H2SNN,
    build_graph_classification_model,
    build_link_prediction_model,
    build_model,
)
from src.trainers.graph_classification_trainer import (
    GraphClassificationTrainer,
    build_graph_classification_trainer,
)
from src.trainers.link_prediction_trainer import LinkPredictionTrainer, build_link_prediction_trainer
from src.trainers.trainer import Trainer, build_trainer
from src.utils.checkpointer import Checkpointer
from src.utils.logger import ExperimentLogger
from src.utils.misc import dataclass_to_dict


def build_logger(cfg: TrainConfig) -> ExperimentLogger:
    return ExperimentLogger(
        cfg.exp_dir,
        use_wandb=cfg.use_wandb,
        wandb_project=cfg.wandb_project,
        wandb_entity=cfg.wandb_entity,
        wandb_mode=cfg.wandb_mode,
        wandb_group=cfg.wandb_group,
        wandb_tags=cfg.wandb_tags,
        wandb_name=cfg.exp_name,
        wandb_log_artifacts=cfg.wandb_log_artifacts,
        config=dataclass_to_dict(cfg),
    )


def build_parameter_groups(model: H2SNN, cfg: TrainConfig) -> list[dict[str, object]]:
    """Two groups: the scalars `theta_tau` and the bias b of g (`model.scalar_parameters()`; lr scaled
    by `optim.scalar_lr_scale`, no weight decay) and every other parameter. v4-lean adds, only when its key
    is set: the readout weights `alpha_low`, `alpha_high` (`multiscale_readout`; base lr, no weight decay)
    and the per-node embedding rows (`emb_weight_decay`; base lr, that weight decay)."""
    scalars = list(model.scalar_parameters())
    extra: list[dict[str, object]] = []
    taken = {id(parameter) for parameter in scalars}
    alphas = list(model.alpha_parameters())
    if alphas:
        extra.append({"params": alphas, "lr": cfg.optim.lr, "weight_decay": 0.0})
        taken.update(id(parameter) for parameter in alphas)
    if cfg.model.emb_weight_decay is not None:
        rows = list(model.embedding_row_parameters())
        if rows:
            extra.append({"params": rows, "lr": cfg.optim.lr,
                          "weight_decay": cfg.model.emb_weight_decay})
            taken.update(id(parameter) for parameter in rows)
    others = [p for p in model.parameters() if id(p) not in taken]
    return [
        {"params": others, "lr": cfg.optim.lr, "weight_decay": cfg.optim.weight_decay},
        {"params": scalars, "lr": cfg.optim.lr * cfg.optim.scalar_lr_scale, "weight_decay": 0.0},
        *extra,
    ]


def build_optimizer(
    model: H2SNN,
    cfg: TrainConfig,
) -> torch.optim.Optimizer:
    groups = build_parameter_groups(model, cfg)
    if cfg.optim.name == "adam":
        return torch.optim.Adam(groups, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)
    if cfg.optim.name == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)
    raise ValueError(f"Unsupported optimizer '{cfg.optim.name}'.")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    if cfg.optim.scheduler == "none":
        return None
    if cfg.optim.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    if cfg.optim.scheduler == "cosine_restarts":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=max(10, cfg.epochs // 5),
            T_mult=2,
        )
    if cfg.optim.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, cfg.epochs // 4), gamma=0.5)
    if cfg.optim.scheduler == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=max(5, cfg.epochs // 35),
        )
    raise ValueError(f"Unsupported scheduler '{cfg.optim.scheduler}'.")


def build_large_link_model(cfg: TrainConfig, data) -> H2SNN:
    """H2S-NN for a large LP task (card 2 D4b): sized from the message graph as node classification is, with the
    link readout of one target relation and every WISP length of the support (spec v1.15 J1, as
    `build_link_prediction_model`)."""
    from src.models.h2snn_model import ModelDims

    if cfg.data.path_source != "wisp":
        raise ValueError("the large LP tasks run H2S-NN with path_source: wisp (LinkScopes draws WISP cells).")
    dims = ModelDims.from_prepared_data(data.graph)._replace(
        num_classes=0, num_target_relations=data.num_target_relations,
        face_lengths=tuple(range(2, cfg.data.wisp_max_length + 1)), path_actions=True)
    return H2SNN(config=cfg, dims=dims)


def _checkpointer(cfg: TrainConfig) -> Checkpointer:
    tie_metric = "loss" if cfg.checkpoint_tie_break == "val_loss" else None
    return Checkpointer(
        exp_dir=cfg.exp_dir,
        metric=cfg.checkpoint_metric,
        mode=cfg.checkpoint_mode,
        tie_break_metric=tie_metric,
        tie_break_mode="min",
    )


def build_experiment_components(
    cfg: TrainConfig,
) -> tuple[
    PreparedH2SData | PreparedLinkPredData | GraphClassificationFold,
    H2SNN,
    torch.optim.Optimizer,
    object | None,
    ExperimentLogger,
    Checkpointer,
    Trainer | LinkPredictionTrainer | GraphClassificationTrainer,
]:
    if cfg.task_type == "graph_classification":
        fold = build_graph_classification_dataset(cfg)
        model = build_graph_classification_model(cfg, fold.dims)
        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg)
        logger = build_logger(cfg)
        checkpointer = _checkpointer(cfg)
        trainer = build_graph_classification_trainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            cfg=cfg,
            logger=logger,
            checkpointer=checkpointer,
        )
        return fold, model, optimizer, scheduler, logger, checkpointer, trainer

    if cfg.task_type == "link_prediction" and cfg.data.dataset_name in LARGE_LP_DATASETS:
        # card 2 D4b: the two large LP tasks -- the baselines' LargeLinkBundle data, LinkEpochLoop + LinkScopes
        from src.data.large_lp_h2snn import build_large_link_dataset
        from src.trainers.large_lp_trainer import LargeLinkTrainer

        large = build_large_link_dataset(cfg)
        model = build_large_link_model(cfg, large)
        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg)
        if scheduler is not None:  # LinkEpochLoop steps no scheduler (none is the LP default)
            raise ValueError("optim.scheduler is not supported on the large LP tasks (LinkEpochLoop).")
        logger = build_logger(cfg)
        checkpointer = _checkpointer(cfg)
        trainer_large = LargeLinkTrainer(model, optimizer, cfg, logger, checkpointer)
        return large, model, optimizer, scheduler, logger, checkpointer, trainer_large  # type: ignore[return-value]

    if cfg.task_type == "link_prediction":
        data = build_link_prediction_dataset(cfg)
        model = build_link_prediction_model(cfg, data)
        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg)
        logger = build_logger(cfg)
        checkpointer = _checkpointer(cfg)
        trainer = build_link_prediction_trainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            cfg=cfg,
            logger=logger,
            checkpointer=checkpointer,
        )
        return data, model, optimizer, scheduler, logger, checkpointer, trainer

    data = build_dataset(cfg)
    model = build_model(cfg, data)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    logger = build_logger(cfg)
    checkpointer = _checkpointer(cfg)
    if cfg.data.training_mode == "minibatch":  # Part MB (MB4): H2GB NC, or the N4 analysis flag
        from src.trainers.minibatch_trainer import MiniBatchNodeTrainer

        minibatch = MiniBatchNodeTrainer(model, optimizer, cfg, logger, checkpointer)
        return data, model, optimizer, scheduler, logger, checkpointer, minibatch  # type: ignore[return-value]
    trainer = build_trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        cfg=cfg,
        logger=logger,
        checkpointer=checkpointer,
    )
    return data, model, optimizer, scheduler, logger, checkpointer, trainer
