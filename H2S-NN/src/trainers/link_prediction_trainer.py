from __future__ import annotations

import json
import time
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.configs.config import (EVAL_DRAW_SEED_STRIDE, TrainConfig, link_path_seed, pack_setting,
                                reject_full_batch_nc_options)
from src.data.link_pred_structures import PreparedLinkPredData
from src.models.h2snn_model import H2SNN
from src.utils.checkpointer import Checkpointer
from src.utils.logger import ExperimentLogger
from src.models.anchored_solve import check_finite_loss
from src.trainers.stop_conditions import logged_stop_conditions
from src.utils.misc import compute_link_prediction_metrics


LINK_PREDICTION_METRIC_NAMES = ("auroc", "aupr", "mrr")


class LinkPredictionTrainer:
    """Single-forward-pass-per-epoch trainer for a transductive link-prediction graph.

    A sibling of Trainer (not a subclass): the loop shape stays the same
    (one epoch = train/val/test forward passes over one graph) but the readout is
    invoked per edge split with a different edge_label_index each time, and loss/
    metrics are BCE + AUROC/AUPR/MRR instead of cross-entropy + accuracy/F1 - different
    enough from node classification's masked-logits path that sharing Trainer's
    _compute_metrics would need an awkward branch rather than a clean reuse.
    """

    def __init__(
        self,
        model: H2SNN,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler
        | torch.optim.lr_scheduler.ReduceLROnPlateau
        | None,
        cfg: TrainConfig,
        logger: ExperimentLogger,
        checkpointer: Checkpointer,
    ) -> None:
        # card 23 C5 refused; C6 (`checkpoint_smoothing`) implemented here (win-plan card C3), C4
        # (`data.eval_draws`) too (win-plan card LPS)
        reject_full_batch_nc_options(cfg, "LinkPredictionTrainer",
                                     allowed=(("checkpoint_smoothing",), ("data", "eval_draws")))
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.cfg = cfg
        self.logger = logger
        self.checkpointer = checkpointer
        self.criterion = nn.BCEWithLogitsLoss()
        self.device = torch.device(cfg.device)
        self._best_test_metrics: dict[str, float] | None = None
        self._best_epoch: int = -1
        # Win-plan card C (both off by default, and then this trainer is that of fe25277).
        # C3: selection and early stopping on the mean of the checkpoint metric over the last w epochs.
        self.checkpoint_smoothing = int(getattr(cfg, "checkpoint_smoothing", 1))
        self._recent_scores: deque[float] = deque(maxlen=self.checkpoint_smoothing)
        # C2: no early stop before `min_epochs` epochs have run.
        self.min_epochs = int(getattr(cfg, "min_epochs", 0))
        # Win-plan card I (off by default; training only, the evaluation draws are untouched):
        # I2 hard negatives, I3 the pairwise training loss.
        self.hard_neg_fraction = float(getattr(cfg.data, "hard_neg_fraction", 0.0))
        self.lp_loss = str(getattr(cfg.data, "lp_loss", "bce"))
        self.lp_margin = float(getattr(cfg.data, "lp_margin", 1.0))
        self._hard_walk: tuple | None = None
        # Win-plan card LPS (off by default): K evaluation draws; draw 0 is the data's evaluation draw (seed
        # `link_path_seed`), draws k >= 1 (seed `link_path_seed + EVAL_DRAW_SEED_STRIDE * k`) are built once
        # in `fit`; validation and test read the mean of the K draws' edge probabilities.
        self.eval_draws = int(pack_setting(cfg, ("data", "eval_draws")))
        self._extra_eval_draws: tuple[PreparedLinkPredData, ...] = ()
        self._eval_warm_starts: dict[int, tuple] = {}
        self.eval_seconds: list[float] = []  # LPS: wall seconds of each epoch's evaluation (val + test)

    def smoothed_score(self, val_metrics: dict[str, float]) -> float:
        """C3: the mean of the checkpoint metric over this epoch and the w - 1 before it (fewer at the
        start), as the NC trainer's card-23 C6."""
        self._recent_scores.append(float(val_metrics[self.cfg.checkpoint_metric.removeprefix("val_")]))
        return sum(self._recent_scores) / len(self._recent_scores)

    def training_draw(self, data: PreparedLinkPredData, prepared_data: PreparedLinkPredData,
                      epoch: int) -> PreparedLinkPredData:
        """Data for one training epoch: the evaluation draw (seed `link_path_seed`: `cfg.seed` unless
        `data.path_seed` is set, win-plan card LPS) or, with `data.resample_paths`, a fresh draw on the
        message graph with seed `link_path_seed + epoch` (plan §9.2). WISP draws run on the device copy (card 14); the DFS cells of the
        baseline bundles are built on the CPU copy and moved."""
        if not self.cfg.data.resample_paths:
            return prepared_data
        from dataclasses import replace

        from src.data.link_prediction_dataset import build_link_path_groups  # resampling only

        source = prepared_data if self.cfg.data.path_source == "wisp" else data
        groups = build_link_path_groups(self.cfg, data.fact_layer, source.edge_index,
                                        source.edge_type, source.node_type, data.node_slices,
                                        seed=link_path_seed(self.cfg) + epoch)
        return replace(prepared_data,
                       face_groups=tuple(group.to(self.device) for group in groups))

    def build_eval_draws(self, data: PreparedLinkPredData, prepared_data: PreparedLinkPredData) -> None:
        """Win-plan card LPS: evaluation draws k = 1..K-1 (seed `link_path_seed + EVAL_DRAW_SEED_STRIDE * k`,
        as card 23 C4), built once where the training draws are built and moved to the device. Nothing
        is built with K = 1."""
        from dataclasses import replace

        from src.data.link_prediction_dataset import build_link_path_groups

        source = prepared_data if self.cfg.data.path_source == "wisp" else data
        draws = []
        for k in range(1, self.eval_draws):
            groups = build_link_path_groups(self.cfg, data.fact_layer, source.edge_index,
                                            source.edge_type, source.node_type, data.node_slices,
                                            seed=link_path_seed(self.cfg) + EVAL_DRAW_SEED_STRIDE * k)
            draws.append(replace(prepared_data,
                                 face_groups=tuple(group.to(self.device) for group in groups)))
        self._extra_eval_draws = tuple(draws)

    def averaged_scorer(self, prepared_data: PreparedLinkPredData):
        """LPS: one evaluation encode per draw (draw 0 = `prepared_data`), each warm-started from its own
        last solution; returns `score(edge_index, relation)`, the logit of the mean of the K draws'
        edge probabilities (log mean sigmoid - log mean sigmoid(-s), stable), so the loss and the
        rank metrics read the mean."""
        import math

        self.model.eval()
        model = self.model
        representations = []
        with torch.no_grad():
            for k, draw in enumerate((prepared_data, *self._extra_eval_draws)):
                model._warm_start, model._warm_start_key = self._eval_warm_starts.get(k, (None, ()))
                encoded = model.encode(
                    x=draw.x, node_type=draw.node_type, edge_index=draw.edge_index,
                    edge_type=draw.edge_type, face_groups=draw.face_groups,
                    num_nodes=draw.num_nodes, epoch=-1)
                self._eval_warm_starts[k] = (model._warm_start, model._warm_start_key)
                representations.append(encoded.representation)
        log_k = math.log(len(representations))

        def score(edge_index: torch.Tensor, relation: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                scores = torch.stack([model.link_readout(  # type: ignore[misc]
                    node_representation=rep, edge_label_index=edge_index, edge_relation=relation)
                    for rep in representations])
                log_p = torch.logsumexp(F.logsigmoid(scores), dim=0) - log_k
                log_q = torch.logsumexp(F.logsigmoid(-scores), dim=0) - log_k
                return log_p - log_q

        return score

    def _eval_averaged(self, data: PreparedLinkPredData) -> tuple[dict[str, float], dict[str, object]]:
        """LPS: validation and test metrics of one epoch from the K-draw mean (K encodes per epoch)."""
        from src.utils.misc import lp_test_set_metrics

        score = self.averaged_scorer(data)
        pos, neg = data.val_pos_edge_index, data.val_neg_edge_index
        pos_scores, neg_scores = score(pos, data.val_pos_edge_relation), score(neg, data.val_neg_edge_relation)
        scores = torch.cat([pos_scores, neg_scores])
        labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
        loss = float(self.criterion(scores, labels).item())
        computed = compute_link_prediction_metrics(pos_scores, neg_scores, pos_edge_index=pos,
                                                   neg_edge_index=neg)
        val_metrics = {"loss": loss, "link_loss": loss,
                       **{name: float(computed.get(name, 0.0)) for name in LINK_PREDICTION_METRIC_NAMES}}
        return val_metrics, lp_test_set_metrics(score, data)

    def fit(
        self,
        data: PreparedLinkPredData,
        epoch_callback: "callable | None" = None,
    ) -> None:
        """Train; a stop condition of spec §6 (tau, log-weight range) is logged and re-raised."""
        with logged_stop_conditions(self.logger):
            self._fit(data, epoch_callback)

    def _fit(
        self,
        data: PreparedLinkPredData,
        epoch_callback: "callable | None" = None,
    ) -> None:
        self.model.to(self.device)
        prepared_data = data.to(self.device)
        bad_epochs = 0
        if getattr(data, "fact_layer", None) is not None:
            self.logger.info("fact layer: %s", data.fact_layer.summary())
        if self.eval_draws > 1:  # win-plan card LPS
            self.build_eval_draws(data, prepared_data)
        for epoch in range(self.cfg.epochs):
            train_metrics = self._train_epoch(self.training_draw(data, prepared_data, epoch),
                                              epoch)
            if self._extra_eval_draws:  # LPS: the mean of the K draws' edge probabilities
                eval_start = time.perf_counter()
                val_metrics, test_metrics = self._eval_averaged(prepared_data)
            else:
                eval_start = time.perf_counter()
                val_metrics = self._eval_epoch(prepared_data, "val", epoch)
                test_metrics = self._eval_test_sets(prepared_data)
            self.eval_seconds.append(time.perf_counter() - eval_start)

            self.logger.log(epoch, train_metrics, val_metrics, test_metrics)
            self.checkpointer.save(
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                tag="last",
                metrics=val_metrics,
                metadata={"test": test_metrics},
            )
            is_best = self.checkpointer.save_if_best(
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                metrics=val_metrics,
                metadata={"test": test_metrics},
                score=self.smoothed_score(val_metrics) if self.checkpoint_smoothing > 1 else None,
            )
            if is_best:
                self._best_epoch = epoch
                bad_epochs = 0
                self._best_test_metrics = {
                    "epoch": epoch,
                    "best_epoch": epoch,
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                    **{f"test_{k}": v for k, v in test_metrics.items()},
                }
                if self.checkpoint_smoothing > 1:  # C3: the score that selected the epoch
                    self._best_test_metrics["val_smoothed_score"] = self.checkpointer.best_score
            else:
                bad_epochs += 1

            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_metrics["loss"])
            elif self.scheduler is not None:
                self.scheduler.step()

            if epoch_callback is not None:
                epoch_callback(epoch, train_metrics, val_metrics, test_metrics)

            if epoch % self.cfg.log_every == 0 or epoch == self.cfg.epochs - 1:
                self.logger.info(
                    "Epoch %04d | val_auroc: %.4f | val_mrr: %.4f | test (2-hop, random) "
                    "auroc: %s, %s | mrr: %s, %s",
                    epoch,
                    val_metrics["auroc"],
                    val_metrics["mrr"],
                    test_metrics["2hop_auroc"],
                    test_metrics["random_auroc"],
                    test_metrics["2hop_mrr"],
                    test_metrics["random_mrr"],
                )

            if bad_epochs >= self.cfg.early_stopping_patience and epoch + 1 >= self.min_epochs:
                self.logger.info(
                    "Early stopping at epoch %d after %d epochs without validation %s improvement.",
                    epoch,
                    bad_epochs,
                    self.cfg.checkpoint_metric,
                )
                break

        if self.eval_seconds:  # LPS: log only (no metric file changes)
            self.logger.info("evaluation seconds per epoch (val + test, K = %d draws): mean %.3f over %d epochs",
                             self.eval_draws, sum(self.eval_seconds) / len(self.eval_seconds),
                             len(self.eval_seconds))
        if self._best_test_metrics is not None:
            self.logger.info(
                "Best epoch %d | test (2-hop, random) auroc: %s, %s | mrr: %s, %s",
                self._best_epoch,
                self._best_test_metrics.get("test_2hop_auroc"),
                self._best_test_metrics.get("test_random_auroc"),
                self._best_test_metrics.get("test_2hop_mrr"),
                self._best_test_metrics.get("test_random_mrr"),
            )
            out_path = self.cfg.exp_dir / "best_test_metrics.json"
            with out_path.open("w", encoding="utf-8") as handle:
                json.dump(self._best_test_metrics, handle, indent=2)
            self.logger.log_summary(self._best_test_metrics, prefix="best")

    def _train_negatives(self, data: PreparedLinkPredData,
                         epoch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """HGB's get_train_neg (spec v1.16 K3), the same function every baseline uses:
        one uniform tail of the tail type per training positive, known positives not excluded,
        seed run seed + epoch, tagged per target relation."""
        from src.data.hgb_lp_negatives import hgb_epoch_train_negatives

        negatives, relation = hgb_epoch_train_negatives(data, epoch)
        if self.hard_neg_fraction > 0.0:  # win-plan card I2
            negatives = self.with_hard_negatives(data, negatives, epoch)
        return negatives, relation

    def _hard_walk_tables(self, data: PreparedLinkPredData) -> tuple:
        """CSR tables of the training positives (CPU): head -> tails and the step back (tail -> heads;
        for a same-type relation the undirected neighbours), and the sorted known-positive keys."""
        if self._hard_walk is None:
            pos = data.train_pos_edge_index.detach().cpu()
            n = int(data.num_nodes)
            lo, hi = data.dst_node_offset, data.dst_node_offset + data.num_dst_nodes
            same_type = bool(((pos[0] >= lo) & (pos[0] < hi)).all())

            def csr(rows: torch.Tensor, cols: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                order = torch.argsort(rows * n + cols)
                counts = torch.bincount(rows, minlength=n)
                return torch.cat([counts.new_zeros(1), counts.cumsum(0)]), cols[order]

            if same_type:
                both = torch.cat([pos, pos.flip(0)], dim=1)
                forward = backward = csr(both[0], both[1])
            else:
                forward, backward = csr(pos[0], pos[1]), csr(pos[1], pos[0])
            keys = torch.unique(pos[0] * n + pos[1])
            self._hard_walk = (same_type, forward, backward, keys, n)
        return self._hard_walk

    def with_hard_negatives(self, data: PreparedLinkPredData, negatives: torch.Tensor,
                            epoch: int) -> torch.Tensor:
        """I2: a share `hard_neg_fraction` of the uniform negatives (chosen at random) gets a hard tail:
        the end of a walk head -> tail -> head -> tail (head -> v -> tail for a same-type relation) on the
        training positives; a walk that ends at a known positive keeps the uniform tail. Heads unchanged."""
        same_type, forward, backward, keys, n = self._hard_walk_tables(data)
        generator = torch.Generator().manual_seed(int(data.run_seed) + epoch + 7_777_777)
        out = negatives.detach().cpu().clone()
        chosen = torch.nonzero(torch.rand(out.size(1), generator=generator) < self.hard_neg_fraction).flatten()

        def step(table: tuple[torch.Tensor, torch.Tensor], nodes: torch.Tensor) -> torch.Tensor:
            indptr, cols = table
            start, degree = indptr[nodes], indptr[nodes + 1] - indptr[nodes]
            pick = (torch.rand(nodes.numel(), generator=generator) * degree).long().clamp_max(
                (degree - 1).clamp_min(0))
            return torch.where(degree > 0, cols[(start + pick).clamp_max(cols.numel() - 1)], nodes.new_full(
                nodes.shape, -1))

        heads = out[0, chosen]
        tails = step(forward, heads)
        if same_type:
            tails = torch.where(tails >= 0, step(forward, tails.clamp_min(0)), tails)
        else:
            back = step(backward, tails.clamp_min(0))
            tails = torch.where((tails >= 0) & (back >= 0), step(forward, back.clamp_min(0)), tails.new_full(
                tails.shape, -1))
        ok = (tails >= 0) & ~torch.isin(heads * n + tails, keys)
        out[1, chosen[ok]] = tails[ok]
        return out.to(negatives.device)

    def _pairwise_loss(self, pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
        """I3: BPR (-log sigmoid(s+ - s-)) or margin (max(0, m - s+ + s-)) over each positive's own
        negatives (`neg_sampling_ratio` per positive)."""
        diff = pos_scores.unsqueeze(1) - neg_scores.view(pos_scores.size(0), -1)
        if self.lp_loss == "bpr":
            return -F.logsigmoid(diff).mean()
        return F.relu(self.lp_margin - diff).mean()

    def _compute(
        self,
        data: PreparedLinkPredData,
        pos_edge_index: torch.Tensor,
        neg_edge_index: torch.Tensor,
        pos_edge_relation: torch.Tensor,
        neg_edge_relation: torch.Tensor,
        epoch: int,
        pairwise: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor, torch.Tensor]:
        # Message graph and path cells: `data.edge_index` / `data.face_groups`, built from
        # training positives only (src/data/link_prediction_dataset.py).
        encoded = self.model.encode(
            x=data.x,
            node_type=data.node_type,
            edge_index=data.edge_index,
            edge_type=data.edge_type,
            face_groups=data.face_groups,
            num_nodes=data.num_nodes,
            epoch=epoch,  # the anchored solver's fixed tolerance schedule; -1 = evaluation
        )
        edge_label_index = torch.cat([pos_edge_index, neg_edge_index], dim=1)
        edge_label_relation = torch.cat([pos_edge_relation, neg_edge_relation], dim=0)
        scores = self.model.link_readout(  # type: ignore[misc]
            node_representation=encoded.representation,
            edge_label_index=edge_label_index,
            edge_relation=edge_label_relation,
        )
        pos_scores, neg_scores = scores.split([pos_edge_index.size(1), neg_edge_index.size(1)])
        labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
        link_loss = (self._pairwise_loss(pos_scores, neg_scores) if pairwise  # win-plan card I3
                     else self.criterion(scores, labels))

        total_loss = link_loss

        computed_link_metrics = compute_link_prediction_metrics(
            pos_scores,
            neg_scores,
            pos_edge_index=pos_edge_index,
            neg_edge_index=neg_edge_index,
        )
        # Keep the per-split metric schema stable for ExperimentLogger and the
        # W&B epoch callback. In particular, an empty/degenerate split should
        # still create train/{metric}, val/{metric}, and test/{metric} keys.
        link_metrics = {
            name: float(computed_link_metrics.get(name, 0.0))
            for name in LINK_PREDICTION_METRIC_NAMES
        }
        metrics: dict[str, float] = {
            "loss": float(total_loss.item()),
            "link_loss": float(link_loss.item()),
            **link_metrics,
        }
        return total_loss, metrics, pos_scores.detach(), neg_scores.detach()

    def _train_epoch(self, data: PreparedLinkPredData, epoch: int) -> dict[str, float]:
        """One epoch = the training positives in shuffled batches of `data.link_batch_size`
        (8,192, HGB's LP default; spec v1.15 §6, J5), each with its share of the epoch's 1:1
        negatives; one optimizer step per batch, and for H2S-NN one solve on the whole message
        graph per step (the epoch's WISP draw is shared by its batches)."""
        self.model.train()
        neg_edge_index, neg_edge_relation = self._train_negatives(data, epoch)
        pos_edge_index, pos_edge_relation = data.train_pos_edge_index, data.train_pos_edge_relation
        batch = self.cfg.data.link_batch_size
        ratio = max(1, neg_edge_index.size(1) // max(1, pos_edge_index.size(1)))
        pos_order = torch.randperm(pos_edge_index.size(1), device=pos_edge_index.device)
        neg_order = torch.randperm(neg_edge_index.size(1), device=neg_edge_index.device)
        num_batches = max(1, -(-pos_edge_index.size(1) // batch))
        pairwise = self.lp_loss != "bce"  # I3: each positive with its own `ratio` negatives
        if pairwise:
            if len(set(pos_edge_relation.tolist())) > 1 or neg_edge_index.size(1) != ratio * pos_edge_index.size(1):
                raise ValueError("data.lp_loss bpr / margin needs one target relation (positive i owns "
                                 "negatives i * ratio .. i * ratio + ratio - 1).")
            offsets = torch.arange(ratio, device=pos_order.device)
        loss_sum, link_loss_sum, rows = 0.0, 0.0, 0
        pos_parts, neg_parts, pos_index_parts, neg_index_parts = [], [], [], []
        for step in range(num_batches):
            p = pos_order[step * batch:(step + 1) * batch]
            n = neg_order[step * batch * ratio:(step + 1) * batch * ratio]
            if pairwise:
                n = (p.unsqueeze(1) * ratio + offsets).flatten()
            self.optimizer.zero_grad()
            loss, step_metrics, pos_scores, neg_scores = self._compute(
                data, pos_edge_index[:, p], neg_edge_index[:, n], pos_edge_relation[p],
                neg_edge_relation[n], epoch, pairwise=pairwise)
            check_finite_loss(loss, epoch)  # spec v1.16 K5
            loss.backward()
            if self.cfg.optim.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.optim.grad_clip)
            self.optimizer.step()
            size = int(p.numel() + n.numel())
            loss_sum += step_metrics["loss"] * size
            link_loss_sum += step_metrics["link_loss"] * size
            rows += size
            pos_parts.append(pos_scores)
            neg_parts.append(neg_scores)
            pos_index_parts.append(pos_edge_index[:, p])
            neg_index_parts.append(neg_edge_index[:, n])
        computed = compute_link_prediction_metrics(
            torch.cat(pos_parts), torch.cat(neg_parts),
            pos_edge_index=torch.cat(pos_index_parts, dim=1),
            neg_edge_index=torch.cat(neg_index_parts, dim=1))
        metrics = {"loss": loss_sum / max(1, rows), "link_loss": link_loss_sum / max(1, rows),
                   **{name: float(computed.get(name, 0.0))
                      for name in LINK_PREDICTION_METRIC_NAMES},
                   "optimizer_steps": float(num_batches)}
        # tau, the solver statistics and log w_f after this epoch's update (the v2 operator
        # diagnostics were removed by the legacy-removal card).
        metrics.update(self.model.diffusion_scalars())
        return metrics

    def _eval_test_sets(self, data: PreparedLinkPredData) -> dict[str, object]:
        """Test metrics on HGB's two test sets (spec v1.16 K1), one encode; a set without
        negatives (dblp_ap, imdb_ma 2-hop) gives None with its reason."""
        from src.utils.misc import lp_test_set_metrics

        self.model.eval()
        with torch.no_grad():
            encoded = self.model.encode(
                x=data.x, node_type=data.node_type, edge_index=data.edge_index,
                edge_type=data.edge_type, face_groups=data.face_groups,
                num_nodes=data.num_nodes, epoch=-1)

            def score(edge_index: torch.Tensor, relation: torch.Tensor) -> torch.Tensor:
                return self.model.link_readout(  # type: ignore[misc]
                    node_representation=encoded.representation,
                    edge_label_index=edge_index, edge_relation=relation)

            return lp_test_set_metrics(score, data)

    def _eval_epoch(
        self,
        data: PreparedLinkPredData,
        split: str,
        epoch: int = -1,
    ) -> dict[str, float]:
        self.model.eval()
        pos_edge_index = {"val": data.val_pos_edge_index, "test": data.test_pos_edge_index}[split]
        neg_edge_index = {"val": data.val_neg_edge_index, "test": data.test_neg_edge_index}[split]
        pos_edge_relation = {
            "val": data.val_pos_edge_relation,
            "test": data.test_pos_edge_relation,
        }[split]
        neg_edge_relation = {
            "val": data.val_neg_edge_relation,
            "test": data.test_neg_edge_relation,
        }[split]
        with torch.no_grad():
            _, metrics, _, _ = self._compute(
                data, pos_edge_index, neg_edge_index, pos_edge_relation, neg_edge_relation, -1
            )
        return metrics


def build_link_prediction_trainer(
    model: H2SNN,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler
    | torch.optim.lr_scheduler.ReduceLROnPlateau
    | None,
    cfg: TrainConfig,
    logger: ExperimentLogger,
    checkpointer: Checkpointer,
) -> LinkPredictionTrainer:
    return LinkPredictionTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        cfg=cfg,
        logger=logger,
        checkpointer=checkpointer,
    )
