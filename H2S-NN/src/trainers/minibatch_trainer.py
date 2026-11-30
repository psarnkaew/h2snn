"""Mini-batch training and evaluation of H2S-NN for node classification (spec v1.21 §6 "Training
mode" and "Evaluation"; `docs/minibatch_design_v3B.md` §5-§6, §9; decisions MB1-MB3, MB6, N3, N5,
N6; card Part MB, MB4).

* Training order (N3, D-MB2): a seeded permutation of the training targets (seed from the base
  seed and the pass index), continued across epochs and reshuffled when exhausted; a batch never
  crosses a pass boundary (the last batch of a pass holds the remaining targets).
* Epoch = `epoch_targets` training targets = `epoch_targets / B` optimizer steps (MB2); one step per
  batch; loss = mean over the batch's targets.
* Training draw: fresh per batch, seed from (base seed, epoch, batch index), `proposal: uniform`,
  chunked and merged per anchor (MB2), on the whole training graph; the batch is the disjoint union
  of the targets' scopes (MB1) and the unchanged model runs on it with per-scope PCG (MB3).
* Evaluation every `eval_period` epochs (and after the last): one draw per run from the base seed for
  every validation and test target, fixed for the run; the whole split in batches of
  EVAL_BATCH_TARGETS; the metric over the whole split (MB3, N5). The evaluation scopes are cut from
  the evaluation graph passed in (N6), else from the training graph.
* B1a (spec 1.26 §6, card 5 U1) on the H2GB NC datasets (`SUBSET_SIZES`): every evaluation epoch scores
  the fixed validation subset only (`validation_subset`, run seed = `cfg.seed`, the seed that drew
  PDNS's split), with no test pass; the best epoch and early stopping follow the subset Macro-F1; after
  the last epoch the best epoch's weights (an in-memory CPU copy) are restored and scored once on the
  whole validation and test splits. Every other dataset keeps the whole-split evaluation above.
* Stop conditions (tau, log-weight range per forward = per batch, non-finite g, T_max) raise and end
  the run (`logged_stop_conditions`); the solver's tolerance follows the epoch schedule.
"""

from __future__ import annotations

import json
import math
import time
from typing import Callable

import torch
import torch.nn as nn

from src.configs.config import (EVAL_BATCH_TARGETS, EVAL_DRAW_SEED_STRIDE, TrainConfig, pack_setting,
                                reject_full_batch_nc_options)
from src.data.scopes import build_scope_batch
from src.data.structures import PreparedH2SData
from src.data.wisp_sampler import AnchorCells, build_wisp_anchor_cells
from src.models.anchored_solve import check_finite_loss
from src.trainers.stop_conditions import logged_stop_conditions
from src.utils.checkpointer import Checkpointer
from src.utils.logger import ExperimentLogger
from src.utils.misc import compute_classification_metrics, compute_multilabel_classification_metrics

#: Seeds: pass p of the training order uses `base * SEED_EPOCHS + p`; the training draw of batch
#: b in epoch e uses `(base * SEED_EPOCHS + e) * SEED_BATCHES + b` (distinct for e < SEED_EPOCHS,
#: b < SEED_BATCHES).
SEED_EPOCHS = 100_003
SEED_BATCHES = 65_536


def pass_seed(base_seed: int, pass_index: int) -> int:
    if not 0 <= pass_index < SEED_EPOCHS:
        raise ValueError(f"pass index {pass_index} outside [0, {SEED_EPOCHS}).")
    return int(base_seed) * SEED_EPOCHS + int(pass_index)


def training_draw_seed(base_seed: int, epoch: int, batch_index: int) -> int:
    """The seed of the training draw of batch `batch_index` in epoch `epoch` (design §5)."""
    if not (0 <= epoch < SEED_EPOCHS and 0 <= batch_index < SEED_BATCHES):
        raise ValueError(f"(epoch, batch) = ({epoch}, {batch_index}) outside the seed range.")
    return (int(base_seed) * SEED_EPOCHS + int(epoch)) * SEED_BATCHES + int(batch_index)


def steps_per_epoch(epoch_targets: int, batch_size: int) -> int:
    if batch_size < 1 or epoch_targets % batch_size:
        raise ValueError(f"epoch_targets {epoch_targets} is not a multiple of B {batch_size}.")
    return epoch_targets // batch_size


class TrainingOrder:
    """Seeded permutation of the training targets, continued across epochs (N3)."""

    def __init__(self, targets: torch.Tensor, base_seed: int) -> None:
        if targets.numel() == 0:
            raise ValueError("no training targets.")
        self.targets = targets.long().cpu()
        self.base_seed = int(base_seed)
        self.pass_index = -1
        self.order = torch.empty(0, dtype=torch.long)
        self.position = 0

    def _reshuffle(self) -> None:
        self.pass_index += 1
        generator = torch.Generator().manual_seed(pass_seed(self.base_seed, self.pass_index))
        self.order = self.targets[torch.randperm(self.targets.numel(), generator=generator)]
        self.position = 0

    def next(self, batch_size: int) -> torch.Tensor:
        """The next batch of the continuing order: `min(B, targets left in the current pass)`
        targets. A batch never crosses a pass boundary (decision D-MB2, H2GB's loader): the last
        batch of a pass holds the remaining targets, no target repeated; the next call starts the
        next pass with a new seeded permutation."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if self.position >= self.order.numel():
            self._reshuffle()
        take = self.order[self.position:self.position + int(batch_size)]
        self.position += take.numel()
        return take


class MiniBatchNodeTrainer:
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, cfg: TrainConfig,
                 logger: ExperimentLogger, checkpointer: Checkpointer) -> None:
        # card 23 C4-C6; win-plan card JE: data.eval_draws is supported here
        reject_full_batch_nc_options(cfg, "MiniBatchNodeTrainer", allowed=(("data", "eval_draws"),))
        self.model = model
        self.optimizer = optimizer
        self.cfg = cfg
        self.logger = logger
        self.checkpointer = checkpointer
        self.device = torch.device(cfg.device)
        self._best_test_metrics: dict[str, float] | None = None
        self._best_epoch = -1
        self._evaluation_cells: AnchorCells | None = None
        # win-plan card JE: K evaluation draws (1 = the single draw above, unchanged); draws k >= 1
        # (seed `cfg.seed + EVAL_DRAW_SEED_STRIDE * k`, as card 23 C4) are built once and cached.
        self.eval_draws = int(pack_setting(cfg, ("data", "eval_draws")))
        self._extra_evaluation_cells: dict[int, AnchorCells] = {}
        self.steps_taken = 0
        self.options = cfg.minibatch_trainer  # win-plan card J (defaults = off)
        self._scheduler = None
        self._solver_window: list[dict[str, float]] = []

    # ------------------------------------------------------------------ draws and batches
    def _cells(self, graph: PreparedH2SData, anchors: torch.Tensor, seed: int) -> AnchorCells:
        """The draw on `graph`'s device (card 14; the action graph is cached per graph)."""
        data = self.cfg.data
        return build_wisp_anchor_cells(
            graph.edge_index, graph.edge_type, graph.node_type, graph.fact_layer.self_inverse,
            torch.unique(anchors.to(graph.edge_index.device)), data.wisp_walks_per_anchor,
            data.wisp_max_length, seed)

    def _batch(self, graph: PreparedH2SData, targets: torch.Tensor, cells: AnchorCells):
        """The scope batch, built on `graph`'s device from the per-anchor cells (card 14: no loop
        over targets)."""
        batch = build_scope_batch(graph, targets, cells)
        return batch, batch.data.to(self.device)

    def _loss(self, logits: torch.Tensor, labels: torch.Tensor, multilabel: bool) -> torch.Tensor:
        if multilabel:
            return nn.functional.binary_cross_entropy_with_logits(logits, labels.float())
        return nn.functional.cross_entropy(logits, labels)

    def _train_loss(self, logits: torch.Tensor, labels: torch.Tensor, multilabel: bool) -> torch.Tensor:
        """The training loss (card J6); the default is `_loss`, unchanged."""
        loss = self.options.loss
        if loss == "cross_entropy":
            return self._loss(logits, labels, multilabel)
        if multilabel:
            raise ValueError(f"minibatch_trainer.loss {loss!r} is defined for single-label targets only.")
        weight = None
        if self.options.class_weights:
            if len(self.options.class_weights) != logits.shape[-1]:
                raise ValueError(f"minibatch_trainer.class_weights has {len(self.options.class_weights)} entries, "
                                 f"the task {logits.shape[-1]} classes.")
            weight = torch.tensor(self.options.class_weights, dtype=logits.dtype, device=logits.device)
        if loss == "weighted_cross_entropy":  # = H2GB's weighted_cross_entropy with loss_fun_weight (card 17)
            return nn.functional.cross_entropy(logits, labels, weight=weight)
        # focal: mean over the batch of -alpha_y (1 - p_y)^gamma log p_y
        log_p = nn.functional.log_softmax(logits, dim=-1).gather(-1, labels.view(-1, 1)).squeeze(-1)
        terms = -((1.0 - log_p.exp()) ** self.options.focal_gamma) * log_p
        if weight is not None:
            terms = terms * weight[labels]
        return terms.mean()

    def _lr_scheduler(self, graph: PreparedH2SData):
        """J2: per optimizer step, linear warm-up over `warmup_fraction` of all steps, then cosine to 0."""
        if self.options.lr_schedule == "none" or self.optimizer is None:
            return None
        batch_size, epoch_targets = self.batch_plan(graph)
        total = self.cfg.epochs * steps_per_epoch(epoch_targets, batch_size)
        warmup = int(math.ceil(self.options.warmup_fraction * total))

        def factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            return 0.5 * (1.0 + math.cos(math.pi * min(step - warmup, total - warmup) / max(1, total - warmup)))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, factor)

    def _solver_summary(self) -> dict[str, float]:
        """J5: tau after the last step, the last step's diffusion scalars, and max/mean of the PCG statistics
        over the steps since the last evaluation (the window is then cleared)."""
        out = {f"last_{k}": float(v) for k, v in self.model.diffusion_scalars().items()}
        if "last_tau" in out:
            out["tau"] = out.pop("last_tau")
        window, self._solver_window = self._solver_window, []
        for key in ("pcg_fwd_iters", "pcg_bwd_iters", "pcg_fwd_rel_residual", "pcg_bwd_rel_residual"):
            values = [row[key] for row in window if key in row]
            if values:
                out[f"{key}_max"] = max(values)
                out[f"{key}_mean"] = sum(values) / len(values)
        converged = [row["pcg_converged"] for row in window if "pcg_converged" in row]
        if converged:
            out["pcg_converged_min"] = min(converged)
        if self.optimizer is not None:
            out["lr"] = float(self.optimizer.param_groups[0]["lr"])
        return out

    def _bad_increment(self, period: int) -> int:
        """J1: patience counted in epochs (default, `period` per evaluation) or in evaluations (1)."""
        return 1 if self.options.patience_unit == "evals" else period

    def _metrics(self, logits: torch.Tensor, labels: torch.Tensor,
                 multilabel: bool) -> dict[str, float]:
        loss = float(self._loss(logits, labels, multilabel))
        cls = (compute_multilabel_classification_metrics(logits, labels) if multilabel
               else compute_classification_metrics(logits, labels))
        return {"loss": loss, "acc": cls["acc"], "macro_f1": cls["macro_f1"],
                "micro_f1": cls["micro_f1"], "cls_loss": loss}

    # ------------------------------------------------------------------ training
    def batch_plan(self, graph: PreparedH2SData) -> tuple[int, int]:
        """(B, epoch targets). The ACM/DBLP analysis flag with both unset (0) trains on whole
        passes: B = every training target, 1 epoch = one pass = one step (Part MB-fix MF2); the
        count is the graph's, so it is resolved here, not in the config."""
        data = self.cfg.data
        if data.batch_size:
            return data.batch_size, data.epoch_targets
        count = int(graph.target_train_mask.sum())
        return count, count

    def train_epoch(self, graph: PreparedH2SData, order: TrainingOrder, epoch: int) -> dict:
        batch_size, epoch_targets = self.batch_plan(graph)
        self.model.train()
        losses = []  # device scalars, read once per epoch (no per-step host sync for logging)
        for b in range(steps_per_epoch(epoch_targets, batch_size)):
            targets = order.next(batch_size)
            cells = self._cells(graph, targets, training_draw_seed(self.cfg.seed, epoch, b))
            _, batch = self._batch(graph, targets, cells)
            self.optimizer.zero_grad()
            logits = self.model(batch, epoch=epoch).logits
            loss = self._train_loss(logits, batch.target_y, batch.is_multilabel)  # mean over the batch
            check_finite_loss(loss, epoch)
            loss.backward()
            self.optimizer.step()
            if self._scheduler is not None:
                self._scheduler.step()
            if self.options.log_solver_stats:
                self._solver_window.append(dict(self.model.last_solver_stats))
            self.steps_taken += 1
            losses.append(loss.detach())
        return {"loss": float(torch.stack(losses).mean()), "steps": float(len(losses))}

    # ------------------------------------------------------------------ evaluation
    def evaluation_cells(self, eval_graph: PreparedH2SData) -> AnchorCells:
        """One draw per run from the base seed for every validation and test target (fixed)."""
        if self._evaluation_cells is None:
            mask = eval_graph.target_val_mask | eval_graph.target_test_mask
            self._evaluation_cells = self._cells(eval_graph, eval_graph.target_indices[mask],
                                                 self.cfg.seed)
        return self._evaluation_cells

    def extra_evaluation_cells(self, eval_graph: PreparedH2SData, k: int) -> AnchorCells:
        """Card JE: evaluation draw k >= 1 (seed `cfg.seed + EVAL_DRAW_SEED_STRIDE * k`, as card 23 C4) for
        every validation and test target; built once per run."""
        if k not in self._extra_evaluation_cells:
            mask = eval_graph.target_val_mask | eval_graph.target_test_mask
            self._extra_evaluation_cells[k] = self._cells(
                eval_graph, eval_graph.target_indices[mask], self.cfg.seed + EVAL_DRAW_SEED_STRIDE * k)
        return self._extra_evaluation_cells[k]

    def _forward_split(self, eval_graph: PreparedH2SData, targets: torch.Tensor, cells: AnchorCells,
                       batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.model.eval()
        ids, logits, labels = [], [], []
        with torch.no_grad():
            for start in range(0, targets.numel(), batch_size):
                part = targets[start:start + batch_size]
                _, batch = self._batch(eval_graph, part, cells)
                logits.append(self.model(batch, epoch=-1).logits)
                labels.append(batch.target_y)
                ids.append(part)
        return torch.cat(ids).cpu(), torch.cat(logits).cpu(), torch.cat(labels).cpu()

    def evaluate(self, eval_graph: PreparedH2SData, split_mask: torch.Tensor,
                 batch_size: int = EVAL_BATCH_TARGETS
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(target ids, logits, labels) of the whole split, in batches of `batch_size`. Card JE: with
        `data.eval_draws` K > 1, the logits are those of the mean of the K draws' probabilities (log p;
        logit p for multi-label), as card 23 C4; the draws are evaluated one after the other."""
        targets = eval_graph.target_indices[split_mask]
        ids, logits, labels = self._forward_split(eval_graph, targets, self.evaluation_cells(eval_graph),
                                                  batch_size)
        if self.eval_draws == 1:
            return ids, logits, labels
        multilabel = eval_graph.is_multilabel

        def probabilities(x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(x) if multilabel else torch.softmax(x, dim=-1)

        total = probabilities(logits)
        for k in range(1, self.eval_draws):
            _, logits_k, _ = self._forward_split(eval_graph, targets,
                                                 self.extra_evaluation_cells(eval_graph, k), batch_size)
            total = total + probabilities(logits_k)
        mean = total / self.eval_draws
        if multilabel:
            return ids, torch.logit(mean, eps=1e-7), labels
        return ids, mean.clamp_min(torch.finfo(mean.dtype).tiny).log(), labels

    def evaluate_split(self, eval_graph: PreparedH2SData, split_mask: torch.Tensor) -> dict:
        _, logits, labels = self.evaluate(eval_graph, split_mask)
        return self._metrics(logits, labels, eval_graph.is_multilabel)

    # ------------------------------------------------------------------ loop
    def fit(self, graph: PreparedH2SData, eval_graph: PreparedH2SData | None = None,
            epoch_callback: Callable | None = None) -> None:
        self.model.to(self.device)
        # card 14: the prepared graphs live on the model's device for the whole run (draws, scopes)
        eval_graph = graph if eval_graph is None else eval_graph
        same = eval_graph is graph
        graph = graph.to(self.device)
        eval_graph = graph if same else eval_graph.to(self.device)
        order = TrainingOrder(graph.target_indices[graph.target_train_mask], self.cfg.seed)
        self._scheduler = self._lr_scheduler(graph)
        with logged_stop_conditions(self.logger):
            self._run(graph, eval_graph, order, epoch_callback)

    # ------------------------------------------------------------------ B1a (card 5 U1)
    def validation_subset_mask(self, eval_graph: PreparedH2SData) -> tuple[torch.Tensor, torch.Tensor]:
        """(mask over the targets, ids) of the B1a subset. The ids are the target type's own node
        positions (`data[target].val_mask.nonzero()`, as the baselines' `val_subset_loader`), so the
        same run seed gives the same nodes and the same fingerprint for every method."""
        from src.evaluation.validation_subset import validation_subset

        start = int(eval_graph.node_slices[self.cfg.data.target_node_type][0])
        local = eval_graph.target_indices.cpu().long() - start
        val_mask = eval_graph.target_val_mask.cpu()
        ids = validation_subset(self.cfg.data.dataset_name.lower(), local[val_mask], self.cfg.seed)
        mask = torch.isin(local, ids) & val_mask
        if int(mask.sum()) != ids.numel():
            raise RuntimeError("the B1a subset ids are not all validation targets of this graph.")
        return mask.to(eval_graph.target_val_mask.device), ids

    def _run_b1a(self, graph, eval_graph, order, epoch_callback) -> None:
        from src.baselines.minibatch import _cpu_state, _subset_fields

        if self.cfg.checkpoint_metric.removeprefix("val_") != "macro_f1":
            raise ValueError("B1a selects by the validation-subset Macro-F1 (spec 1.26 §6); "
                             f"checkpoint_metric {self.cfg.checkpoint_metric!r} is not macro_f1.")
        period = self.cfg.data.eval_period
        subset_mask, subset_ids = self.validation_subset_mask(eval_graph)
        bad_epochs = 0
        last = self.cfg.epochs - 1
        best_subset, best_state = float("-inf"), None
        for epoch in range(self.cfg.epochs):
            train_metrics = self.train_epoch(graph, order, epoch)
            if epoch % period and epoch != last:
                continue
            if self.options.log_solver_stats:
                train_metrics.update(self._solver_summary())
            started = time.perf_counter()
            subset_metrics = self.evaluate_split(eval_graph, subset_mask)  # no test pass (B1a)
            if self.eval_draws > 1:  # card JE: logging only
                train_metrics["eval_seconds"] = time.perf_counter() - started
            self.logger.log(epoch, train_metrics, subset_metrics, {})
            self.checkpointer.save(model=self.model, optimizer=self.optimizer, epoch=epoch,
                                   tag="last", metrics=subset_metrics, metadata={"val": "b1a_subset"})
            if self.checkpointer.save_if_best(model=self.model, optimizer=self.optimizer,
                                              epoch=epoch, metrics=subset_metrics,
                                              metadata={"val": "b1a_subset"}):
                self._best_epoch = epoch
                bad_epochs = 0
                best_subset, best_state = subset_metrics["macro_f1"], _cpu_state(self.model)
            else:
                bad_epochs += self._bad_increment(period)
            if epoch_callback is not None:
                epoch_callback(epoch, train_metrics, subset_metrics, {})
            if bad_epochs >= self.cfg.early_stopping_patience:
                break
        if best_state is None:
            raise RuntimeError("mini-batch training produced no evaluated epoch.")
        self.model.load_state_dict(best_state)
        val_metrics = self.evaluate_split(eval_graph, eval_graph.target_val_mask)
        test_metrics = self.evaluate_split(eval_graph, eval_graph.target_test_mask)
        self._best_test_metrics = {
            "epoch": self._best_epoch, "best_epoch": self._best_epoch,
            "dataset": self.cfg.data.dataset_name,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
            **_subset_fields(subset_ids, best_subset)}
        with (self.cfg.exp_dir / "best_test_metrics.json").open("w", encoding="utf-8") as fh:
            json.dump(self._best_test_metrics, fh, indent=2)

    def _run(self, graph, eval_graph, order, epoch_callback) -> None:
        from src.evaluation.validation_subset import SUBSET_SIZES

        if self.cfg.data.dataset_name.lower() in SUBSET_SIZES:
            self._run_b1a(graph, eval_graph, order, epoch_callback)
            return
        period = self.cfg.data.eval_period
        bad_epochs = 0
        last = self.cfg.epochs - 1
        for epoch in range(self.cfg.epochs):
            train_metrics = self.train_epoch(graph, order, epoch)
            if epoch % period and epoch != last:
                continue
            if self.options.log_solver_stats:
                train_metrics.update(self._solver_summary())
            started = time.perf_counter()
            val_metrics = self.evaluate_split(eval_graph, eval_graph.target_val_mask)
            test_metrics = self.evaluate_split(eval_graph, eval_graph.target_test_mask)
            if self.eval_draws > 1:  # card JE: logging only
                train_metrics["eval_seconds"] = time.perf_counter() - started
            self.logger.log(epoch, train_metrics, val_metrics, test_metrics)
            self.checkpointer.save(model=self.model, optimizer=self.optimizer, epoch=epoch,
                                   tag="last", metrics=val_metrics, metadata={"test": test_metrics})
            if self.checkpointer.save_if_best(model=self.model, optimizer=self.optimizer,
                                              epoch=epoch, metrics=val_metrics,
                                              metadata={"test": test_metrics}):
                self._best_epoch = epoch
                bad_epochs = 0
                self._best_test_metrics = {
                    "epoch": epoch, "best_epoch": epoch,
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                    **{f"test_{k}": v for k, v in test_metrics.items()}}
            else:
                bad_epochs += self._bad_increment(period)
            if epoch_callback is not None:
                epoch_callback(epoch, train_metrics, val_metrics, test_metrics)
            if bad_epochs >= self.cfg.early_stopping_patience:
                break
        if self._best_test_metrics is not None:
            with (self.cfg.exp_dir / "best_test_metrics.json").open("w", encoding="utf-8") as fh:
                json.dump(self._best_test_metrics, fh, indent=2)


__all__ = ["MiniBatchNodeTrainer", "SEED_BATCHES", "SEED_EPOCHS", "TrainingOrder", "pass_seed",
           "steps_per_epoch", "training_draw_seed"]
