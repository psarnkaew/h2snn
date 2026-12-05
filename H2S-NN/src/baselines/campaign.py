"""Running baseline cells: unit enumeration, sweeps, and multi-seed repeats.

The two entry scripts (``scripts/run_baseline_tuning.py`` and
``scripts/run_baseline_published.py``) are argument parsing and object construction only;
everything they do lives here, and the W&B orchestration itself is
:mod:`src.utils.wandb_campaign`, shared with the H2SNN campaign.

**A unit** is one tunable slot. What that means depends on the task:

**A unit** is one seed, for all three tasks. Five units per cell.

Graph classification follows HINPool (references/background/HINPOOL.pdf, hinpool/utils/utils.py:18-48):
a stratified 80/10/10 holdout redrawn per seed, rather than cross-validation. Each unit
is therefore a different stratified split *and* a different initialisation, which is
what their 'varied stratified splits and random seeds' describes.

Hyperparameters are selected per unit. At five units that is five sweeps per cell,
which is affordable; the repeated-CV script remains available as a secondary protocol.
"""

from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.baselines.budget import TASK_EPOCHS, batch_plan, record_budget
from src.baselines.epoch_limit import EpochWatchdog
from src.baselines.link_audit import record_link_split_overlap
from src.baselines.progress import EpochReport
from src.baselines.protocol import (
    GRAPH_CLASSIFICATION,
    LINK_PREDICTION,
    NODE_CLASSIFICATION,
    BaselineParams,
)
from src.baselines.registry import get_adapter, unsupported_reason
from src.baselines.runtime.dependencies import dgl_cuda_report, groups_for
from src.configs.config import default_eval_period
from src.utils.run_reports import default_monitor_for_task
from src.utils.wandb_campaign import CampaignUnit

#: Units per cell, for every task. Mirrors the dataset presets; kept here so unit
#: enumeration does not need to build a config just to count units.
DEFAULT_NUM_RUNS = 5


@dataclass(frozen=True, slots=True)
class Cell:
    """One (model, task, dataset) entry of the results table."""

    model: str
    task: str
    dataset: str

    @property
    def token(self) -> str:
        return f"{self.model}_{self.task}_{self.dataset}"


def build_units(
    task: str, *, base_seed: int = 42, num_runs: int = DEFAULT_NUM_RUNS
) -> list[CampaignUnit]:
    """Enumerate the tunable slots for one task: one per seed.

    Graph classification redraws its stratified 80/10/10 split from the seed, so a unit
    varies both the split and the initialisation there; node classification and link
    prediction hold a fixed benchmark split and vary only the initialisation.
    """

    return [
        CampaignUnit(
            run_index=index,
            num_runs=num_runs,
            seed=base_seed + index,
            label="run",
        )
        for index in range(num_runs)
    ]


def build_raw_base(
    cell: Cell,
    unit: CampaignUnit,
    *,
    device: str | None = None,
    epochs: int | None = None,
    patience: int | None = None,
) -> dict[str, Any]:
    """The JSON-serialisable description a worker needs to rebuild this trial.

    Deliberately small: model name, cell coordinates, the unit's split position, and the
    campaign-level execution settings. The bundle is rebuilt from it in the worker rather
    than pickled across the process boundary.

    ``device``, ``epochs``, and ``patience`` are the CLI's, and they must travel in here
    to have any effect: the worker is a *fresh process* that reads this payload out of a
    context file and never sees the parent's ``argparse.Namespace``. Leaving them out is
    how ``--device cpu`` came to be parsed and then ignored while the worker picked CUDA
    on its own, and how ``--epochs`` came to size the Hyperband bracket without changing
    how long anything actually trained.

    They are campaign-wide, applying to every model in the run, so an override cannot
    reintroduce the per-adapter budget asymmetry that :mod:`src.baselines.budget` exists
    to prevent.
    """

    payload: dict[str, Any] = {
        "model": cell.model,
        "task": cell.task,
        "dataset": cell.dataset,
        "seed": unit.seed,
        "run_index": unit.run_index,
    }
    if device is not None:
        payload["device"] = device
    if epochs is not None:
        payload["epochs"] = int(epochs)
    if patience is not None:
        payload["patience"] = int(patience)
    payload.update(unit.metadata)
    return payload


def resolve_device(raw_base: dict[str, Any]) -> Any:
    """The device this trial trains on: the campaign's ``--device``, else CUDA if present."""

    import torch

    requested = raw_base.get("device")
    if requested:
        return torch.device(str(requested))
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def budget_overrides(raw_base: dict[str, Any]) -> dict[str, Any]:
    """Campaign-level ``--epochs``/``--patience``, in the key names the budget reads."""

    overrides: dict[str, Any] = {}
    if raw_base.get("epochs") is not None:
        overrides["epochs"] = int(raw_base["epochs"])
    if raw_base.get("patience") is not None:
        overrides["early_stopping"] = int(raw_base["patience"])
    return overrides


def bundle_overrides(raw_base: dict[str, Any]) -> dict[str, Any]:
    """Extra config overrides for this unit.

    None are needed: every task derives its split position from ``run_index`` and
    ``seed``, which :func:`src.baselines.bundles.build_bundle` already takes directly.
    Kept as a seam because a secondary protocol (the repeated-CV script) does need to
    pin ``repetition_index``/``fold_index``.
    """

    return {}


#: B when a mini-batch cell's parameters carry none: the default of every `minibatch_plan(...)` call site.
DEFAULT_MINIBATCH_BATCH_SIZE = 256


def _with_batch_size(cell: Cell, overrides: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """`overrides` plus `data.batch_size` = the run's B when `cell` trains in mini-batches.

    The bundle is built from a validated TrainConfig, and a dataset whose node-classification mode is mini-batch
    (the H2GB datasets, MB1) requires `data.batch_size` there (`src/configs/config.py`, "data.batch_size (B) is
    required in mini-batch training"). The adapter reads B from the same parameter (`minibatch_plan`), so the
    bundle's configuration records the B the run trains with (dry run, card 1d H3b)."""

    if cell.task != NODE_CLASSIFICATION or batch_plan(cell.task, cell.dataset).mode != "minibatch":
        return overrides
    merged = copy.deepcopy(overrides)
    # card 8 C1: a published H2GB cell carries H2GB's key `train.batch_size`
    batch_size = params.get("batch_size", params.get("train.batch_size", DEFAULT_MINIBATCH_BATCH_SIZE))
    merged.setdefault("data", {})["batch_size"] = int(batch_size)
    return merged


def smallest_grid_point(spec: dict[str, Any]) -> Any:
    """The smallest point of one search axis (card 8 C5, probe lines): the minimum of a numeric value list (the first
    value of a categorical one), a distribution's `min`, a fixed `value`."""
    if "value" in spec:
        return spec["value"]
    if "values" in spec:
        values = list(spec["values"])
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)
        return min(values) if numeric else values[0]
    if "min" in spec:
        return spec["min"]
    raise ValueError(f"no smallest point for search axis {spec!r}")


def build_sweep_config(
    cell: Cell,
    *,
    monitor: str,
    n_trials: int,
    epochs: int,
    grid_point: str | None = None,
) -> dict[str, Any]:
    """Plain Bayes over the adapter's own search space (spec v1.15 §6 Tuning: no Hyperband or
    other early termination, the same N trials for every method; card Part M, M10).

    Same shape as the H2SNN campaign's sweeps, so the two sets of results are produced
    under the same optimiser. `epochs` is not used by the sweep (no early termination).
    """

    adapter = get_adapter(cell.model)
    parameters = copy.deepcopy(adapter.search_space(cell.task, cell.dataset))
    if not parameters:
        raise ValueError(f"{cell.token}: adapter returned an empty search space.")

    method = "bayes"
    if grid_point is not None:  # card 8 C5: a probe line fixes every axis at its smallest point (one grid trial)
        if grid_point != "min":
            raise ValueError(f"grid_point must be 'min', got {grid_point!r}.")
        parameters = {key: {"value": smallest_grid_point(spec)} for key, spec in parameters.items()}
        method = "grid"
    return {
        "name": f"{cell.token}_sweep",
        "method": method,
        "metric": {"name": f"best/{monitor.removeprefix('val_')}", "goal": "maximize"},
        "parameters": parameters,
    }


def fit_cell(
    raw_base: dict[str, Any],
    params: dict[str, Any],
    *,
    source: str,
    device: Any,
    report: EpochReport | None = None,
) -> dict[str, Any]:
    """Build the bundle for one unit and run the adapter on it.

    The single place a baseline is actually fitted, shared by the sweep worker and the
    published-parameter runner so the two cannot drift apart.

    ``report`` is the sweep's per-epoch callback (:mod:`src.baselines.progress`); the
    published runner passes ``None`` and trains silently.
    """

    from src.baselines.bundles import build_bundle

    cell = Cell(
        model=str(raw_base["model"]),
        task=str(raw_base["task"]),
        dataset=str(raw_base["dataset"]),
    )
    reason = unsupported_reason(cell.model, cell.task, cell.dataset)
    if reason:
        raise ValueError(f"{cell.token} is not a runnable cell: {reason}")

    # card 8 C1: a source's optimizer / scheduler / clipping / accumulation / LP step size only for published runs
    from src.baselines.published import refuse_source_schedule

    refuse_source_schedule(params, source)
    seed = int(raw_base["seed"])
    bundle = build_bundle(
        cell.task,
        cell.dataset,
        run_index=int(raw_base.get("run_index", 0)),
        seed=seed,
        overrides=_with_batch_size(cell, bundle_overrides(raw_base), params) or None,
    )
    adapter = get_adapter(cell.model)
    values = dict(params)
    # A published parameter set already carries the authors' own budget; overriding it
    # from the CLI would silently stop reproducing the number it exists to reproduce.
    if source != "published":
        values.update(budget_overrides(raw_base))
    from src.baselines.progress import StoppedEpoch

    stopped = StoppedEpoch(report)  # card 16 part 2: the epoch the run stopped at goes on the record
    # Author 2026-12-04: a tuned trial or final seed whose epoch takes over 45 min is cut (a failed trial,
    # condition `epoch_time_limit`); published-parameter runs are not trials and are not cut.
    watch = None if source == "published" else EpochWatchdog(
        stopped, epochs_per_report=default_eval_period(cell.dataset) if cell.task == NODE_CLASSIFICATION else 1)
    baseline_params = BaselineParams(values=values, source=source, report=watch or stopped)
    with watch or contextlib.nullcontext():
        record = adapter.fit_task(
            bundle,
            baseline_params,
            task=cell.task,
            seed=seed,
            device=device,
        )
    record.setdefault("model", cell.model)
    record.setdefault("dataset", cell.dataset)
    record.setdefault("task", cell.task)
    # The DGL-backed adapters route their device through `resolve_dgl_device`, which
    # returns CPU without raising when the installed DGL has no CUDA support. The run
    # then produces correct numbers on the wrong hardware, so the record has to say
    # which: a row that trained on CPU is not comparable on runtime to one beside it
    # that did not, and nothing else in the record distinguishes the two.
    record["device_requested"] = getattr(device, "type", str(device))
    if "dgl" in groups_for(cell.model, cell.task):
        record["dgl_cuda"] = float(dgl_cuda_report()[0])
    # Stamped centrally so every row of every table carries the budget it trained under,
    # and a reader can check that two rows in the same table got the same one.
    record_budget(record, cell.task, baseline_params)
    if stopped.epoch is not None:
        record.setdefault("stopped_epoch", float(stopped.epoch))
    if cell.task == LINK_PREDICTION:
        # HGB's split leaves part of each held-out set visible to the encoder; measured
        # here so the number is on the record rather than left to be discovered later.
        record_link_split_overlap(record, bundle.data)
    return record


def monitor_for(task: str) -> str:
    """``macro_f1`` for node and graph classification, ``auroc`` for link prediction."""

    return default_monitor_for_task(task)


def default_epochs(task: str) -> int:
    """Epoch budget per task, from the single budget table every adapter also reads.

    The value that actually reaches a training loop comes from
    :func:`src.baselines.budget.resolve_budget`; both read the protocol table (spec v1.15 §6).
    Sweeps no longer use it (plain Bayes, no Hyperband; Part M, M10).
    """

    if task not in TASK_EPOCHS:
        raise ValueError(f"Unsupported task {task!r}.")
    return TASK_EPOCHS[task]


def summarize_cell(
    records: list[dict[str, Any]], task: str, path: Path
) -> dict[str, Any]:
    """Aggregate one cell's unit records and write them alongside the summary.

    Mean and standard deviation over the five runs, for every task. Graph
    classification reported two standard deviations while it used repeated
    cross-validation; under HINPool's holdout there is no repetition structure to
    average over, so there is one.

    Graph classification reports **two** standard deviations, as TUDataset does
    (``gnn_evaluation.py`` returns ``s_1`` and ``s_2``): one over the five
    repetition-means, and one over all fifty individual runs. They answer different
    questions -- how much the protocol's outcome moves if you rerun it, versus how much a
    single fold varies -- and quoting only the first understates the spread. The other two
    tasks have no repetition structure, so they report the plain mean and standard
    deviation over seeds.
    """

    import json
    from src.utils.run_reports import report_metrics_for_task, summarize_records

    metrics = report_metrics_for_task(task)
    summary: dict[str, Any] = {
        "task": task,
        "num_units": len(records),
        "metrics": {},
    }

    # the same rule as H2S-NN's summaries: a metric without value (an empty LP test set) is
    # None with its reason, never a number (spec v1.16 K1)
    summary["metrics"] = summarize_records(records, metrics)
    # failed trials of this cell (method, dataset), over its units (spec v1.16 K5)
    summary["failed_trials"] = sum(int(record.get("failed_trials", 0)) for record in records)
    by_condition: dict[str, int] = {}
    for record in records:
        for condition, count in (record.get("failed_by_condition") or {}).items():
            by_condition[condition] = by_condition.get(condition, 0) + int(count)
    summary["failed_by_condition"] = dict(sorted(by_condition.items()))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "units": records}, handle, indent=2)
    return summary


def state_path_for(state_dir: Path, cell: Cell, unit: CampaignUnit) -> Path:
    return state_dir / cell.token / f"tuning_state_{unit.token}.json"


__all__ = [
    "Cell",
    "DEFAULT_NUM_RUNS",
    "budget_overrides",
    "build_raw_base",
    "build_sweep_config",
    "build_units",
    "bundle_overrides",
    "default_epochs",
    "fit_cell",
    "monitor_for",
    "resolve_device",
    "smallest_grid_point",
    "state_path_for",
    "summarize_cell",
]
