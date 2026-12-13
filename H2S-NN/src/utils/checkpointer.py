from __future__ import annotations

from pathlib import Path
from typing import Any
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True, slots=True)
class CheckpointLoadResult:
    metrics: dict[str, float]
    epoch: int
    metadata: dict[str, Any]


class Checkpointer:
    def __init__(
        self,
        exp_dir: Path,
        metric: str,
        mode: str,
        tie_break_metric: str | None = None,
        tie_break_mode: str = "min",
        tie_eps: float = 1e-12,
    ) -> None:
        self.ckpt_dir = exp_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.metric = metric
        self.mode = mode
        if mode not in {"min", "max"}:
            raise ValueError("mode must be either 'min' or 'max'.")
        if tie_break_mode not in {"min", "max"}:
            raise ValueError("tie_break_mode must be either 'min' or 'max'.")
        self.tie_break_metric = tie_break_metric
        self.tie_break_mode = tie_break_mode
        self.tie_eps = float(tie_eps)
        self.best_score = float("inf") if mode == "min" else float("-inf")
        self.best_tie_score = float("inf") if tie_break_mode == "min" else float("-inf")

    def _is_better_tie(self, new_tie: float) -> bool:
        if self.tie_break_mode == "min":
            return new_tie < self.best_tie_score - self.tie_eps
        return new_tie > self.best_tie_score + self.tie_eps

    def _is_better(self, new_score: float, new_tie: float | None = None) -> bool:
        if self.tie_break_metric is None:
            if self.mode == "min":
                return new_score < self.best_score
            return new_score > self.best_score
        if self.mode == "min":
            if new_score < self.best_score - self.tie_eps:
                return True
            if abs(new_score - self.best_score) <= self.tie_eps and new_tie is not None:
                return self._is_better_tie(new_tie)
            return False
        if new_score > self.best_score + self.tie_eps:
            return True
        if abs(new_score - self.best_score) <= self.tie_eps and new_tie is not None:
            return self._is_better_tie(new_tie)
        return False

    def _extract_metric(self, metrics: dict[str, float], name: str) -> float:
        if name in metrics:
            return float(metrics[name])
        shortened = name.removeprefix("val_")
        if shortened in metrics:
            return float(metrics[shortened])
        raise KeyError(f"Metric '{name}' not found in checkpoint payload.")

    def _extract_score(self, metrics: dict[str, float]) -> float:
        return self._extract_metric(metrics, self.metric)

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        tag: str,
        metrics: dict[str, float],
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        payload = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "metadata": metadata or {},
        }
        path = self.ckpt_dir / f"{tag}.pt"
        torch.save(payload, path)
        return path

    def load(self, model: nn.Module, tag: str = "best") -> CheckpointLoadResult:
        """Restore weights; the strict `load_state_dict` rejects checkpoints of other models."""
        path = self.ckpt_dir / f"{tag}.pt"
        payload = torch.load(path, map_location="cpu")
        model.load_state_dict(payload["state_dict"])
        return CheckpointLoadResult(
            metrics=payload["metrics"],
            epoch=int(payload.get("epoch", -1)),
            metadata=dict(payload.get("metadata", {})),
        )

    def save_if_best(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: dict[str, float],
        metadata: dict[str, Any] | None = None,
        score: float | None = None,
        tie_score: float | None = None,
    ) -> bool:
        """Save `best.pt` if the score beats the best so far. `score` (card 23 C6: the smoothed
        selection score) replaces the metric read from `metrics`; None = that metric.
        When `tie_break_metric` is set, exact ties on `score` are broken deterministically."""
        score = self._extract_score(metrics) if score is None else float(score)
        resolved_tie: float | None = None
        if self.tie_break_metric is not None:
            resolved_tie = (
                self._extract_metric(metrics, self.tie_break_metric)
                if tie_score is None
                else float(tie_score)
            )
        if self._is_better(score, resolved_tie):
            self.best_score = score
            if resolved_tie is not None:
                self.best_tie_score = resolved_tie
            self.save(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                tag="best",
                metrics=metrics,
                metadata=metadata,
            )
            return True
        return False
