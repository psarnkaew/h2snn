"""Per-epoch time limit of a tuning trial (author, 2026-12-04; 1 h, lowered to 45 min on 2026-12-05).

A trial whose epoch takes longer than `EPOCH_TIME_LIMIT_S` (45 min) is cut at once and the sweep starts a new trial.
A cell whose every trial is cut is reported as OOT (out of time) by the status tooling; no trial of it has a score.

An epoch is measured from one report to the next (training steps plus the evaluation of that epoch), divided by the
epochs between the two reports (H2GB's loops report at every `eval_period`-th epoch, so the interval can span
several). The first interval starts when the fit starts, so a model's own preprocessing counts toward epoch 0.

Two checks, both raising :class:`EpochTimeLimitError` in the training thread:

* when a report arrives: the interval's per-epoch time exceeds the limit (the epoch finished, but too slowly);
* while an epoch runs: a watchdog thread sees no report for `limit * epochs_per_report` seconds and injects the error
  into the training thread (`PyThreadState_SetAsyncExc`, the mechanism W&B uses to stop a pruned trial). Python
  delivers it at the next bytecode, so a long native call ends first; a training step is a few hundred ms.

Limits (model-session review, 2026-12-04): a native call (CUDA or sparse op, long preprocessing) is cut only when it
returns, and a broad `except Exception` around training would swallow the injected error, so the job's `h_rt` stays
the hard fallback. A final seed that is cut is a failed seed (the launcher exits non-zero; no OOT, which is a tuning
outcome). A cell is OOT only when every attempt was cut (`wandb_campaign.all_attempts_cut`); a mix of cuts and other
failures is a plain failure.

The error is a failed trial like any other (spec v1.16 K5): nothing reaches the Bayesian search, and
`wandb_campaign.failure_details` names the condition `epoch_time_limit`.
"""

from __future__ import annotations

import ctypes
import threading
import time
from typing import Any

#: Author, 2026-12-04: "if one epoch takes more than 1 h, cut the trial and start a new one"; 2026-12-05: 45 min.
EPOCH_TIME_LIMIT_S = 2700.0

CONDITION = "epoch_time_limit"


class EpochTimeLimitError(RuntimeError):
    """One epoch of a trial exceeded the limit. Raised bare by the watchdog (injected exceptions carry no
    arguments); `EpochWatchdog.__exit__` fills `epoch`, `value` (seconds per epoch so far) and `limit`."""

    condition = CONDITION

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.epoch: int | None = None
        self.value: float | None = None
        self.limit: float = EPOCH_TIME_LIMIT_S


class EpochWatchdog:
    """Wraps a trial's per-epoch report; use as a context manager around the fit, in the training thread.

    ``epochs_per_report`` is how many epochs can pass between two reports (H2GB's `eval_period`, 1 elsewhere); the
    watchdog thread waits that many limits before it cuts an epoch that has not reported yet."""

    def __init__(self, report: Any, *, limit_s: float = EPOCH_TIME_LIMIT_S, epochs_per_report: int = 1,
                 poll_s: float = 10.0) -> None:
        self.report = report
        self.limit_s = float(limit_s)
        self.epochs_per_report = max(1, int(epochs_per_report))
        self.poll_s = float(poll_s)
        self.cut: tuple[int, float] | None = None  # (last reported epoch, seconds since its report) when the thread cut
        self._lock = threading.Lock()
        self._last_epoch = -1
        self._last_time = time.monotonic()
        self._finished = threading.Event()
        self._target = threading.get_ident()
        self._thread: threading.Thread | None = None

    def __call__(self, *, epoch: int, monitor: float, running_best: float, metrics: dict[str, float],
                 extra: dict[str, Any] | None = None, prefix: str = "val") -> None:
        from src.baselines.progress import report_epoch

        now = time.monotonic()
        with self._lock:
            per_epoch = (now - self._last_time) / max(1, int(epoch) - self._last_epoch)
            if per_epoch > self.limit_s:
                error = EpochTimeLimitError(f"epoch {epoch} took {per_epoch:.0f} s per epoch (limit {self.limit_s:.0f} s)")
                error.epoch, error.value, error.limit = int(epoch), per_epoch, self.limit_s
                raise error
            self._last_epoch, self._last_time = int(epoch), now
        report_epoch(self.report, epoch=epoch, monitor=monitor, running_best=running_best, metrics=metrics,
                     extra=extra, prefix=prefix)

    def __enter__(self) -> "EpochWatchdog":
        self._target = threading.get_ident()
        self._last_epoch, self._last_time = -1, time.monotonic()
        self._thread = threading.Thread(target=self._watch, name="epoch-watchdog", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        with self._lock:  # after this no injection can happen
            self._finished.set()
        if exc_type is not None and issubclass(exc_type, EpochTimeLimitError) and exc is not None and self.cut:
            exc.epoch, exc.value = self.cut[0] + 1, self.cut[1] / self.epochs_per_report
            exc.limit = self.limit_s
        return False

    def _watch(self) -> None:
        allowed = self.limit_s * self.epochs_per_report
        while not self._finished.wait(min(self.poll_s, allowed)):
            with self._lock:
                if self._finished.is_set():
                    return
                idle = time.monotonic() - self._last_time
                if idle > allowed:
                    self.cut = (self._last_epoch, idle)
                    ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(self._target),
                                                               ctypes.py_object(EpochTimeLimitError))
                    return


__all__ = ["CONDITION", "EPOCH_TIME_LIMIT_S", "EpochTimeLimitError", "EpochWatchdog"]
