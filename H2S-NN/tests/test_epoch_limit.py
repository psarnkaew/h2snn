"""Epoch time limit of a tuning trial (author, 2026-12-04): a trial whose epoch takes over the limit is cut."""

import time
import unittest
from unittest import mock

from src.baselines import epoch_limit
from src.baselines.epoch_limit import EpochTimeLimitError, EpochWatchdog
from src.utils.wandb_campaign import EPOCH_TIME_LIMIT, all_attempts_cut, count_failures, failure_details


def _report(watch, epoch):
    watch(epoch=epoch, monitor=0.5, running_best=0.5, metrics={"macro_f1": 0.5})


class EpochLimitTest(unittest.TestCase):
    def test_slow_epoch_is_cut_when_its_report_arrives(self):
        seen = []
        watch = EpochWatchdog(lambda **kw: seen.append(kw["epoch"]), limit_s=100.0)
        with watch:
            _report(watch, 0)  # fast: fine
            watch._last_time -= 300.0  # the next epoch "took" 300 s
            with self.assertRaises(EpochTimeLimitError) as ctx:
                _report(watch, 1)
        self.assertEqual(seen, [0])
        self.assertEqual(failure_details(ctx.exception)["condition"], EPOCH_TIME_LIMIT)
        self.assertEqual(ctx.exception.epoch, 1)

    def test_reports_spanning_several_epochs_are_divided(self):
        watch = EpochWatchdog(lambda **kw: None, limit_s=100.0, epochs_per_report=4)
        with watch:
            _report(watch, 0)
            watch._last_time -= 300.0
            _report(watch, 4)  # 300 s for 4 epochs: 75 s per epoch, inside the limit

    def test_watchdog_cuts_an_epoch_that_never_reports(self):
        watch = EpochWatchdog(lambda **kw: None, limit_s=0.2, poll_s=0.05)
        with self.assertRaises(EpochTimeLimitError) as ctx:
            with watch:
                deadline = time.time() + 5
                while time.time() < deadline:
                    time.sleep(0.01)
        self.assertEqual(ctx.exception.epoch, 0)
        self.assertEqual(failure_details(ctx.exception)["limit"], 0.2)

    def test_fast_fit_is_left_alone(self):
        with EpochWatchdog(lambda **kw: None, limit_s=5.0, poll_s=0.05) as watch:
            _report(watch, 0)
        time.sleep(0.2)  # the thread has ended; nothing is injected after the fit returned
        self.assertEqual(EPOCH_TIME_LIMIT, epoch_limit.CONDITION)

    def test_oot_only_when_every_attempt_was_cut(self):
        cut = {"attempt_index": 0, "failure": {"condition": EPOCH_TIME_LIMIT, "value": 4000.0, "limit": 3600.0, "epoch": 1}}
        other = {"attempt_index": 1, "error": "OutOfMemoryError"}  # no named condition
        self.assertTrue(all_attempts_cut([cut, dict(cut, attempt_index=2)]))
        self.assertFalse(all_attempts_cut([cut, other]))  # mixed: a plain failure, not OOT
        self.assertFalse(all_attempts_cut([]))  # no failed attempt at all
        self.assertEqual(count_failures([cut, other]), {EPOCH_TIME_LIMIT: 1, "other": 1})

    def test_failure_crosses_the_worker_boundary_as_a_named_condition(self):
        error = EpochTimeLimitError("slow")
        error.epoch, error.value = 2, 4000.0
        # the worker writes `failure_details(exc)` into its status file; the parent copies it into state["failures"]
        from src.utils.wandb_campaign import record_failed_attempt
        state = {}
        record_failed_attempt(state, {"attempt_index": 0}, {"failure": failure_details(error)})
        self.assertTrue(all_attempts_cut(state["failures"]))
        self.assertEqual(state["failed_by_condition"], {EPOCH_TIME_LIMIT: 1})


if __name__ == "__main__":
    unittest.main()
