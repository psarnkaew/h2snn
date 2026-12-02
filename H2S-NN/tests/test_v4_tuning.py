"""Card V4 Stage 1b §1: the tuner's objective reads validation, never test."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_h2snn_v4_tuning import OBJECTIVE, TEST_MEAN, read_run, select_best, trial_means


class ObjectiveReadsValidationTests(unittest.TestCase):
    def _run(self, root: Path, name: str, metrics: dict) -> Path:
        d = root / name
        d.mkdir()
        (d / "best_test_metrics.json").write_text(json.dumps(metrics))
        return d

    def test_objective_is_the_validation_mean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nc = [self._run(root, f"nc{s}", {"best_epoch": 3, "val_macro_f1": 0.5, "val_smoothed_score": 0.6 + s / 100,
                                             "test_macro_f1": 0.9}) for s in range(3)]
            lp = [self._run(root, f"lp{s}", {"best_epoch": 3, "val_auroc": 0.7, "val_loss": 0.4,
                                             "test_random_auroc": 0.95}) for s in range(3)]
            per_nc = {f"seed{s}": read_run(d) for s, d in enumerate(nc)}
            per_lp = {f"seed{s}": read_run(d) for s, d in enumerate(lp)}
        # one trial = the seed-0 run (2026-12-02 revision): its validation score is the objective
        means_nc, means_lp = trial_means({"seed0": per_nc["seed0"]}), trial_means({"seed0": per_lp["seed0"]})
        self.assertAlmostEqual(means_nc[OBJECTIVE], 0.60)   # val_smoothed_score, not test_macro_f1
        self.assertAlmostEqual(means_nc[TEST_MEAN], 0.9)
        self.assertAlmostEqual(means_lp[OBJECTIVE], 0.7)    # val_auroc, not test_random_auroc
        self.assertAlmostEqual(means_lp[TEST_MEAN], 0.95)
        self.assertAlmostEqual(trial_means(per_nc)["val_mean3"], 0.61)  # the 5-seed confirmation mean reads val too
        rows = [{"trial_id": "a", OBJECTIVE: 0.6, TEST_MEAN: 0.99}, {"trial_id": "b", OBJECTIVE: 0.7, TEST_MEAN: 0.1},
                {"trial_id": "c", "failed": True}, {"trial_id": "f", "source": "final", OBJECTIVE: 0.9}]
        self.assertEqual(select_best(rows)["trial_id"], "b")


if __name__ == "__main__":
    unittest.main()
