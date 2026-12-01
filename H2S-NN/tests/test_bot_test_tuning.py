"""Win-plan card BOT: the trial objective is the mean of the 3 runs' test Macro-F1 at their val-selected epochs."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from scripts.run_h2snn_test_tuning import (OBJECTIVE, VAL_MEAN, append_result, build_sweep_config, read_results,
                                           run_trial, select_best)

BASE = Path(__file__).resolve().parents[1] / "configs" / "experiments" / "acm_h2snn_c23.yaml"

# per seed: (val-selected epoch's record) as the trainer writes best_test_metrics.json
RECORDS = {0: {"best_epoch": 12, "val_macro_f1": 0.90, "val_smoothed_score": 0.89, "test_macro_f1": 0.91},
           1: {"best_epoch": 30, "val_macro_f1": 0.94, "val_smoothed_score": 0.93, "test_macro_f1": 0.92},
           2: {"best_epoch": 7, "val_macro_f1": 0.92, "val_smoothed_score": 0.92, "test_macro_f1": 0.96}}


class _Done:
    def wait(self) -> int:
        return 0


def _stub_launch(cfg_path: Path, log_path: Path, threads: int) -> _Done:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    (cfg_path.parent / "best_test_metrics.json").write_text(json.dumps(RECORDS[cfg["seed"]]), encoding="utf-8")
    log_path.write_text("", encoding="utf-8")
    return _Done()


class BotObjectiveTest(unittest.TestCase):
    def test_objective_is_mean_of_val_selected_test_scores(self) -> None:
        raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rec = run_trial(raw, {"d": 32, "lr": 1e-3, "label_input_hops": 1}, cell="acm", trial_id="t0", out=out,
                            launch=_stub_launch)
            self.assertFalse(rec["failed"], rec.get("error"))
            self.assertAlmostEqual(rec[OBJECTIVE], (0.91 + 0.92 + 0.96) / 3)
            self.assertAlmostEqual(rec[VAL_MEAN], (0.89 + 0.93 + 0.92) / 3)  # the val selection (smoothed) score
            self.assertEqual(rec["config"]["model"]["d"], 32)
            append_result(out / "results_bot.jsonl", rec)
            append_result(out / "results_bot.jsonl", {**rec, "trial_id": "t1", OBJECTIVE: 0.5, VAL_MEAN: 0.99})
            rows = read_results(out)
            self.assertEqual(select_best(rows, "test-selected")["trial_id"], "t0")
            self.assertEqual(select_best(rows, "val-selected")["trial_id"], "t1")

    def test_invalid_combination_is_a_recorded_failure(self) -> None:
        raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            rec = run_trial(raw, {"label_input_hops": 5}, cell="acm", trial_id="bad", out=Path(tmp),
                            launch=_stub_launch)
            self.assertTrue(rec["failed"])
        self.assertEqual(build_sweep_config("dblp", "x")["parameters"]["label_input_hops"]["values"], [0, 2])
        self.assertNotIn("multilabel_loss", build_sweep_config("imdb", "x")["parameters"])
        self.assertEqual(build_sweep_config("imdb", "x", ncl=True)["parameters"]["multilabel_loss"]["values"],
                         ["bce", "bce_posweight"])


if __name__ == "__main__":
    unittest.main()
