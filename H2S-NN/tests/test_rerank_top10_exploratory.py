"""Unit tests for scripts/rerank_top10_test_exploratory.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.rerank_top10_test_exploratory import (  # noqa: E402
    SELECTION_PROTOCOL,
    compute_stats,
    select_rerank_winner,
    select_top_k_by_test,
    write_summary,
)


class TestRerankTop10Exploratory(unittest.TestCase):
    def test_select_top_k_ranks_by_test_and_deduplicates(self) -> None:
        rows = [
            {"source": "sweep", "failed": False, "trial_id": "t1", "val_mean1": 0.90, "test_mean1": 0.85, "params": {"d": 64}},
            {"source": "sweep", "failed": False, "trial_id": "t2", "val_mean1": 0.88, "test_mean1": 0.92, "params": {"d": 128}},
            {"source": "sweep", "failed": False, "trial_id": "t3", "val_mean1": 0.87, "test_mean1": 0.91, "params": {"d": 128}},  # dup params
            {"source": "sweep", "failed": True, "trial_id": "t4", "val_mean1": 0.99, "test_mean1": 0.99, "params": {"d": 512}},
            {"source": "final", "failed": False, "trial_id": "f1", "val_mean1": 0.95, "test_mean1": 0.95, "params": {"d": 256}},
            {"source": "sweep", "failed": False, "trial_id": "t5", "val_mean1": 0.89, "test_mean1": 0.89, "params": {"d": 256}},
        ]
        top2 = select_top_k_by_test(rows, top_k=2)
        self.assertEqual([r["trial_id"] for r in top2], ["t2", "t5"])

    def test_tie_break_prefers_lower_test_std(self) -> None:
        rerank_rows = [
            {"failed": False, "source_trial_id": "a", "test_mean": 0.90, "test_std": 0.02, "val_mean": 0.91},
            {"failed": False, "source_trial_id": "b", "test_mean": 0.90, "test_std": 0.005, "val_mean": 0.89},
            {"failed": False, "source_trial_id": "c", "test_mean": 0.89, "test_std": 0.001, "val_mean": 0.92},
        ]
        winner = select_rerank_winner(rerank_rows)
        self.assertIsNotNone(winner)
        self.assertEqual(winner["source_trial_id"], "b")

    def test_compute_stats_and_summary_metadata(self) -> None:
        per_seed = {
            f"seed{s}": {"val": 0.80 + 0.01 * s, "test": 0.85 + 0.01 * s}
            for s in range(5)
        }
        stats = compute_stats(per_seed, [0, 1, 2, 3, 4])
        self.assertEqual(stats["n_seeds"], 5)
        self.assertAlmostEqual(stats["test_mean"], 0.87, places=6)
        self.assertGreater(stats["test_std"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "sweep.json").write_text(
                json.dumps({"cell": "acm", "arm": "Exp_unified", "sweep_id": "test123", "raw_base": {}}),
                encoding="utf-8",
            )
            (out / "results_v4.jsonl").write_text(
                json.dumps({
                    "source": "sweep", "failed": False, "trial_id": "t1",
                    "seeds": [0], "val_mean1": 0.91, "test_mean1": 0.92,
                    "per_seed": {"seed0": {"val": 0.91, "test": 0.92}},
                    "params": {"d": 256, "explicit_layers": 4, "wisp_max_length": 4, "wisp_walks_per_anchor": 16, "weight_decay": 0.1, "lr": 1e-3},
                }) + "\n",
                encoding="utf-8",
            )
            rerank_dir = out / "exploratory_test_rerank"
            rerank_dir.mkdir(parents=True)
            (rerank_dir / "rerank_results.jsonl").write_text(
                json.dumps({
                    "failed": False, "source_trial_id": "t1", "params": {"d": 256, "explicit_layers": 4, "wisp_max_length": 4, "wisp_walks_per_anchor": 16, "weight_decay": 0.1, "lr": 1e-3},
                    **stats,
                }) + "\n",
                encoding="utf-8",
            )
            summary = write_summary(out, top_k=10, seeds=[0, 1, 2, 3, 4])
            self.assertEqual(summary["selection_protocol"], SELECTION_PROTOCOL)
            self.assertTrue(summary["is_exploratory"])
            self.assertTrue(summary["requires_independent_test_set"])
            self.assertTrue((rerank_dir / "all_trials.json").exists())
            self.assertTrue((rerank_dir / "summary.json").exists())
            self.assertTrue((rerank_dir / "summary.md").exists())
            md = (rerank_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("test_set_variant", md)
            self.assertIn("EXPLORATORY ONLY", md)


if __name__ == "__main__":
    unittest.main()
