"""Audit card A3 (`docs/H2S-NN_audit_card_3.md`, author 2026-12-16): MAGNN's evaluation scores positives and
negatives in mixed chunks. A scorer that depends on its call's mean separates identical pairs when the two sets are
scored apart (AUROC 1.0) and not when they are mixed; a batch-independent scorer gives the same scores either way.
Minimal (author rule)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def independent_scorer(edges, relation, exclude):
    return torch.sin(edges[0].float() * 0.37 + edges[1].float())


def batch_mean_scorer(edges, relation, exclude):
    """A tiny per-pair term plus minus the call's mean endpoint gap (MAGNN-like: the score depends on the other pairs
    of the call, not on the pair's label)."""
    return 1e-3 * independent_scorer(edges, relation, exclude) - (edges[1] - edges[0]).float().mean()


class AuditA3Mixed(unittest.TestCase):
    def test_batch_mean_artefact_removed_and_independent_scores_equal(self) -> None:
        from src.baselines.training import mixed_scores

        src = torch.arange(400)
        pos, neg = torch.stack([src, src + 1]), torch.stack([src, src + 50])  # gap 1 vs gap 50 per set
        rel = torch.zeros(400, dtype=torch.long)
        labels = np.r_[np.ones(400), np.zeros(400)]
        separate = torch.cat([batch_mean_scorer(pos, rel, None), batch_mean_scorer(neg, rel, None)])
        self.assertEqual(roc_auc_score(labels, separate.numpy()), 1.0)
        state = torch.get_rng_state()
        p, n = mixed_scores(batch_mean_scorer, pos, rel, neg, rel, chunk=64)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertLess(abs(roc_auc_score(labels, torch.cat([p, n]).numpy()) - 0.5), 0.1)

        p, n = mixed_scores(independent_scorer, pos, rel, neg, rel, chunk=64)
        self.assertTrue(torch.equal(p, independent_scorer(pos, rel, None)))
        self.assertTrue(torch.equal(n, independent_scorer(neg, rel, None)))


if __name__ == "__main__":
    unittest.main()
