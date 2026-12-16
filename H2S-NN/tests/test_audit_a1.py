"""Audit card A1 (`docs/H2S-NN_audit_card_1.md`, author 2026-12-16): HetSheaf's H2GB chain keeps the features (no
`NormalizeFeatures`) while the HGB chain still normalises; `standardise_target_features` z-scores only the listed
(dataset, method) target type with training statistics. Minimal (author rule)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.test_baselines_hetsheaf import synthetic_hgb  # noqa: E402


def signed_graph():
    data = synthetic_hgb()
    data["paper"].x = data["paper"].x - 1.5  # signed, like H2GB's dense embeddings
    return data


class AuditA1Chains(unittest.TestCase):
    def test_h2gb_chain_keeps_features_hgb_chain_normalises(self) -> None:
        from src.baselines.adapters.hetsheaf import h2gb_chain, hgb_nc_transform

        original = signed_graph()["paper"].x.clone()
        kept = h2gb_chain()(signed_graph())["paper"].x
        self.assertTrue(torch.equal(kept[:, :original.size(1)], original))
        self.assertTrue(torch.equal(kept[:, original.size(1):], torch.ones(original.size(0), 1)))
        normalised = hgb_nc_transform()(signed_graph())["paper"].x
        self.assertTrue(torch.allclose(normalised.sum(dim=1), torch.ones(original.size(0))))


class AuditA1Standardise(unittest.TestCase):
    def test_train_statistics_target_only_listed_pairs(self) -> None:
        from src.baselines.minibatch import standardise_target_features

        data = signed_graph()
        author = data["author"].x.clone()
        self.assertTrue(standardise_target_features(data, "paper", "ieee-cis-g", "hetsheaf"))
        train = data["paper"].x[data["paper"].train_mask]
        self.assertTrue(torch.allclose(train.mean(dim=0), torch.zeros(train.size(1)), atol=1e-6))
        self.assertTrue(torch.allclose(train.std(dim=0), torch.ones(train.size(1)), atol=1e-5))
        self.assertTrue(torch.equal(data["author"].x, author))

        for dataset, method in (("ieee-cis-g", "hinormer"), ("oag-cs", "hetsheaf")):
            other = signed_graph()
            before = other["paper"].x.clone()
            self.assertFalse(standardise_target_features(other, "paper", dataset, method))
            self.assertTrue(torch.equal(other["paper"].x, before))


if __name__ == "__main__":
    unittest.main()
