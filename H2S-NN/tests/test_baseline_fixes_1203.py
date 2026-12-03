"""Baseline fixes of 2026-12-03 (branch baseline-fixes): AI4 class-weighted loss on IEEE-CIS-G (known answer) and
card SI's vectorised NSD map index (same output as the vendor's per-edge loop)."""

import unittest

import torch
import torch.nn.functional as F


def _vendor_reference(edge_index, full_matrix=False):
    """NSD `lib/laplace.py:312-343`, the same logic (per-edge dict, last occurrence wins)."""
    edge_to_idx = {}
    for e in range(edge_index.size(1)):
        edge_to_idx[(int(edge_index[0, e]), int(edge_index[1, e]))] = e
    left, right, row, col = [], [], [], []
    for e in range(edge_index.size(1)):
        s, t = int(edge_index[0, e]), int(edge_index[1, e])
        if s < t or full_matrix:
            left.append(e)
            right.append(edge_to_idx[(t, s)])
            row.append(s)
            col.append(t)
    long = torch.long
    return (torch.vstack([torch.tensor(left, dtype=long), torch.tensor(right, dtype=long)]),
            torch.vstack([torch.tensor(row, dtype=long), torch.tensor(col, dtype=long)]))


class BaselineFixes1203Test(unittest.TestCase):
    def test_ai4_class_weighted_loss_known_answer(self):
        from src.baselines.minibatch import ClassWeightedFunctional, tuned_nc_criterion

        g = torch.Generator().manual_seed(0)
        logits = torch.randn(64, 2, generator=g)
        y = torch.randint(0, 2, (64,), generator=g)
        w = torch.tensor([1.0, 5.0])
        weighted = tuned_nc_criterion("ieee-cis-g", F.cross_entropy)
        self.assertTrue(torch.allclose(weighted(logits, y), F.nll_loss(F.log_softmax(logits, -1), y, weight=w)))
        self.assertFalse(torch.allclose(weighted(logits, y), F.cross_entropy(logits, y)))
        logp = F.log_softmax(logits, -1)
        self.assertTrue(torch.allclose(tuned_nc_criterion("ieee-cis-g", F.nll_loss)(logp, y),
                                       F.nll_loss(logp, y, weight=w)))
        self.assertIs(tuned_nc_criterion("pdns", F.cross_entropy), F.cross_entropy)  # other datasets: unchanged
        with self.assertRaises(ValueError):
            tuned_nc_criterion("ieee-cis-g", F.binary_cross_entropy_with_logits)
        proxy = ClassWeightedFunctional("ieee-cis-g")
        self.assertTrue(torch.allclose(proxy.cross_entropy(logits, y), weighted(logits, y)))
        self.assertIs(proxy.relu, F.relu)

    def test_si_vectorised_map_index_equals_vendor(self):
        from torch_geometric.utils import to_undirected

        from src.baselines.adapters._nsd_fast_index import compute_left_right_map_index

        g = torch.Generator().manual_seed(1)
        ei = torch.randint(0, 50, (2, 400), generator=g)
        ei = to_undirected(ei[:, ei[0] != ei[1]])
        ei = ei[:, torch.randperm(ei.size(1), generator=g)]  # unsorted, as a sampled batch
        for full in (True, False):
            expected = _vendor_reference(ei, full)
            got = compute_left_right_map_index(ei, full)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, got)), full)
        with self.assertRaises(KeyError):
            compute_left_right_map_index(torch.tensor([[0, 1], [1, 2]]), True)  # (2, 1) missing, as the vendor's dict

    def test_si_vectorised_map_index_equals_the_real_vendor_function(self):
        """Condition of the model-session review: compare with the vendor's own function, not a copy of its logic.
        Duplicated undirected pairs (every pair twice, both directions) keep the vendor's own asserts true and test
        'the last duplicate wins'."""
        from torch_geometric.utils import to_undirected

        from src.baselines.adapters._nsd_fast_index import compute_left_right_map_index
        from src.baselines.runtime import pushd_sys_path

        try:
            with pushd_sys_path("nsd"):
                from lib.laplace import compute_left_right_map_index as vendor  # type: ignore[import-not-found]
                if getattr(vendor, "__module__", "") != "lib.laplace":
                    self.skipTest("the vendor function is already replaced in this process")
                g = torch.Generator().manual_seed(2)
                ei = torch.randint(0, 60, (2, 500), generator=g)
                ei = to_undirected(ei[:, ei[0] != ei[1]])
                dup = torch.cat([ei, ei], dim=1)
                dup = dup[:, torch.randperm(dup.size(1), generator=g)]
                for graph in (ei, dup):
                    for full in (True, False):
                        want = vendor(graph, full_matrix=full)
                        got = compute_left_right_map_index(graph, full)
                        self.assertTrue(all(torch.equal(a, b) for a, b in zip(want, got)), (graph.size(1), full))
        except (FileNotFoundError, ImportError) as exc:
            self.skipTest(f"NSD vendor clone not available: {exc}")

    def test_ai4_criterion_identity_the_adapters_pass(self):
        """The loops gate on `criterion is F.cross_entropy / F.nll_loss`; the shared default must be that object."""
        from src.baselines.training import node_classification_criterion

        self.assertIs(node_classification_criterion(False), F.cross_entropy)


if __name__ == "__main__":
    unittest.main()
