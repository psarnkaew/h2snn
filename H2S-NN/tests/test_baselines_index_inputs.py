"""Win-plan card A: a featureless type's node ids through `IndexLinear` equal the one-hot rows through `nn.Linear`
(the same output and the same weight gradients)."""

from __future__ import annotations

import unittest

import torch


class IndexLookupTests(unittest.TestCase):
    def test_lookup_equals_one_hot_product(self) -> None:
        from src.baselines.minibatch import accept_node_ids

        torch.manual_seed(0)
        count, width = 7, 5
        dense = torch.nn.ModuleDict({"fc_list": torch.nn.ModuleList([torch.nn.Linear(count, width)])})
        lookup = torch.nn.ModuleDict({"fc_list": torch.nn.ModuleList([torch.nn.Linear(count, width)])})
        lookup.load_state_dict(dense.state_dict())
        accept_node_ids(lookup)
        self.assertEqual(list(lookup.state_dict()), list(dense.state_dict()))
        ids = torch.tensor([4, 0, 6, 2])
        one_hot = torch.zeros(ids.numel(), count)
        one_hot[torch.arange(ids.numel()), ids] = 1.0
        out_dense = dense["fc_list"][0](one_hot)
        out_lookup = lookup["fc_list"][0](ids)
        torch.testing.assert_close(out_lookup, out_dense, atol=1e-6, rtol=0)
        upstream = torch.randn_like(out_dense)
        out_dense.backward(upstream)
        out_lookup.backward(upstream)
        for a, b in zip(lookup.parameters(), dense.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
