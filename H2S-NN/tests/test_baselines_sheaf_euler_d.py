"""Card 25 (spec 1.34 AH3): NSD and CSNN pass `orth: euler` to the vendor only with d <= 3 (their Euler branch asserts
2 <= d <= 3); otherwise the vendor default `householder`, stated on the record as `orth_effective`."""

from __future__ import annotations

import importlib
import unittest
from unittest import mock

import torch

from tests.test_baselines_h2gb_classa import _Params


class EulerMappingTests(unittest.TestCase):
    def _check(self, module_name: str) -> None:
        module = importlib.import_module(f"src.baselines.adapters.{module_name}")
        adapter = getattr(module, {"nsd": "NSDAdapter", "csnn": "CSNNAdapter"}[module_name])()
        for d, expected in ((4, "householder"), (3, "euler")):
            params = _Params(orth="euler", d=d)
            args = module._vendor_args(params, input_dim=4, output_dim=2, graph_size=2, device=torch.device("cpu"))
            self.assertEqual(args["orth"], expected)
            with mock.patch.object(type(adapter), "_fit_task", lambda self, *a, **k: {}):
                record = adapter.fit_task(None, params, task="node_classification", seed=0, device=torch.device("cpu"))
            self.assertEqual(record["orth_effective"], expected)

    def test_nsd(self) -> None:
        self._check("nsd")

    def test_csnn(self) -> None:
        self._check("csnn")


class NSDBundleEulerForwardTests(unittest.TestCase):
    def test_bundle_sheaf_euler_d4_forward(self) -> None:
        from src.baselines.adapters import nsd

        torch.manual_seed(0)
        params = _Params(hidden_channels=8, d=4, layers=1, dropout=0.0, sheaf_model="BundleSheaf", orth="euler")
        model = nsd.build_h2gb_model([3], 2, params, torch.device("cpu"))
        edge_index = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
        out = nsd.h2gb_forward(model, [torch.randn(4, 3)], edge_index, 4)
        self.assertEqual(tuple(out.shape), (4, 2))
        self.assertTrue(torch.isfinite(out).all().item())


if __name__ == "__main__":
    unittest.main()
