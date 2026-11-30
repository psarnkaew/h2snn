"""Win-plan card F (capacity): the options are off by default and bit-identical; F2 with k = 1 is the
current model; the on settings build and train."""

from __future__ import annotations

import tempfile
import unittest

import torch

from tests.test_card23 import _build, _raw

OFF = {"sheaf_channels": 1, "classifier_layers": 2, "encoder_layers": 1}


def _logits(model, data):
    model.eval()
    model._warm_start = None
    with torch.no_grad():
        return model(data.to("cpu"), epoch=-1).logits


class CapacityDefaultTests(unittest.TestCase):
    def test_default_and_explicit_off_are_the_same_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, data, default = _build(_raw(), tmp)
            _, _, explicit = _build(_raw(model=OFF), tmp)
        self.assertEqual(len(default.channel_sheaves), 0)
        self.assertIsNone(default.node_encoder.second_layer)
        self.assertEqual(len(default.readout), 4)
        a, b = default.state_dict(), explicit.state_dict()
        self.assertEqual(list(a), list(b))
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)
        self.assertTrue(torch.equal(_logits(default, data), _logits(explicit, data)))


class CapacityOnTests(unittest.TestCase):
    def test_on_settings_forward_and_backward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, data, model = _build(_raw(model={"sheaf_channels": 2, "classifier_layers": 3,
                                                "encoder_layers": 2}), tmp)
        self.assertEqual(len(model.channel_sheaves), 1)
        self.assertEqual(model.node_to_edge.d, 4)
        model.train()
        out = model(data.to("cpu"), epoch=0)
        out.logits.sum().backward()
        extra = model.channel_sheaves[0].edge_mlp[0].weight
        self.assertIsNotNone(extra.grad)
        self.assertGreater(float(extra.grad.abs().sum()), 0.0)

    def test_k_must_divide_d(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            _build(_raw(model={"sheaf_channels": 3}), tmp)


if __name__ == "__main__":
    unittest.main()
