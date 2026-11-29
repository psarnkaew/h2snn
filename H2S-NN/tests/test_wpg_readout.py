"""Win-plan card G (multi-scale readout, `model.readout_mode`): one shape/equality test per option.

- default `x_star`: no new parameter, same parameters and same output as before (bit-identical);
- G1 `concat` = [x*, h0] (2d head input); G1 `attention`: convex per-node mix of x* and h0;
- G2 `residual`: alpha = sigmoid(0) = 0.5 per node type at init, head input 0.5 (h0 + x*);
- G3 `relation_attention`: the contributions sum to x* - h0 (up to the solver tolerance), and with a
  zero scorer (uniform weights) the head input equals x*.
"""

from __future__ import annotations

import unittest

import torch

from tests.test_td1_maps import _acm, _config, _model


def _encode(model, data):
    model.eval()
    with torch.no_grad():
        return model.encode(data.x, data.node_type, data.edge_index, data.edge_type,
                            data.face_groups, data.num_nodes)


class ReadoutModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = _acm(_config())

    def test_default_is_bit_identical(self) -> None:
        base = _model(_config(), self.data)
        explicit = _model(_config(model={"readout_mode": "x_star"}), self.data)
        self.assertIsNone(base.readout_attention)
        self.assertIsNone(base.readout_alpha_logit)
        names = [n for n, _ in base.named_parameters()]
        self.assertEqual(names, [n for n, _ in explicit.named_parameters()])
        for (_, p), (_, q) in zip(base.named_parameters(), explicit.named_parameters()):
            self.assertTrue(torch.equal(p, q))
        enc = _encode(base, self.data)
        self.assertTrue(torch.equal(enc.representation, enc.x_star))
        with self.assertRaises(ValueError):
            _config(model={"readout_mode": "nope"})
        with self.assertRaises(ValueError):
            _model(_config(model={"readout_mode": "residual"}, ablation={"ego_head": True}), self.data)

    def test_G1_concat_and_attention(self) -> None:
        cat = _model(_config(model={"readout_mode": "concat"}), self.data)
        self.assertEqual(cat.readout[0].in_features, 2 * cat.d)
        enc = _encode(cat, self.data)
        self.assertTrue(torch.equal(enc.representation, torch.cat([enc.x_star, enc.h0], -1)))
        att = _model(_config(model={"readout_mode": "attention"}), self.data)
        self.assertEqual(att.readout[0].in_features, att.d)
        enc = _encode(att, self.data)
        with torch.no_grad():
            w = att.readout_attention(torch.stack([enc.x_star, enc.h0]))
        self.assertEqual(tuple(w.shape), (2, self.data.num_nodes))
        self.assertTrue(torch.allclose(enc.representation, w[0, :, None] * enc.x_star
                                       + w[1, :, None] * enc.h0))

    def test_G2_residual_alpha_starts_at_half(self) -> None:
        res = _model(_config(model={"readout_mode": "residual"}), self.data)
        alpha = res.readout_alpha()
        self.assertEqual(alpha.numel(), len(self.data.node_type_names))
        self.assertTrue(torch.equal(alpha, torch.full_like(alpha, 0.5)))
        self.assertTrue(any(p is res.readout_alpha_logit for p in res.scalar_parameters()))
        enc = _encode(res, self.data)
        self.assertTrue(torch.allclose(enc.representation, 0.5 * (enc.h0 + enc.x_star)))

    def test_G3_contributions_sum_to_x_star(self) -> None:
        cfg = _config(model={"readout_mode": "relation_attention", "solver_tolerance": 1e-6,
                             "solver_max_iterations": 1000})
        rel = _model(cfg, self.data)
        with torch.no_grad():  # zero scorer: uniform weights 1/K, so the head input is x*
            rel.readout_attention.score[-1].weight.zero_()
        enc = _encode(rel, self.data)
        scale = float(enc.x_star.abs().max())
        self.assertLess(float((enc.representation - enc.x_star).abs().max()), 1e-3 * scale)
        self.assertGreater(float((enc.x_star - enc.h0).abs().max()), 1e-3 * scale)


if __name__ == "__main__":
    unittest.main()
