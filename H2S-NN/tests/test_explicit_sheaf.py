"""Win-plan v5 (Step 3): three sanity tests of `propagation: explicit_anchored` on synthetic fixtures."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch

from tests.partMB_fixtures import restore_real_data, unreachable_real_data

GOLDEN_SCRIPT = Path(__file__).resolve().parents[2] / "docs" / "legacy_evidence" / "v3b_golden.py"


def setUpModule() -> None:
    unreachable_real_data()


def tearDownModule() -> None:
    restore_real_data()


def _golden():
    spec = importlib.util.spec_from_file_location("v3b_golden_explicit", GOLDEN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


GOLDEN = _golden()


def _model_keys(map_type: str, arm: str) -> dict:
    return {"propagation": "explicit_anchored", "explicit_map_type": map_type, "explicit_layers": 2,
            "arm": arm, "lp_shared_head": True, "d": 8}


def _nc(map_type: str, arm: str):
    from src.models.h2snn_model import build_model

    cfg = GOLDEN._config(model=_model_keys(map_type, arm))
    data = GOLDEN._nc_graph(cfg)
    torch.manual_seed(0)
    return cfg, data, build_model(cfg, data)


def _check_nc(test: unittest.TestCase, map_type: str, arm: str) -> None:
    _, data, model = _nc(map_type, arm)
    test.assertTrue(model.explicit and model.node_to_edge is None)
    model.train()
    logits = model(data, epoch=0).logits
    loss = torch.nn.functional.cross_entropy(logits[data.target_train_mask], data.target_y[data.target_train_mask])
    loss.backward()
    test.assertTrue(bool(torch.isfinite(loss)))
    grads = [p.grad for p in model.explicit_encoder.parameters() if p.grad is not None]
    test.assertTrue(grads and all(bool(torch.isfinite(g).all()) for g in grads))
    test.assertTrue(any(bool((g != 0).any()) for g in grads))
    model.eval()
    with torch.no_grad():
        test.assertTrue(bool(torch.isfinite(model(data, epoch=-1).logits).all()))
    scalars = model.explicit_encoder.learned_scalars()
    test.assertAlmostEqual(scalars["alpha"], 0.2, places=6)
    test.assertAlmostEqual(sum(scalars["beta"]), 1.0, places=6)


def _check_lp(test: unittest.TestCase, map_type: str, arm: str) -> None:
    from src.data.link_prediction_dataset import build_link_prediction_dataset
    from src.models.h2snn_model import build_link_prediction_model

    with tempfile.TemporaryDirectory() as tmp:
        GOLDEN._write_tiny_lastfm(Path(tmp))
        cfg = GOLDEN._config(model=_model_keys(map_type, arm),
                             data={"root": tmp, "wisp_walks_per_anchor": 4}, dataset="lastfm")
        data = build_link_prediction_dataset(cfg)
    torch.manual_seed(0)
    model = build_link_prediction_model(cfg, data)
    model.train()
    enc = model.encode(data.x, data.node_type, data.edge_index, data.edge_type, data.face_groups,
                       data.num_nodes, epoch=0)
    pos, neg = data.train_pos_edge_index, data.val_neg_edge_index
    scores = model.link_readout(enc.representation, torch.cat([pos, neg], dim=1), None)
    labels = torch.cat([torch.ones(pos.size(1)), torch.zeros(neg.size(1))]).to(scores.dtype)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, labels)
    loss.backward()
    test.assertTrue(bool(torch.isfinite(loss)))
    grads = [p.grad for p in model.explicit_encoder.parameters() if p.grad is not None]
    test.assertTrue(grads and all(bool(torch.isfinite(g).all()) for g in grads))
    model.eval()
    with torch.no_grad():
        enc = model.encode(data.x, data.node_type, data.edge_index, data.edge_type, data.face_groups,
                           data.num_nodes, epoch=-1)
    test.assertTrue(bool(torch.isfinite(enc.representation).all()))


class ExplicitSheafTests(unittest.TestCase):
    def test_diag_forward_backward_finite(self) -> None:
        for arm in ("full", "no_path_cells"):
            with self.subTest(task="nc", arm=arm):
                _check_nc(self, "diag", arm)
            with self.subTest(task="lp", arm=arm):
                _check_lp(self, "diag", arm)

    def test_general2_forward_backward_finite_and_inverse_sqrt(self) -> None:
        from src.models.explicit_sheaf import inverse_sqrt_spd2

        for arm in ("full", "no_path_cells"):
            with self.subTest(task="nc", arm=arm):
                _check_nc(self, "general2", arm)
            with self.subTest(task="lp", arm=arm):
                _check_lp(self, "general2", arm)
        g = torch.Generator().manual_seed(0)
        m = torch.randn(64, 2, 2, generator=g, dtype=torch.float64)
        a = m.transpose(-1, -2) @ m + 0.1 * torch.eye(2, dtype=torch.float64)  # SPD
        r = inverse_sqrt_spd2(a, eps=1e-4)
        torch.testing.assert_close(r @ a @ r, torch.eye(2, dtype=torch.float64).expand(64, 2, 2),
                                   atol=1e-5, rtol=0)

    def test_default_propagation_untouched(self) -> None:
        from src.configs.config import without_default_pack_keys
        from src.utils.misc import dataclass_to_dict

        cfg = GOLDEN._config(model={"d": 8})
        self.assertEqual(cfg.model.propagation, "anchored")
        self.assertEqual(cfg.model.v4_lean_keys_on(), ())
        payload = without_default_pack_keys(dataclass_to_dict(cfg))
        for key in ("explicit_map_type", "explicit_layers", "explicit_alpha_init", "explicit_layer_dropout"):
            self.assertNotIn(key, payload["model"])
        from src.models.h2snn_model import build_model

        data = GOLDEN._nc_graph(cfg)
        torch.manual_seed(0)
        model = build_model(cfg, data)
        names = [n for n, _ in model.named_parameters()]
        self.assertTrue(model.anchored and not model.explicit and model.explicit_encoder is None)
        self.assertIsNotNone(model.node_to_edge)
        self.assertFalse(any(n.startswith("explicit") for n in names))
        with self.assertRaises(ValueError):
            GOLDEN._config(model={"propagation": "explicit_anchored", "explicit_map_type": "general2", "d": 7})


if __name__ == "__main__":
    unittest.main()
