"""Card V4-S (`model.featureless_init: structural_d3`), minimal tests on synthetic fixtures:
the feature width per type, one finite forward/backward on NC and on LP, and the LP leak test (the features are
those of the training message graph; adding or removing held-out edges changes none). Defaults: covered by
`test_v3b_golden`, the mb0 compare and the same-node state cross-check (card V4-diag Phase 2)."""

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
    spec = importlib.util.spec_from_file_location("v3b_golden_v4s", GOLDEN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


GOLDEN = _golden()
KEYS = {"featureless_init": "structural_d3"}


class StructuralNCTests(unittest.TestCase):
    def test_width_and_finite_forward_backward(self) -> None:
        from src.data.featureless_features import structural_dim
        from src.models.h2snn_model import build_model

        cfg = GOLDEN._config(model=KEYS)
        data = GOLDEN._nc_graph(cfg)
        torch.manual_seed(0)
        model = build_model(cfg, data)
        width = structural_dim(model.num_relations, model.num_node_types)
        term = 3  # the featureless type of the fixture
        self.assertEqual(model.node_encoder.encoders[term][0].in_features, width)
        self.assertFalse(any(isinstance(m, torch.nn.Embedding) for m in model.node_encoder.identity_embeddings.modules()))
        model.train()
        logits = model(data, epoch=0).logits
        loss = torch.nn.functional.cross_entropy(logits[data.target_train_mask], data.target_y[data.target_train_mask])
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None))
        self.assertEqual(tuple(model._structural_inputs().shape), (data.num_nodes, width))


class StructuralLPTests(unittest.TestCase):
    def _data(self):
        from src.data.link_prediction_dataset import build_link_prediction_dataset

        from src.data.data_layout import lp_root

        with tempfile.TemporaryDirectory() as tmp:
            GOLDEN._write_tiny_lastfm(Path(tmp))
            node = lp_root(Path(tmp)) / "LastFM" / "node.dat"  # tags (type 2) made featureless
            rows = [line.split("\t") for line in node.read_text().splitlines()]
            node.write_text("\n".join("\t".join(r[:3]) if r[2] == "2" else "\t".join(r) for r in rows) + "\n")
            cfg = GOLDEN._config(model=KEYS, data={"root": tmp, "wisp_walks_per_anchor": 4}, dataset="lastfm")
            return cfg, build_link_prediction_dataset(cfg)

    def test_lp_finite_and_no_leak(self) -> None:
        from src.data.featureless_features import structural_features
        from src.models.h2snn_model import build_link_prediction_model

        cfg, data = self._data()
        torch.manual_seed(0)
        model = build_link_prediction_model(cfg, data)
        self.assertEqual(dict(data.feature_dims)["tag"], 0)
        model.train()
        enc = model.encode(data.x, data.node_type, data.edge_index, data.edge_type, data.face_groups, data.num_nodes,
                           epoch=0)
        pos, neg = data.train_pos_edge_index, data.val_neg_edge_index
        s = model.link_readout(enc.representation, torch.cat([pos, neg], dim=1), None)
        labels = torch.cat([torch.ones(pos.size(1)), torch.zeros(neg.size(1))]).to(s.dtype)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(s, labels)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        # leak test: the model's features are those of the message graph alone ...
        used = model._structural_inputs()
        def feats(edge_index, edge_type):
            return torch.from_numpy(structural_features(edge_index, edge_type, model.num_relations,
                                                        data.node_type, model.num_node_types))
        self.assertTrue(torch.equal(used, feats(data.edge_index, data.edge_type)))
        # ... no held-out positive is in it, and adding the held-out edges would change them
        message = set(map(tuple, data.edge_index.t().tolist())) | set(map(tuple, data.edge_index.flip(0).t().tolist()))
        held = torch.cat([data.val_pos_edge_index, data.test_pos_edge_index], dim=1)
        self.assertFalse(any(tuple(e) in message for e in held.t().tolist()))
        relation = data.edge_type[:1].expand(held.size(1))
        leaked = feats(torch.cat([data.edge_index, held], dim=1), torch.cat([data.edge_type, relation]))
        self.assertFalse(torch.equal(used, leaked))
        # re-encoding after a forward with the same message graph keeps the features fixed
        model.eval()
        with torch.no_grad():
            model.encode(data.x, data.node_type, data.edge_index, data.edge_type, data.face_groups, data.num_nodes)
        self.assertTrue(torch.equal(model._structural_inputs(), used))


if __name__ == "__main__":
    unittest.main()
