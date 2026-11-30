"""Win-plan card MPF: meta-path pre-propagated feature input (`data.metapath_feature_hops`).

Minimal tests (card): default bit-identical, block = dense reference, featureless graph raises."""

from __future__ import annotations

import tempfile
import unittest

import torch

from tests.partO_fixtures import acm_like_hetero, patched_acm_loader


def _raw(hops: int, **model_extra) -> dict:
    model = {"d": 8, "d_r": 4, "edge_mlp_hidden_dim": 16, "face_mlp_hidden_dim": 16,
             "classifier_hidden_dim": 16, "propagation": "anchored", "arm": "full", **model_extra}
    data = {"dataset_name": "acm", "wisp_max_length": 3, "wisp_walks_per_anchor": 5}
    if hops:
        data["metapath_feature_hops"] = hops
    return {"device": "cpu", "seed": 3, "epochs": 1, "data": data, "model": model, "exp_name": "card_mpf"}


def _build(raw: dict, tmp: str, hetero=None):
    from src.configs.config import TrainConfig
    from src.data.dataset import build_dataset
    from src.models.h2snn_model import build_model

    cfg = TrainConfig.from_dict({**raw, "output_dir": tmp})
    with patched_acm_loader(hetero if hetero is not None else acm_like_hetero(seed=9)):
        data = build_dataset(cfg)
    torch.manual_seed(0)
    return data, build_model(cfg, data)


class CardMPFTest(unittest.TestCase):
    def test_default_bit_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_a, model_a = _build(_raw(0), tmp)
            raw_b = _raw(0)
            raw_b["data"]["metapath_feature_hops"] = 0
            raw_b["model"].update(metapath_feature_fusion="attention", metapath_feature_to_classifier=True)
            data_b, model_b = _build(raw_b, tmp)
        self.assertIsNone(data_a.metapath_features)
        self.assertIsNone(model_a.metapath_fusion)
        self.assertTrue(torch.equal(data_a.x, data_b.x))
        sa, sb = model_a.state_dict(), model_b.state_dict()
        self.assertEqual(list(sa), list(sb))
        for name in sa:
            self.assertTrue(torch.equal(sa[name], sb[name]), name)
        model_a.eval(), model_b.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(model_a(data_a).logits, model_b(data_b).logits))

    def test_blocks_equal_dense_reference(self) -> None:
        from src.data.hetero_flatten import flatten_edges, stack_node_features

        hetero = acm_like_hetero(seed=9)
        del hetero["term"].x  # one featureless end type: its meta-paths are skipped
        for fusion, to_cls in (("mean", False), ("attention", True)):
            with tempfile.TemporaryDirectory() as tmp:
                data, model = _build(_raw(2, metapath_feature_fusion=fusion,
                                          metapath_feature_to_classifier=to_cls), tmp, hetero)
            out = model(data).logits  # forward runs with blocks, fusion and the classifier concat
            self.assertEqual(tuple(out.shape), (data.target_indices.numel(), 3))
        # dense reference: binary undirected adjacency, row-normalised per type block, products
        x, _, names, slices, dims = stack_node_features(hetero)
        edge_index, _, _, _ = flatten_edges(hetero, slices)
        n = x.size(0)
        a = torch.zeros(n, n, dtype=torch.float64)
        a[edge_index[0], edge_index[1]] = 1.0
        a[edge_index[1], edge_index[0]] = 1.0

        def p(s, t):
            blk = a[slice(*slices[s]), slice(*slices[t])]
            return blk / blk.sum(1, keepdim=True).clamp_min(1.0)

        def feats(t):
            return x[slice(*slices[t]), :dims[t]].double()

        expected = {}
        for t1 in names:
            if p("paper", t1).abs().sum() == 0:
                continue
            if dims[t1]:
                expected[f"paper-{t1}"] = p("paper", t1) @ feats(t1)
            for t2 in names:
                if p(t1, t2).abs().sum() and dims[t2]:
                    expected[f"paper-{t1}-{t2}"] = p("paper", t1) @ p(t1, t2) @ feats(t2)
        from src.data.metapath_features import build_metapath_features

        blocks, block_names, _ = build_metapath_features(
            x, dims, edge_index, slices, names, "paper", 2)
        self.assertEqual(set(block_names), set(expected))
        self.assertFalse(any(nm.endswith("term") for nm in block_names))
        self.assertEqual(len(data.metapath_features), len(blocks))
        for nm, b, b_data in zip(block_names, blocks, data.metapath_features):
            self.assertTrue(torch.allclose(b.double(), expected[nm], atol=1e-5), nm)
            self.assertTrue(torch.equal(b, b_data), nm)

    def test_featureless_graph_raises(self) -> None:
        hetero = acm_like_hetero(seed=9)
        for node_type in hetero.node_types:
            del hetero[node_type].x
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            _build(_raw(1), tmp, hetero)


if __name__ == "__main__":
    unittest.main()
