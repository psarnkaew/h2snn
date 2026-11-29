"""Win-plan card D: fixed inputs for all-featureless graphs (`model.featureless_input` structural*).

One equality test (the default path is unchanged) and one shape test per new input."""

from __future__ import annotations

import tempfile
import unittest

import torch

from tests.partO_fixtures import acm_like_hetero, patched_acm_loader


def _raw(mode: str | None) -> dict:
    model = {"d": 8, "d_r": 4, "edge_mlp_hidden_dim": 16, "face_mlp_hidden_dim": 16,
             "classifier_hidden_dim": 16, "propagation": "anchored", "arm": "full"}
    if mode is not None:
        model["featureless_input"] = mode
    return {"device": "cpu", "seed": 3, "epochs": 1, "data": {"dataset_name": "acm", "wisp_max_length": 3,
            "wisp_walks_per_anchor": 5}, "model": model, "exp_name": "card_d"}


def _featureless_hetero():
    hetero = acm_like_hetero(seed=9)
    for node_type in hetero.node_types:
        del hetero[node_type].x
    return hetero


def _build(mode: str | None, tmp: str):
    from src.configs.config import TrainConfig
    from src.data.dataset import build_dataset
    from src.models.h2snn_model import build_model

    cfg = TrainConfig.from_dict({**_raw(mode), "output_dir": tmp})
    with patched_acm_loader(_featureless_hetero()):
        data = build_dataset(cfg)
    torch.manual_seed(0)
    return data, build_model(cfg, data)


class CardDTest(unittest.TestCase):
    def test_default_is_the_bare_embedding_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_a, model_a = _build(None, tmp)
            data_b, model_b = _build("embedding", tmp)
        self.assertEqual(data_a.x.size(1), 0)
        self.assertIsNotNone(model_a.identity_embedding)
        self.assertIsNone(model_a.node_encoder)
        for (na, pa), (nb, pb) in zip(model_a.state_dict().items(), model_b.state_dict().items()):
            self.assertEqual(na, nb)
            self.assertTrue(torch.equal(pa, pb), na)

    def test_shapes_per_mode(self) -> None:
        from src.data.featureless_features import metapath_sequences, _type_operators

        widths = {}
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("structural", "structural_metapath", "structural_metapath_label"):
                data, model = _build(mode, tmp)
                num_types, num_rel = len(data.node_type_names), 0
                base = None
                self.assertEqual(data.x.size(0), data.node_type.numel())
                self.assertIsNone(model.identity_embedding)
                self.assertIsNotNone(model.node_encoder)
                h0 = model.encode_nodes(data.x, data.node_type)
                self.assertEqual(tuple(h0.shape), (data.x.size(0), 8))
                self.assertTrue(torch.isfinite(data.x).all())
                widths[mode] = dict(data.feature_dims)
        # D3: same width 2R + T + 1 for every type (R = relations of the raw graph)
        hetero = _featureless_hetero()
        num_rel, num_types = len(hetero.edge_types), len(hetero.node_types)
        d3 = 2 * num_rel + num_types + 1
        self.assertEqual(set(widths["structural"].values()), {d3})
        # D4: the target adds one D3 block per meta-path of <= 2 hops; others unchanged
        from src.data.hetero_flatten import flatten_edges, stack_node_features
        _, _, names, slices, _ = stack_node_features(hetero)
        edge_index, _, _, _ = flatten_edges(hetero, slices)
        ops = _type_operators(edge_index, slices, names)
        seqs = metapath_sequences(ops, names.index("paper"), 2)
        self.assertEqual(widths["structural_metapath"]["paper"], d3 * (1 + len(seqs)))
        self.assertEqual(widths["structural_metapath"]["author"], d3)
        # D5: plus num_classes per meta-path ending in the target type
        ends = sum(1 for s in seqs if s[-1] == names.index("paper"))
        self.assertEqual(widths["structural_metapath_label"]["paper"],
                         d3 * (1 + len(seqs)) + 3 * ends)

    def test_label_features_exclude_own_label(self) -> None:
        from src.data.featureless_features import build_featureless_features

        # two targets joined through one hub: each sees only the other's label on t->h->t
        edge_index = torch.tensor([[0, 1], [2, 2]])
        node_type = torch.tensor([0, 0, 1])
        x, dims, _ = build_featureless_features(
            "structural_metapath_label", 2, edge_index, torch.tensor([0, 0]), 1, node_type,
            ("t", "h"), {"t": (0, 2), "h": (2, 3)}, "t", torch.tensor([0, 1]), torch.tensor([0, 1]),
            torch.tensor([True, True]), 2)
        lab = x[:2, dims["t"] - 2:dims["t"]]  # the only label meta-path t -> h -> t
        self.assertTrue(torch.allclose(lab, torch.tensor([[0.0, 0.5], [0.5, 0.0]])))


if __name__ == "__main__":
    unittest.main()
