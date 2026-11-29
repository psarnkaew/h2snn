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


def _featured_build(tmp: str, hops: int, hetero=None):
    from src.configs.config import TrainConfig
    from src.data.dataset import build_dataset

    raw = _raw(None)
    raw["data"]["label_input_hops"] = hops
    cfg = TrainConfig.from_dict({**raw, "output_dir": tmp})
    with patched_acm_loader(hetero if hetero is not None else acm_like_hetero(seed=9)):
        return cfg, build_dataset(cfg)


class LabelInputTest(unittest.TestCase):
    def test_off_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, plain = _featured_build(tmp, 0)
        self.assertIsNone(plain.label_input)
        self.assertEqual(plain.x.size(1), 6)

    def test_val_test_labels_never_used(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, a = _featured_build(tmp, 2)
            hetero = acm_like_hetero(seed=9)
            y = hetero["paper"].y.clone()
            not_train = ~a.target_train_mask
            y[not_train] = (y[not_train] + 1) % 3  # change every val/test label
            hetero["paper"].y = y
            _, b = _featured_build(tmp, 2, hetero)
        self.assertGreater(a.x.size(1), 6)
        self.assertTrue(torch.equal(a.x, b.x))

    def test_own_label_excluded(self) -> None:
        from dataclasses import replace
        from types import SimpleNamespace

        from src.trainers.trainer import Trainer

        with tempfile.TemporaryDirectory() as tmp:
            cfg, data = _featured_build(tmp, 2)
        li = data.label_input
        fake = SimpleNamespace(cfg=cfg, _label_generator=None)
        x_a, mask = Trainer._label_trick_split(fake, data)
        # j: a training node in this epoch's loss set
        j = int(torch.nonzero(mask[li.train_local], as_tuple=False)[0])
        row = int(li.train_local[j])
        flipped = li.train_y.clone()
        flipped[j] = flipped[j].roll(1)
        li2 = type(li)(li.factors, li.diagonals, li.train_local, flipped, li.n_target, li.target_start,
                       li.col_offset)
        # (1) evaluation columns: node j's own row does not depend on its own label
        self.assertTrue(torch.allclose(li.columns()[row], li2.columns()[row]))
        # (2) label trick: a loss node's label appears nowhere in that epoch's training input
        fake._label_generator = None
        x_b, mask_b = Trainer._label_trick_split(fake, replace(data, label_input=li2))
        self.assertTrue(torch.equal(mask, mask_b))
        self.assertTrue(torch.equal(x_a.x, x_b.x))
        self.assertFalse(torch.allclose(li.columns(), li2.columns()))  # it does enter at evaluation
        self.assertGreater(int(mask.sum()), 0)
        self.assertFalse(bool((mask & ~data.target_train_mask).any()))


if __name__ == "__main__":
    unittest.main()
