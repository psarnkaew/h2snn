"""v4-lean (Step 2B of docs/winplan/next_order.md; plan docs/winplan/step2_impl_plan.md), minimal tests on
synthetic fixtures. Components A `lp_shared_head`, B `use_label_reuse`, C `multiscale_readout`, D
`featureless_init: hybrid_d3`. Every key is off by default; bit-identity with fe25277 is checked by
`tests/test_v3b_golden.py` (run with this file) and by T1 here (off values change nothing)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from tests.partMB_fixtures import restore_real_data, unreachable_real_data

GOLDEN_SCRIPT = Path(__file__).resolve().parents[2] / "docs" / "legacy_evidence" / "v3b_golden.py"
LEAN_KEYS = ("lp_shared_head", "use_label_reuse", "label_mask_rate", "label_dropout", "multiscale_readout",
             "featureless_init", "emb_dropout", "emb_weight_decay")


def setUpModule() -> None:
    unreachable_real_data()


def tearDownModule() -> None:
    restore_real_data()


def _golden():
    spec = importlib.util.spec_from_file_location("v3b_golden_lean", GOLDEN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


GOLDEN = _golden()


def _nc(model=None, multilabel=False, ablation=None):
    from src.models.h2snn_model import build_model

    cfg = GOLDEN._config(model=model, ablation=ablation)
    data = GOLDEN._nc_graph(cfg, multilabel=multilabel)
    torch.manual_seed(0)
    return cfg, data, build_model(cfg, data)


def _eval_logits(model, data) -> torch.Tensor:
    """Evaluation logits from a cold start (the evaluation solve is warm-started from the last call)."""
    model.eval()
    model._warm_start, model._warm_start_key = None, ()
    with torch.no_grad():
        return model(data, epoch=-1).logits.clone()


class T1OffIdentityTests(unittest.TestCase):
    def test_off_values_change_nothing(self) -> None:
        from src.configs.config import without_default_pack_keys
        from src.utils.misc import dataclass_to_dict

        cfg, data, model = _nc()
        self.assertEqual(cfg.model.v4_lean_keys_on(), ())
        names = [n for n, _ in model.named_parameters()]
        self.assertFalse(any("alpha" in n or "label_encoder" in n for n in names))
        self.assertEqual(len(model.alpha_parameters()), 0)
        self.assertEqual(len(model.embedding_row_parameters()), 0)
        payload = without_default_pack_keys(dataclass_to_dict(cfg))
        self.assertFalse(any(key in payload["model"] for key in LEAN_KEYS), payload["model"])
        # the keys spelled out at their off values give the same model and the same fingerprint payload
        off = {"lp_shared_head": False, "use_label_reuse": False, "label_mask_rate": 0.5, "label_dropout": 0.2,
               "multiscale_readout": False, "featureless_init": "embedding", "emb_dropout": 0.0,
               "emb_weight_decay": None}
        cfg2, data2, model2 = _nc(model=off)
        self.assertEqual(without_default_pack_keys(dataclass_to_dict(cfg2)), payload)
        self.assertTrue(torch.equal(_eval_logits(model, data), _eval_logits(model2, data2)))
        # a key set to another value stays in the payload
        cfg3, _, _ = _nc(model={"multiscale_readout": True})
        self.assertTrue(without_default_pack_keys(dataclass_to_dict(cfg3))["model"]["multiscale_readout"])
        self.assertEqual(cfg3.model.v4_lean_keys_on(), ("multiscale_readout",))

    def test_validation_and_scope(self) -> None:
        with self.assertRaises(ValueError):
            GOLDEN._config(model={"label_mask_rate": 1.0})
        with self.assertRaises(ValueError):
            GOLDEN._config(model={"emb_dropout": 0.5})  # needs hybrid_d3
        with self.assertRaises(ValueError):
            GOLDEN._config(model={"featureless_init": "structural_d3"})
        with self.assertRaises(ValueError):
            GOLDEN._config(model={"multiscale_readout": True}, ablation={"ego_head": True})
        with self.assertRaises(ValueError):
            GOLDEN._config(model={"lp_shared_head": True}, ablation={"ego_head": True})


class T2SharedHeadTests(unittest.TestCase):
    def test_head_parity_with_the_baselines(self) -> None:
        from src.baselines.heads import DistMultDecoder
        from src.models.link_readout import LinkPredictionReadout

        torch.manual_seed(5)
        head = LinkPredictionReadout(d=8, decoder_type="distmult", num_relations=2, input_dim=8,
                                     shared_head=True)
        torch.manual_seed(5)
        reference = DistMultDecoder(num_relations=2, dim=8)
        self.assertTrue(torch.equal(head.relation_matrices, reference.weights))
        self.assertIsInstance(head.endpoint_projection, torch.nn.Identity)
        self.assertEqual(sum(p.numel() for p in head.endpoint_projection.parameters()), 0)
        z = torch.randn(6, 8)
        pairs = torch.tensor([[0, 1, 2], [3, 4, 5]])
        relation = torch.tensor([0, 1, 1])
        expected = torch.stack([(z[a] @ head.relation_matrices[r] * z[b]).sum()
                                for a, b, r in zip(pairs[0], pairs[1], relation)])
        torch.testing.assert_close(head(z, pairs, relation), expected)
        dot = LinkPredictionReadout(d=8, decoder_type="dot", input_dim=8, shared_head=True)
        torch.testing.assert_close(dot(z, pairs), (z[pairs[0]] * z[pairs[1]]).sum(-1))
        with self.assertRaises(ValueError):
            LinkPredictionReadout(d=8, decoder_type="dot", input_dim=16, shared_head=True)

    def test_default_head_unchanged(self) -> None:
        from src.models.link_readout import LinkPredictionReadout

        head = LinkPredictionReadout(d=8, decoder_type="distmult", num_relations=1, input_dim=8)
        self.assertIsInstance(head.endpoint_projection, torch.nn.Sequential)
        self.assertTrue(torch.equal(head.relation_matrices[0], torch.eye(8)))


class T3LabelReuseTests(unittest.TestCase):
    def _split(self):
        from src.trainers.trainer import draw_label_mask, label_input_rows, label_rows

        cfg, data, model = _nc(model={"use_label_reuse": True})
        rows = label_rows(data.target_y, data.num_classes, data.is_multilabel)
        generator = torch.Generator().manual_seed(1)
        masked, visible = draw_label_mask(data.target_train_mask, 0.5, generator)
        return cfg, data, model, rows, masked, visible, label_input_rows

    def test_masks_inputs_and_scaling(self) -> None:
        cfg, data, model, rows, masked, visible, label_input_rows = self._split()
        train = data.target_train_mask
        self.assertTrue(torch.equal(masked | visible, train))
        self.assertFalse(bool((masked & visible).any()))
        self.assertTrue(bool(masked.any()) and bool(visible.any()))
        train_input = label_input_rows(rows, visible, 2.0)
        self.assertTrue(bool((train_input[masked] == 0).all()))  # masked train rows
        self.assertTrue(bool((train_input[data.target_val_mask] == 0).all()))
        self.assertTrue(bool((train_input[data.target_test_mask] == 0).all()))
        self.assertTrue(torch.equal(train_input[visible], 2.0 * rows[visible]))  # inverted scaling
        eval_input = label_input_rows(rows, train)
        self.assertTrue(torch.equal(eval_input[train], rows[train]))
        self.assertTrue(bool((eval_input[~train] == 0).all()))
        # guard: at least one masked node even at a tiny rate
        from src.trainers.trainer import draw_label_mask
        generator = torch.Generator().manual_seed(2)
        tiny, _ = draw_label_mask(train, 1e-9, generator)
        self.assertEqual(int(tiny.sum()), 1)

    def test_no_leak_from_val_test_or_own_label(self) -> None:
        cfg, data, model, rows, masked, visible, label_input_rows = self._split()
        torch.nn.init.normal_(model.node_encoder.label_encoder.weight)  # make the input matter
        train = data.target_train_mask
        base = replace(data, label_input=label_input_rows(rows, train))
        reference = _eval_logits(model, base)
        # mutate every val / test label: the eval input and the eval logits do not move
        changed_y = data.target_y.clone()
        other = ~train
        changed_y[other] = (changed_y[other] + 1) % data.num_classes
        changed_rows = rows.clone()
        changed_rows[other] = torch.nn.functional.one_hot(changed_y[other], data.num_classes).float()
        mutated = label_input_rows(changed_rows, train)
        self.assertTrue(torch.equal(mutated, base.label_input))
        after = _eval_logits(model, replace(data, label_input=mutated))
        self.assertTrue(torch.equal(after, reference))
        # a masked training node's own label is not in its input: changing it changes nothing
        node = int(masked.nonzero()[0])
        flipped = rows.clone()
        flipped[node] = torch.roll(flipped[node], 1)
        first = _eval_logits(model, replace(data, label_input=label_input_rows(rows, visible, 2.0)))
        second = _eval_logits(model, replace(data, label_input=label_input_rows(flipped, visible, 2.0)))
        self.assertTrue(torch.equal(first, second))
        # control: the visible labels do matter (so the equalities above are not vacuous)
        other_rows = rows.clone()
        other_rows[visible] = torch.roll(other_rows[visible], 1, dims=1)
        third = _eval_logits(model, replace(data, label_input=label_input_rows(other_rows, visible, 2.0)))
        self.assertFalse(torch.equal(first, third))

    def test_multilabel_rows_and_label_input_matter(self) -> None:
        from src.trainers.trainer import label_rows

        cfg, data, model = _nc(model={"use_label_reuse": True}, multilabel=True)
        rows = label_rows(data.target_y, data.num_classes, data.is_multilabel)
        self.assertTrue(torch.equal(rows, data.target_y.float()))
        self.assertTrue(bool((model.node_encoder.label_encoder.weight == 0).all()))  # starts neutral
        without = _eval_logits(model, data)
        zero = replace(data, label_input=torch.zeros_like(rows))
        self.assertTrue(torch.equal(_eval_logits(model, zero), without))  # zero weights: no effect
        filled = replace(data, label_input=rows)
        self.assertTrue(torch.equal(_eval_logits(model, filled), without))  # zero weights: still none

    def test_label_signal_is_added_after_encoder_dropout(self) -> None:
        # Step 2C: with encoder_dropout 0.99 the label input still reaches the output (it is added after the dropout).
        _, data, model = _nc(model={"use_label_reuse": True, "encoder_dropout": 0.99, "label_dropout": 0.0})
        encoder = model.node_encoder
        torch.nn.init.normal_(encoder.label_encoder.weight)
        x = torch.zeros_like(data.x)
        labels = torch.zeros(x.size(0), data.num_classes)
        labels[:5, 0] = 1.0
        encoder.train()
        torch.manual_seed(7)
        with_labels = encoder(x, data.node_type, label_full=labels)
        torch.manual_seed(7)
        without = encoder(x, data.node_type)
        gap = (with_labels - without).abs().sum(dim=1)
        self.assertTrue(bool((gap[:5] > 0).all()))
        self.assertTrue(bool((gap[5:] == 0).all()))
        # the label dropout itself acts in training only
        encoder.label_dropout = 0.5
        encoder.eval()
        self.assertTrue(torch.equal(encoder(x, data.node_type, label_full=labels), encoder(x, data.node_type, label_full=labels)))

    def test_training_runs_and_learns_the_label_projection(self) -> None:
        from tests.test_card23 import _build, _raw, _trainer

        with tempfile.TemporaryDirectory() as tmp:
            raw = _raw(model={"use_label_reuse": True, "label_mask_rate": 0.5}, epochs=3)
            cfg, data, model = _build(raw, tmp)
            trainer, _, logger = _trainer(cfg, model)
            trainer.fit(data)
        self.assertTrue(trainer.label_reuse)
        self.assertFalse(bool((model.node_encoder.label_encoder.weight == 0).all()))
        self.assertTrue(all(bool(torch.isfinite(p).all()) for p in model.parameters()))


class T4HybridTests(unittest.TestCase):
    KEYS = {"featureless_init": "hybrid_d3"}

    def test_nc_width_featured_types_unchanged_and_finite(self) -> None:
        from src.data.featureless_features import structural_dim
        from src.models.h2snn_model import build_model

        cfg, data, model = _nc(model=self.KEYS)
        width = structural_dim(model.num_relations, model.num_node_types)
        term = 3  # the featureless type of the fixture
        self.assertEqual(model.node_encoder.encoders[term][0].in_features, width)
        self.assertTrue(isinstance(model.node_encoder.identity_embeddings[term][0], torch.nn.Embedding))
        # featured rows: same weights -> same h0 as the plain embedding model
        plain_cfg = GOLDEN._config()
        torch.manual_seed(0)
        plain = build_model(plain_cfg, data)
        model.load_state_dict(plain.state_dict(), strict=False)
        model.set_structural_graph(data.edge_index, data.edge_type, data.node_type)
        model.eval()
        plain.eval()
        with torch.no_grad():
            h_hybrid = model.encode_nodes(data.x, data.node_type)
            h_plain = plain.encode_nodes(data.x, data.node_type)
        featured = data.node_type != term
        self.assertTrue(torch.equal(h_hybrid[featured], h_plain[featured]))
        self.assertFalse(torch.equal(h_hybrid[~featured], h_plain[~featured]))
        model.train()
        loss = torch.nn.functional.cross_entropy(model(data, epoch=0).logits[data.target_train_mask],
                                                 data.target_y[data.target_train_mask])
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertEqual(tuple(model._structural_inputs().shape), (data.num_nodes, width))

    def test_all_featureless_graph_uses_the_type_encoder(self) -> None:
        from src.models.h2snn_model import build_model

        cfg = GOLDEN._config(model=self.KEYS)
        data = GOLDEN._nc_graph(cfg)
        names = tuple(data.node_type_names)
        bare = replace(data, x=data.x[:, :0], feature_dims={name: 0 for name in names})
        torch.manual_seed(0)
        model = build_model(cfg, bare)
        self.assertIsNone(model.identity_embedding)
        self.assertIsNotNone(model.node_encoder)
        control = build_model(GOLDEN._config(), bare)
        self.assertIsNotNone(control.identity_embedding)  # the default graph keeps the plain embedding
        model.train()
        loss = model(bare, epoch=0).logits.sum()
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))

    def test_emb_dropout_acts_on_the_embedding_only_and_in_training_only(self) -> None:
        cfg, data, model = _nc(model={**self.KEYS, "emb_dropout": 0.5})
        model.set_structural_graph(data.edge_index, data.edge_type, data.node_type)
        term = data.node_type == 3
        model.train()
        torch.manual_seed(1)
        a = model.encode_nodes(data.x, data.node_type)
        torch.manual_seed(2)
        b = model.encode_nodes(data.x, data.node_type)
        self.assertFalse(torch.equal(a[term], b[term]))
        model.eval()
        c = model.encode_nodes(data.x, data.node_type)
        d = model.encode_nodes(data.x, data.node_type)
        self.assertTrue(torch.equal(c, d))

    def test_lp_message_graph_only_no_leak(self) -> None:
        from src.data.data_layout import lp_root
        from src.data.featureless_features import structural_features
        from src.data.link_prediction_dataset import build_link_prediction_dataset
        from src.models.h2snn_model import build_link_prediction_model

        with tempfile.TemporaryDirectory() as tmp:
            GOLDEN._write_tiny_lastfm(Path(tmp))
            node = lp_root(Path(tmp)) / "LastFM" / "node.dat"  # tags (type 2) made featureless
            rows = [line.split("\t") for line in node.read_text().splitlines()]
            node.write_text("\n".join("\t".join(r[:3]) if r[2] == "2" else "\t".join(r) for r in rows) + "\n")
            cfg = GOLDEN._config(model=self.KEYS, data={"root": tmp, "wisp_walks_per_anchor": 4},
                                 dataset="lastfm")
            data = build_link_prediction_dataset(cfg)
        torch.manual_seed(0)
        model = build_link_prediction_model(cfg, data)
        self.assertEqual(dict(data.feature_dims)["tag"], 0)
        model.train()
        enc = model.encode(data.x, data.node_type, data.edge_index, data.edge_type, data.face_groups,
                           data.num_nodes, epoch=0)
        pos, neg = data.train_pos_edge_index, data.val_neg_edge_index
        scores = model.link_readout(enc.representation, torch.cat([pos, neg], dim=1), None)
        labels = torch.cat([torch.ones(pos.size(1)), torch.zeros(neg.size(1))]).to(scores.dtype)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, labels)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        used = model._structural_inputs()

        def feats(edge_index, edge_type):
            return torch.from_numpy(structural_features(edge_index, edge_type, model.num_relations,
                                                        data.node_type, model.num_node_types))

        self.assertTrue(torch.equal(used, feats(data.edge_index, data.edge_type)))
        held = torch.cat([data.val_pos_edge_index, data.test_pos_edge_index], dim=1)
        message = (set(map(tuple, data.edge_index.t().tolist()))
                   | set(map(tuple, data.edge_index.flip(0).t().tolist())))
        self.assertFalse(any(tuple(e) in message for e in held.t().tolist()))
        relation = data.edge_type[:1].expand(held.size(1))
        leaked = feats(torch.cat([data.edge_index, held], dim=1), torch.cat([data.edge_type, relation]))
        self.assertFalse(torch.equal(used, leaked))  # adding the held-out edges would change the features


class T4bTypeOnlyTests(unittest.TestCase):
    def test_featureless_type_reads_its_type_vector_only(self) -> None:
        # Step 2C: featureless_init "type_only": no per-node embedding; the featureless type reads GELU(q_t)
        _, data, model = _nc(model={"featureless_init": "type_only"})
        term = 3  # the featureless type of the fixture
        self.assertTrue(isinstance(model.node_encoder.identity_embeddings[term], torch.nn.Identity))
        self.assertEqual(len(model.embedding_row_parameters()), 0)
        model.eval()
        with torch.no_grad():
            h0 = model.encode_nodes(data.x, data.node_type)
        rows = data.node_type == term
        expected = torch.nn.functional.gelu(model.node_encoder.type_embeddings.weight[term])
        self.assertTrue(torch.allclose(h0[rows], expected.expand_as(h0[rows])))
        self.assertTrue(bool(torch.isfinite(_eval_logits(model, data)).all()))


class T5MultiscaleTests(unittest.TestCase):
    def test_init_is_x_star_and_alpha_reads_the_disagreement(self) -> None:
        cfg, data, model = _nc(model={"multiscale_readout": True})
        self.assertTrue(torch.equal(model.alpha_low, torch.ones(model.d)))
        self.assertTrue(torch.equal(model.alpha_high, torch.zeros(model.d)))
        model.eval()
        with torch.no_grad():
            encoded = model.encode(data.x, data.node_type, data.edge_index, data.edge_type,
                                   data.face_groups, data.num_nodes, epoch=-1)
        self.assertTrue(torch.equal(encoded.representation, encoded.x_star))  # z == x* at init
        with torch.no_grad():
            model.alpha_low.zero_()
            model.alpha_high.fill_(1.0)
            high = model.encode(data.x, data.node_type, data.edge_index, data.edge_type, data.face_groups,
                                data.num_nodes, epoch=-1)
        tau = float(model.tau().detach().clamp_min(1e-2))
        torch.testing.assert_close(high.representation, (high.h0 - high.x_star) / tau)

    def test_tau_is_detached_in_the_readout(self) -> None:
        from src.models.h2snn_model import multiscale_representation

        tau = torch.tensor(0.5, requires_grad=True)
        x_star, h0 = torch.randn(4, 3), torch.randn(4, 3)
        alpha_low, alpha_high = torch.ones(3), torch.ones(3, requires_grad=True)
        z = multiscale_representation(x_star, h0, tau, alpha_low, alpha_high)
        grads = torch.autograd.grad(z.sum(), (tau, alpha_high), allow_unused=True)
        self.assertIsNone(grads[0])  # no 1/tau path into theta_tau
        self.assertIsNotNone(grads[1])
        small = multiscale_representation(x_star, h0, torch.tensor(1e-6), alpha_low, alpha_high)
        torch.testing.assert_close(small, x_star + (h0 - x_star) / 1e-2)  # floored at 1e-2


class T6ParameterGroupTests(unittest.TestCase):
    def _groups(self, model_keys):
        from src.builders import build_parameter_groups

        cfg, data, model = _nc(model=model_keys)
        return model, build_parameter_groups(model, cfg), cfg

    def _check_partition(self, model, groups) -> None:
        ids = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters()})

    def test_default_has_two_groups(self) -> None:
        model, groups, _ = self._groups({})
        self.assertEqual(len(groups), 2)
        self._check_partition(model, groups)

    def test_alpha_group_base_lr_no_decay(self) -> None:
        model, groups, cfg = self._groups({"multiscale_readout": True})
        self.assertEqual(len(groups), 3)
        alpha = groups[2]
        self.assertEqual(alpha["lr"], cfg.optim.lr)
        self.assertEqual(alpha["weight_decay"], 0.0)
        self.assertEqual({id(p) for p in alpha["params"]}, {id(model.alpha_low), id(model.alpha_high)})
        scalar_ids = {id(p) for p in groups[1]["params"]}
        self.assertFalse(scalar_ids & {id(model.alpha_low), id(model.alpha_high)})
        self._check_partition(model, groups)

    def test_embedding_rows_group_only_when_set(self) -> None:
        model, groups, cfg = self._groups({"featureless_init": "hybrid_d3", "emb_dropout": 0.5})
        self.assertEqual(len(groups), 2)  # emb_weight_decay None: the base group
        model, groups, cfg = self._groups({"featureless_init": "hybrid_d3", "emb_weight_decay": 0.1})
        self.assertEqual(len(groups), 3)
        rows = groups[2]
        self.assertEqual(rows["weight_decay"], 0.1)
        self.assertEqual(rows["lr"], cfg.optim.lr)
        weights = [m[0].weight for m in model.node_encoder.identity_embeddings if isinstance(m, torch.nn.Sequential)]
        self.assertEqual({id(p) for p in rows["params"]}, {id(w) for w in weights})
        self.assertTrue(all(isinstance(m[0], torch.nn.Embedding)
                            for m in model.node_encoder.identity_embeddings if isinstance(m, torch.nn.Sequential)))
        self._check_partition(model, groups)

    def test_all_three_groups_together(self) -> None:
        model, groups, _ = self._groups({"featureless_init": "hybrid_d3", "emb_weight_decay": 0.1,
                                         "multiscale_readout": True})
        self.assertEqual(len(groups), 4)
        self._check_partition(model, groups)


if __name__ == "__main__":
    unittest.main()
