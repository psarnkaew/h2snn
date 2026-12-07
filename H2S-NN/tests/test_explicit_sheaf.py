"""Win-plan v5-unified: unit tests for M1–M5 of `propagation: explicit_anchored` on synthetic fixtures."""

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


def _model_keys(map_type: str, arm: str, **extra) -> dict:
    keys = {"propagation": "explicit_anchored", "explicit_map_type": map_type, "explicit_layers": 2,
            "arm": arm, "lp_shared_head": True, "d": 8}
    keys.update(extra)
    return keys


def _nc(map_type: str, arm: str, **extra):
    from src.models.h2snn_model import build_model

    cfg = GOLDEN._config(model=_model_keys(map_type, arm, **extra))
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
    # Verify diagnostic stats and 1D last_path_weights for adaptive WISP compatibility
    for key in ("edge_update_rms", "path_update_rms", "state_rms", "z_rms", "beta_abs_sum_mean"):
        test.assertIn(key, model.last_path_stats)
    if arm == "full":
        test.assertTrue(model.last_path_weights)
        for w in model.last_path_weights:
            test.assertEqual(w.ndim, 1)
    model.eval()
    with torch.no_grad():
        test.assertTrue(bool(torch.isfinite(model(data, epoch=-1).logits).all()))
    scalars = model.explicit_encoder.learned_scalars()
    test.assertAlmostEqual(scalars["alpha"], 0.2, places=6)
    test.assertAlmostEqual(sum(scalars["beta"]), 1.0, places=6)
    test.assertAlmostEqual(scalars["beta_abs_sum_mean"], 1.0, places=6)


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

    def test_m1_zero_diffusion_anchor_invariant(self) -> None:
        """M1: with eta = 0 and X^0 = H0, every layer stays exactly at H0 and Z == H0."""
        _, data, model = _nc("diag", "full", explicit_layers=3)
        model.eval()
        with torch.no_grad():
            for layer in model.explicit_encoder.layers:
                layer.theta_eta.fill_(-100.0)  # sigmoid(-100) == 0.0
            enc = model.encode(data.x, data.node_type, data.edge_index, data.edge_type,
                               data.face_groups, data.num_nodes, epoch=-1)
        torch.testing.assert_close(enc.representation, enc.h0, atol=1e-6, rtol=0)

    def test_m1_frozen_operator_recurrence_fixed_point(self) -> None:
        """M1: freezing one operator A with W_t=I, constant alpha/eta converges to (I + (eta/alpha) A)^{-1} H0."""
        from src.models.explicit_sheaf import ExplicitPathSheafEncoder

        torch.manual_seed(0)
        num_nodes, d, d_r = 6, 4, 4
        edge_index = torch.tensor([[0, 1, 2, 3, 4, 1], [1, 2, 3, 4, 5, 4]], dtype=torch.long)
        rel = torch.randn(edge_index.size(1), d_r)
        self_inv = torch.zeros(edge_index.size(1), dtype=torch.bool)
        h0 = torch.randn(num_nodes, d)
        alpha_val, eta_val = 0.25, 0.2
        enc = ExplicitPathSheafEncoder(d=d, d_r=d_r, layers=50, map_type="diag", alpha_init=alpha_val,
                                       dropout=0.0, checkpointing=False)
        enc.eval()
        with torch.no_grad():
            # Constant eta across all layers; edge_mlp last layer is zero so maps are constant tanh(1) I.
            eta_logit = torch.logit(torch.tensor(eta_val))
            for layer in enc.layers:
                layer.theta_eta.fill_(eta_logit)
            # Read out only the final state X^L
            enc.layer_weights.fill_(-1.0 / 51.0)
            enc.layer_weights[-1].add_(1.0)
            z = enc(h0, edge_index, rel, self_inv, (), (), num_nodes)
            # Build exact matrix A of _delta_hat for one channel (all channels share tanh(1) at init)
            op = enc._operator(enc.layers[0], enc.layers[0].norm(h0), edge_index, rel, self_inv, (), (), num_nodes)
            eye_n = torch.eye(num_nodes)
            a_cols = []
            for j in range(num_nodes):
                ej = eye_n[:, j].unsqueeze(-1).expand(num_nodes, d).reshape(num_nodes, d, 1)
                a_cols.append(enc._delta_hat(op, edge_index, ej, num_nodes)[:, 0, 0])
            a_mat = torch.stack(a_cols, dim=1)
            expected = torch.linalg.solve(torch.eye(num_nodes) + (eta_val / alpha_val) * a_mat, h0)
        torch.testing.assert_close(z, expected, atol=1e-4, rtol=1e-4)

    def test_m2_signed_depth_mixer_and_optimizer_groups(self) -> None:
        """M2: signed B implements H0 - X^1; every trainable parameter belongs to exactly one optimizer group."""
        from src.builders import build_parameter_groups

        cfg, data, model = _nc("diag", "full", explicit_layers=2)
        groups = build_parameter_groups(model, cfg)
        all_model_ids = [id(p) for p in model.parameters()]
        grouped_ids = [id(p) for g in groups for p in g["params"]]
        # Exactly one group per parameter (no duplicates, no omissions)
        self.assertEqual(len(grouped_ids), len(set(grouped_ids)))
        self.assertEqual(set(grouped_ids), set(all_model_ids))
        base_group_ids = {id(p) for p in groups[0]["params"]}
        scalar_group_ids = {id(p) for p in groups[1]["params"]}
        # M2 + M4: layer_weights and explicit_path_channel_gate must be in base group (base LR + WD)
        self.assertIn(id(model.explicit_encoder.layer_weights), base_group_ids)
        self.assertNotIn(id(model.explicit_encoder.layer_weights), scalar_group_ids)
        self.assertIsNotNone(model.explicit_path_channel_gate)
        self.assertIn(id(model.explicit_path_channel_gate.weight), base_group_ids)
        self.assertIn(id(model.explicit_path_channel_gate.bias), base_group_ids)
        # Diffusion scalars stay in scalar group
        self.assertIn(id(model.explicit_encoder.theta_alpha), scalar_group_ids)
        for layer in model.explicit_encoder.layers:
            self.assertIn(id(layer.theta_eta), scalar_group_ids)
            self.assertIn(id(layer.theta_gamma), scalar_group_ids)

        # Signed mixer implementing exact H0 - X^1
        model.eval()
        with torch.no_grad():
            enc_mod = model.explicit_encoder
            L = enc_mod.num_layers
            h0 = model.encode_nodes(data.x, data.node_type)
            rel = model.relation_embedding.weight[data.edge_type]
            self_inv = torch.zeros(model.relation_embedding.weight.size(0), dtype=torch.bool)
            groups_f = tuple(g for g in data.face_groups if g.num_faces > 0)
            weights = [torch.ones(g.num_faces, enc_mod.k) for g in groups_f]
            x1 = enc_mod._layer(0, h0, h0, data.edge_index, rel, self_inv[data.edge_type],
                                groups_f, weights, data.num_nodes, torch.sigmoid(enc_mod.theta_alpha))
            base = 1.0 / float(L + 1)
            enc_mod.layer_weights.fill_(-base)
            enc_mod.layer_weights[0].add_(1.0)
            enc_mod.layer_weights[1].add_(-1.0)
            z = enc_mod(h0, data.edge_index, rel, self_inv[data.edge_type], groups_f, weights, data.num_nodes)
        torch.testing.assert_close(z, h0 - x1, atol=1e-5, rtol=1e-5)

    def test_m3_shared_edge_mlp_dynamic_across_layers(self) -> None:
        """M3: one shared edge_mlp on encoder (none on layers), producing distinct dynamic maps per layer."""
        _, data, model = _nc("diag", "full", explicit_layers=2)
        enc_mod = model.explicit_encoder
        self.assertTrue(hasattr(enc_mod, "edge_mlp"))
        for layer in enc_mod.layers:
            self.assertFalse(hasattr(layer, "edge_mlp"))
        model.eval()
        with torch.no_grad():
            torch.nn.init.normal_(enc_mod.edge_mlp[-1].weight, std=0.2)
            h0 = model.encode_nodes(data.x, data.node_type)
            rel = model.relation_embedding.weight[data.edge_type]
            self_inv = torch.zeros(model.relation_embedding.weight.size(0), dtype=torch.bool)
            f0_s, _ = enc_mod.maps(enc_mod.layers[0].norm(h0), data.edge_index, rel, self_inv[data.edge_type])
            x1 = enc_mod._layer(0, h0, h0, data.edge_index, rel, self_inv[data.edge_type],
                                (), (), data.num_nodes, torch.sigmoid(enc_mod.theta_alpha))
            f1_s, _ = enc_mod.maps(enc_mod.layers[1].norm(x1), data.edge_index, rel, self_inv[data.edge_type])
        self.assertGreater(float((f0_s - f1_s).abs().max()), 1e-4)

    def test_m4_channel_wise_path_weights_psd_and_init(self) -> None:
        """M4: softplus base starts at 1.0, channel modulator starts at 1.0, and channel-wise L_path is
        symmetric PSD with spectral norm <= 2."""
        _, data, model = _nc("diag", "full", explicit_layers=2)
        enc_mod = model.explicit_encoder
        # Base gate bias -> softplus == 1.0
        self.assertAlmostEqual(float(torch.nn.functional.softplus(model.path_gate.bias)), 1.0, places=5)
        model.eval()
        with torch.no_grad():
            h0 = model.encode_nodes(data.x, data.node_type)
            groups_f = tuple(g for g in data.face_groups if g.num_faces > 0)
            self.assertTrue(groups_f)
            # Channel modulator starts identically at 1.0
            lat = model._path_latent(h0, groups_f[0])
            mod0 = 2.0 * torch.sigmoid(model.explicit_path_channel_gate(lat))
            torch.testing.assert_close(mod0, torch.ones_like(mod0), atol=1e-6, rtol=0)
            # With heterogeneous positive channel weights w_{f,c}, Delta_hat is symmetric PSD and <= 2
            torch.manual_seed(7)
            weights = [torch.rand(g.num_faces, enc_mod.k) * 3.0 + 0.1 for g in groups_f]
            rel = model.relation_embedding.weight[data.edge_type]
            self_inv = torch.zeros(model.relation_embedding.weight.size(0), dtype=torch.bool)
            op = enc_mod._operator(enc_mod.layers[0], enc_mod.layers[0].norm(h0),
                                   data.edge_index, rel, self_inv[data.edge_type],
                                   groups_f, weights, data.num_nodes)
            x = torch.randn(data.num_nodes, enc_mod.k, enc_mod.ds)
            y = torch.randn(data.num_nodes, enc_mod.k, enc_mod.ds)
            dx = enc_mod._delta_hat(op, data.edge_index, x, data.num_nodes)
            dy = enc_mod._delta_hat(op, data.edge_index, y, data.num_nodes)
            self.assertAlmostEqual(float((x * dy).sum()), float((dx * y).sum()), places=4)
            quad = float((x * dx).sum())
            norm2 = float((x * x).sum())
            self.assertGreaterEqual(quad, -1e-5)
            self.assertLessEqual(quad, 2.0 * norm2 + 1e-4)

    def test_m5_minibatch_two_scope_equivalence(self) -> None:
        """M5: encoding a disjoint 2-scope minibatch matches encoding each scope separately."""
        from src.data.structures import FaceGroup, ScopeIndex

        _, data, model = _nc("diag", "full", explicit_layers=2, featureless_init="type_only")
        model.eval()
        n = data.num_nodes
        e = data.edge_index.size(1)
        # Disjoint union of two copies of the graph (with different feature scales for scope 2)
        x1, x2 = data.x, data.x * 0.7 + 0.1
        nt = torch.cat([data.node_type, data.node_type], dim=0)
        ei = torch.cat([data.edge_index, data.edge_index + n], dim=1)
        et = torch.cat([data.edge_type, data.edge_type], dim=0)
        fgs_batch = []
        cell_scopes = []
        for g in data.face_groups:
            if g.num_faces == 0:
                fgs_batch.append(g)
                cell_scopes.append(torch.empty(0, dtype=torch.long))
                continue
            fgs_batch.append(FaceGroup(
                template_name=g.template_name,
                node_type_sequence=g.node_type_sequence,
                face_node_index=torch.cat([g.face_node_index, g.face_node_index + n], dim=0),
                face_edge_index=torch.cat([g.face_edge_index, g.face_edge_index + e], dim=0),
                relation_index=torch.cat([g.relation_index, g.relation_index], dim=0),
                face_edge_sign=torch.cat([g.face_edge_sign, g.face_edge_sign], dim=0),
                path_weight=(None if g.path_weight is None else torch.cat([g.path_weight, g.path_weight], dim=0)),
                signature_index=(None if g.signature_index is None
                                 else torch.cat([g.signature_index, g.signature_index], dim=0)),
                signature_table=g.signature_table,
            ))
            cell_scopes.append(torch.cat([torch.zeros(g.num_faces, dtype=torch.long),
                                          torch.ones(g.num_faces, dtype=torch.long)]))
        scope = ScopeIndex(
            node=torch.cat([torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long)]),
            fact=torch.cat([torch.zeros(e, dtype=torch.long), torch.ones(e, dtype=torch.long)]),
            cell=tuple(cell_scopes),
            num_scopes=2,
        )
        gid = torch.cat([torch.arange(n), torch.arange(n)], dim=0)
        with torch.no_grad():
            z1 = model.encode(x1, data.node_type, data.edge_index, data.edge_type,
                              data.face_groups, n, epoch=-1).representation
            z2 = model.encode(x2, data.node_type, data.edge_index, data.edge_type,
                              data.face_groups, n, epoch=-1).representation
            zb = model.encode(torch.cat([x1, x2], dim=0), nt, ei, et, tuple(fgs_batch),
                              2 * n, epoch=-1, global_node_id=gid, scope_index=scope).representation
        torch.testing.assert_close(zb[:n], z1, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(zb[n:], z2, atol=1e-5, rtol=1e-5)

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
        self.assertIsNone(model.explicit_path_channel_gate)
        self.assertIsNotNone(model.node_to_edge)
        self.assertFalse(any(n.startswith("explicit") for n in names))
        with self.assertRaises(ValueError):
            GOLDEN._config(model={"propagation": "explicit_anchored", "explicit_map_type": "general2", "d": 7})


if __name__ == "__main__":
    unittest.main()
