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

    def test_bottleneck_w_rank_and_edge_mlp_dim(self) -> None:
        from src.builders import build_parameter_groups
        from src.models.node_encoder import TypeSpecificNodeEncoder

        ne_full = TypeSpecificNodeEncoder(input_dim=64, hidden_dim=32, num_node_types=2, dropout=0.1,
                                          type_input_dims=(64, 64))
        ne_bot = TypeSpecificNodeEncoder(input_dim=64, hidden_dim=32, num_node_types=2, dropout=0.1,
                                         type_input_dims=(64, 64), bottleneck_dim=8)
        self.assertLess(sum(p.numel() for p in ne_bot.parameters()),
                        sum(p.numel() for p in ne_full.parameters()))
        cfg_full, data, m_full = _nc("diag", "full", d=16, explicit_layers=2)
        cfg_bot, _, m_bot = _nc(
            "diag", "full", d=16, explicit_layers=2,
            node_bottleneck_dim=2, explicit_w_rank=2, explicit_edge_mlp_hidden_dim=8,
            face_mlp_hidden_dim=16, d_r=8,
        )
        p_full = sum(p.numel() for p in m_full.explicit_encoder.parameters())
        p_bot = sum(p.numel() for p in m_bot.explicit_encoder.parameters())
        self.assertLess(p_bot, p_full)
        # ResidualLowRankLinear starts identically at I (W(x) == x)
        x = torch.randn(5, 16)
        torch.testing.assert_close(m_bot.explicit_encoder.layers[0].weight(x), x, atol=1e-6, rtol=0)
        self.assertEqual(m_bot.explicit_encoder.edge_mlp[0].out_features, 8)
        self.assertEqual(m_bot.relation_embedding.embedding_dim, 8)
        m_bot.train()
        logits = m_bot(data, epoch=0).logits
        loss = torch.nn.functional.cross_entropy(logits[data.target_train_mask], data.target_y[data.target_train_mask])
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        groups = build_parameter_groups(m_bot, cfg_bot)
        self.assertEqual(sum(len(g["params"]) for g in groups), len(list(m_bot.parameters())))

    def test_two_branch_and_rel_attn_forward_backward_and_scope_equiv(self) -> None:
        from src.builders import build_parameter_groups
        from src.data.structures import FaceGroup, ScopeIndex

        for two_b, rel_a in ((True, False), (False, True), (True, True)):
            for map_type in ("diag", "general2"):
                for arm in ("full", "no_path_cells"):
                    with self.subTest(two_branch=two_b, rel_attn=rel_a, map_type=map_type, arm=arm):
                        cfg, data, model = _nc(
                            map_type, arm, explicit_layers=2,
                            explicit_two_branch=two_b, explicit_path_layers=1,
                            explicit_rel_attn=rel_a, explicit_rel_attn_dim=4,
                            featureless_init="type_only",
                        )
                        model.train()
                        out = model(data, epoch=0)
                        loss = torch.nn.functional.cross_entropy(
                            out.logits[data.target_train_mask], data.target_y[data.target_train_mask]
                        )
                        loss.backward()
                        self.assertTrue(bool(torch.isfinite(loss)))
                        grads = [p.grad for p in model.explicit_encoder.parameters() if p.grad is not None]
                        self.assertTrue(grads and all(bool(torch.isfinite(g).all()) for g in grads))
                        if rel_a:
                            # Gradients flow into query/key projections from step 0
                            self.assertGreater(float(model.explicit_encoder.rel_attn_q.weight.grad.abs().sum()), 0.0)
                            self.assertIn("rel_attn_ctx_rms", model.last_path_stats)
                            self.assertIn("rel_attn_1hop_mass", model.last_path_stats)
                        if two_b and arm == "full":
                            self.assertIn("two_branch_path_w_mean", model.last_path_stats)
                        groups = build_parameter_groups(model, cfg)
                        all_ids = [id(p) for p in model.parameters()]
                        grp_ids = [id(p) for g in groups for p in g["params"]]
                        self.assertEqual(len(grp_ids), len(set(grp_ids)))
                        self.assertEqual(set(grp_ids), set(all_ids))

        # Check M5 2-scope equivalence with both two_branch and rel_attn enabled
        _, data, model = _nc(
            "diag", "full", explicit_layers=2, explicit_two_branch=True,
            explicit_path_layers=2, explicit_rel_attn=True, explicit_rel_attn_dim=4,
            featureless_init="type_only",
        )
        model.eval()
        n, e = data.num_nodes, data.edge_index.size(1)
        x1, x2 = data.x, data.x * 0.5 - 0.2
        nt = torch.cat([data.node_type, data.node_type], dim=0)
        ei = torch.cat([data.edge_index, data.edge_index + n], dim=1)
        et = torch.cat([data.edge_type, data.edge_type], dim=0)
        fgs_batch, cell_scopes = [], []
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
            cell=tuple(cell_scopes), num_scopes=2,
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

    def test_rel_1hop_tokens_self_inverse_symmetry_and_masking(self) -> None:
        from src.models.explicit_sheaf import ExplicitPathSheafEncoder

        enc = ExplicitPathSheafEncoder(
            d=4, d_r=4, layers=1, map_type="diag", alpha_init=0.2, dropout=0.0,
            num_relations=2, rel_attn=True, rel_attn_dim=4,
        )
        h0 = torch.tensor([[1.0, 0.0, 0.0, 0.0],
                           [0.0, 2.0, 0.0, 0.0],
                           [0.0, 0.0, 3.0, 0.0],
                           [0.0, 0.0, 0.0, 4.0]])
        # Relation 0 is self-inverse (0-1, 1-2); Relation 1 is directed (0 -> 3)
        ei = torch.tensor([[0, 1, 0], [1, 2, 3]], dtype=torch.long)
        et = torch.tensor([0, 0, 1], dtype=torch.long)
        si = torch.tensor([True, True, False], dtype=torch.bool)
        toks, pres = enc._rel_1hop_tokens(h0, ei, et, si, 4)
        # Slot 0 (sym rel 0): node 1 sees mean of node 0 and node 2; slot 2 (2+0) is masked out
        torch.testing.assert_close(toks[1, 0], 0.5 * (h0[0] + h0[2]))
        self.assertTrue(bool(pres[0, 0]) and bool(pres[1, 0]) and bool(pres[2, 0]))
        self.assertFalse(bool(pres[3, 0]))
        self.assertFalse(bool(pres[:, 2].any()))
        # Slot 1 (dir rel 1 forward): node 0 sees node 3; Slot 3 (dir rel 1 reverse): node 3 sees node 0
        torch.testing.assert_close(toks[0, 1], h0[3])
        torch.testing.assert_close(toks[3, 3], h0[0])
        self.assertFalse(bool(pres[1, 1]) or bool(pres[2, 1]) or bool(pres[3, 1]))

    def test_label_channels_zero_leakage_and_lp_l2_norm(self) -> None:
        from dataclasses import replace as dc_replace
        from src.builders import build_parameter_groups
        from src.data.label_channels import build_label_channel_specs, compute_label_channels
        from src.models.h2snn_model import build_model
        from src.models.link_readout import LinkPredictionReadout

        # 1. Zero-leakage test for label_channels (val/test perturbation & self-loop removal)
        cfg_base = GOLDEN._config(model={"propagation": "explicit_anchored", "explicit_layers": 2, "d": 8})
        cfg_lc = GOLDEN._config(model={"propagation": "explicit_anchored", "explicit_layers": 2, "d": 8,
                                       "label_channel_hops": 2, "label_channel_dropout": 0.2})
        data = GOLDEN._nc_graph(cfg_lc)
        specs = build_label_channel_specs(data, max_hops=2)
        self.assertTrue(len(specs) >= 1)
        for _, mat in specs:
            self.assertEqual(float(abs(mat.diagonal()).sum()), 0.0)
        lc1 = compute_label_channels(data, max_hops=2)
        # Mutate val & test labels: label_channels must be bit-identical
        y_mut = data.target_y.clone()
        y_mut[data.target_val_mask] = (y_mut[data.target_val_mask] + 1) % data.num_classes
        y_mut[data.target_test_mask] = (y_mut[data.target_test_mask] + 1) % data.num_classes
        lc2 = compute_label_channels(dc_replace(data, target_y=y_mut), max_hops=2)
        torch.testing.assert_close(lc1, lc2, atol=0.0, rtol=0.0)

        # Forward + backward + zero-init parity with baseline
        torch.manual_seed(0)
        m_base = build_model(cfg_base, data)
        torch.manual_seed(0)
        m_lc = build_model(cfg_lc, data)
        self.assertIsNotNone(m_lc.label_channel_head)
        m_base.eval()
        m_lc.eval()
        data_lc = dc_replace(data, label_channels=lc1)
        with torch.no_grad():
            torch.testing.assert_close(m_base(data).logits, m_lc(data_lc).logits, atol=1e-6, rtol=0)
        m_lc.train()
        loss = torch.nn.functional.cross_entropy(
            m_lc(data_lc).logits[data.target_train_mask], data.target_y[data.target_train_mask]
        )
        loss.backward()
        self.assertGreater(float(m_lc.label_channel_head.weight.grad.abs().sum()), 0.0)
        groups = build_parameter_groups(m_lc, cfg_lc)
        self.assertEqual(sum(len(g["params"]) for g in groups), len(list(m_lc.parameters())))

        # 2. L2-norm endpoint invariance + learnable logit scale
        ro = LinkPredictionReadout(d=8, decoder_type="distmult", shared_head=True,
                                   l2_norm=True, logit_scale_init=5.0)
        z = torch.randn(6, 8)
        ei = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)
        torch.testing.assert_close(ro(z, ei), ro(z * 17.3, ei), atol=1e-5, rtol=1e-5)
        self.assertIn("lp_logit_scale", ro.last_logit_stats)
        self.assertAlmostEqual(ro.last_logit_stats["lp_logit_scale"], 5.0, places=4)

    def test_phase1_diagnostic_switches_psd_and_masking(self) -> None:
        from dataclasses import replace as dc_replace
        from src.builders import build_parameter_groups
        from src.data.label_channels import build_label_channel_specs, compute_label_channels
        from src.data.link_prediction_dataset import build_link_prediction_dataset
        from src.models.h2snn_model import build_model
        from src.trainers.link_prediction_trainer import LinkPredictionTrainer

        # 1. Symmetric PSD & spectral norm <= 2 for aug_degree + unit + type_weighted / holonomy
        for mode in ("full", "type_weighted", "holonomy"):
            with self.subTest(path_mode=mode):
                cfg, data, model = _nc(
                    "diag", "full", explicit_layers=2, explicit_aug_degree=True,
                    explicit_static_maps=True, explicit_fixed_lphp=True,
                    explicit_path_transport="unit", explicit_path_mode=mode,
                )
                enc_mod = model.explicit_encoder
                model.eval()
                with torch.no_grad():
                    h0 = model.encode_nodes(data.x, data.node_type)
                    groups_f = tuple(g for g in data.face_groups if g.num_faces > 0)
                    weights = [torch.rand(g.num_faces, enc_mod.k) + 0.5 for g in groups_f]
                    rel = model.relation_embedding.weight[data.edge_type]
                    self_inv = torch.zeros(model.relation_embedding.weight.size(0), dtype=torch.bool)
                    f_src, f_tgt = enc_mod.maps(enc_mod.layers[0].norm(h0), data.edge_index, rel, self_inv[data.edge_type])
                    torch.testing.assert_close(f_src[:, 0], torch.ones_like(f_src[:, 0]))
                    torch.testing.assert_close(f_tgt[:, 0], torch.ones_like(f_tgt[:, 0]))
                    torch.testing.assert_close(f_src[:, 1], torch.ones_like(f_src[:, 1]))
                    torch.testing.assert_close(f_tgt[:, 1], -torch.ones_like(f_tgt[:, 1]))
                    op = enc_mod._operator(enc_mod.layers[0], enc_mod.layers[0].norm(h0),
                                           data.edge_index, rel, self_inv[data.edge_type],
                                           groups_f, weights, data.num_nodes, node_type=data.node_type)
                    x = torch.randn(data.num_nodes, enc_mod.k, enc_mod.ds)
                    y = torch.randn(data.num_nodes, enc_mod.k, enc_mod.ds)
                    dx = enc_mod._delta_hat(op, data.edge_index, x, data.num_nodes)
                    dy = enc_mod._delta_hat(op, data.edge_index, y, data.num_nodes)
                    self.assertAlmostEqual(float((x * dy).sum()), float((dx * y).sum()), places=4)
                    quad = float((x * dx).sum())
                    norm2 = float((x * x).sum())
                    self.assertGreaterEqual(quad, -1e-5)
                    self.assertLessEqual(quad, 2.0 * norm2 + 1e-4)
                model.train()
                loss = torch.nn.functional.cross_entropy(
                    model(data, epoch=0).logits[data.target_train_mask], data.target_y[data.target_train_mask]
                )
                loss.backward()
                self.assertTrue(bool(torch.isfinite(loss)))
                groups = build_parameter_groups(model, cfg)
                self.assertEqual(sum(len(g["params"]) for g in groups), len(list(model.parameters())))

        # 2. Pruned label channels + gated fusion (zero-init parity) + multilabel logit norm
        cfg_base = GOLDEN._config(model={"propagation": "explicit_anchored", "explicit_layers": 2, "d": 8})
        cfg_gated = GOLDEN._config(model={
            "propagation": "explicit_anchored", "explicit_layers": 2, "d": 8,
            "label_channel_hops": 4, "label_channel_prune_backtrack": True,
            "label_channel_fusion": "gated",
        })
        data = GOLDEN._nc_graph(cfg_gated)
        specs_full = build_label_channel_specs(data, max_hops=4, prune_backtrack=False)
        specs_pruned = build_label_channel_specs(data, max_hops=4, prune_backtrack=True)
        self.assertLessEqual(len(specs_pruned), len(specs_full))
        lc = compute_label_channels(data, max_hops=4, prune_backtrack=True)
        torch.manual_seed(0)
        m0 = build_model(cfg_base, data)
        torch.manual_seed(0)
        mg = build_model(cfg_gated, data)
        m0.eval(); mg.eval()
        with torch.no_grad():
            torch.testing.assert_close(m0(data).logits, mg(dc_replace(data, label_channels=lc)).logits, atol=1e-6, rtol=0)
        mg.train()
        loss = torch.nn.functional.cross_entropy(
            mg(dc_replace(data, label_channels=lc)).logits[data.target_train_mask], data.target_y[data.target_train_mask]
        )
        loss.backward()
        self.assertGreater(float(mg.label_channel_head.out.weight.grad.abs().sum()), 0.0)

        # 3. LP batch target-edge masking removes batch positives from edge_index and face_groups
        with tempfile.TemporaryDirectory() as tmp:
            GOLDEN._write_tiny_lastfm(Path(tmp))
            cfg_lp = GOLDEN._config(
                model=_model_keys("diag", "full"),
                data={"root": tmp, "wisp_walks_per_anchor": 4, "lp_mask_train_edges": True,
                      "feature_normalization": "row"},
                dataset="lastfm",
            )
            dlp = build_link_prediction_dataset(cfg_lp)
            n = int(dlp.num_nodes)
            batch_pos = dlp.train_pos_edge_index[:, :2]
            masked = LinkPredictionTrainer._mask_batch_edges(None, dlp, batch_pos)  # type: ignore[arg-type]
            m_keys = set((torch.minimum(masked.edge_index[0], masked.edge_index[1]) * n
                          + torch.maximum(masked.edge_index[0], masked.edge_index[1])).tolist())
            p_keys = set((torch.minimum(batch_pos[0], batch_pos[1]) * n
                          + torch.maximum(batch_pos[0], batch_pos[1])).tolist())
            self.assertEqual(len(m_keys & p_keys), 0)
            for g in masked.face_groups:
                if g.num_faces > 0:
                    self.assertLess(int(g.face_edge_index.max()), masked.edge_index.size(1))

    def test_phase2_ortho2_multiview_gated_fast_and_stratified_wisp(self) -> None:
        from dataclasses import replace as dc_replace
        from src.data.label_channels import compute_label_channels
        from src.data.wisp_sampler import build_action_graph, sample_wisp_walks

        cfg, data, model = _nc(
            "ortho2", "full",
            explicit_layers=2,
            explicit_two_branch=True,
            explicit_aug_degree=True,
            explicit_readout_mode="multi_view",
            label_channel_hops=2,
            label_channel_prune_backtrack=True,
            label_channel_fusion="gated_fast",
        )
        lc = compute_label_channels(data, max_hops=2, prune_backtrack=True)
        data_lc = dc_replace(data, label_channels=lc)
        # Rebuild model with num_label_channels populated
        from src.models.h2snn_model import build_model
        torch.manual_seed(0)
        model = build_model(cfg, data_lc)
        enc = model.explicit_encoder
        assert enc is not None

        # 1. ortho2 maps are exact SO(2) rotations (F^T F == I_2), and angle-only operator matches 2x2 matrix ref
        model.eval()
        with torch.no_grad():
            h0 = model.encode_nodes(data.x, data.node_type)
            groups_f = tuple(g for g in data.face_groups if g.num_faces > 0)
            weights = [torch.rand(g.num_faces, enc.k) + 0.5 for g in groups_f]
            rel = model.relation_embedding.weight[data.edge_type]
            self_inv = torch.zeros(model.relation_embedding.weight.size(0), dtype=torch.bool)
            x_ln = enc.layers[0].norm(h0)
            f_src, f_tgt = enc.maps(x_ln, data.edge_index, rel, self_inv[data.edge_type])
            eye2 = torch.eye(2, dtype=f_src.dtype, device=f_src.device)
            torch.testing.assert_close(f_src.transpose(-1, -2) @ f_src, eye2.expand_as(f_src), atol=1e-5, rtol=0)
            torch.testing.assert_close(f_tgt.transpose(-1, -2) @ f_tgt, eye2.expand_as(f_tgt), atol=1e-5, rtol=0)
            op = enc._operator(enc.layers[0], x_ln, data.edge_index, rel,
                               self_inv[data.edge_type], groups_f, weights, data.num_nodes,
                               node_type=data.node_type)
            x_probe = torch.randn(data.num_nodes, enc.k, enc.ds)
            y_probe = torch.randn(data.num_nodes, enc.k, enc.ds)
            dx = enc._delta_hat(op, data.edge_index, x_probe, data.num_nodes)
            dy = enc._delta_hat(op, data.edge_index, y_probe, data.num_nodes)
            self.assertAlmostEqual(float((x_probe * dy).sum()), float((dx * y_probe).sum()), places=4)
            quad = float((x_probe * dx).sum())
            self.assertGreaterEqual(quad, -1e-5)
            self.assertLessEqual(quad, 2.0 * float((x_probe * x_probe).sum()) + 1e-4)

            # Compare fast angle-only _operator + _delta_hat vs explicit 2x2 matrix path
            from src.models.explicit_sheaf import _gram, _mv, _mtv
            u, v = data.edge_index[0], data.edge_index[1]
            deg_ref = x_ln.new_zeros((data.num_nodes, enc.k, 2, 2))
            deg_ref.index_add_(0, u, _gram(f_src))
            deg_ref.index_add_(0, v, _gram(f_tgt))
            gamma = torch.nn.functional.softplus(enc.layers[0].theta_gamma) if enc.layers[0].theta_gamma is not None else 1.0
            paths_ref = enc._build_path_terms(f_src, f_tgt, groups_f, weights, deg_ref, gamma, node_type=data.node_type)
            inv_ref = enc._inv_sqrt_degree(deg_ref)
            xt_ref = _mv(inv_ref, x_probe)
            e_ref = torch.zeros_like(xt_ref)
            diff_ref = _mv(f_src, xt_ref[u]) - _mv(f_tgt, xt_ref[v])
            e_ref.index_add_(0, u, _mtv(f_src, diff_ref))
            e_ref.index_add_(0, v, -_mtv(f_tgt, diff_ref))
            p_ref = torch.zeros_like(xt_ref)
            for nodes_p, t_p, w_k_p, _, _ in paths_ref:
                tx_p = _mv(t_p, xt_ref[nodes_p])
                c_p = w_k_p.view(-1, 1, enc.k, 1) * _mtv(t_p, tx_p - tx_p.mean(dim=1, keepdim=True))
                p_ref.index_add_(0, nodes_p.reshape(-1), gamma * c_p.flatten(0, 1))
            dx_ref = _mv(inv_ref, e_ref + p_ref)
            torch.testing.assert_close(dx, dx_ref, atol=1e-5, rtol=1e-5)

        # 2. multi_view + gated_fast: step-0 gradients reach mv_proj, edge_mlp, AND channel_logits (no dead-start!)
        model.train()
        out = model(data_lc, epoch=0)
        self.assertTrue(torch.isfinite(out.logits).all())
        loss = torch.nn.functional.cross_entropy(out.logits[data.target_train_mask], data.target_y[data.target_train_mask])
        loss.backward()
        self.assertGreater(float(enc.mv_proj.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.label_channel_head.channel_logits.grad.abs().sum()), 0.0)
        self.assertGreater(float(enc.edge_mlp[-1].weight.grad.abs().sum()), 0.0)

        # 3. Stratified WISP allocates at most 2 walks per length in {2, 3, 4} when r=6 (before dead-end filter)
        graph = build_action_graph(data.edge_index, data.edge_type, data.num_nodes, ())
        anchors = torch.arange(min(4, data.num_nodes))
        draw = sample_wisp_walks(graph, data.node_type, anchors, walks_per_anchor=6, max_length=4,
                                 generator=0, stratified=True)
        self.assertGreater(draw.length.numel(), 0)
        for a in anchors.tolist():
            sub = draw.length[draw.anchor == a]
            counts = [(sub == L).sum().item() for L in (2, 3, 4)]
            self.assertTrue(all(c <= 2 for c in counts), f"anchor {a} imbalanced counts: {counts}")

    def test_rel_norm_symmetric_psd_spectral_bound_and_grads(self) -> None:
        from src.builders import build_parameter_groups

        for map_type in ("diag", "ortho2", "general2"):
            with self.subTest(map_type=map_type):
                cfg, data, model = _nc(
                    map_type, "full", d=8, explicit_layers=2,
                    explicit_two_branch=True, explicit_path_layers=2,
                    explicit_aug_degree=True, explicit_rel_norm=True,
                    explicit_readout_mode="multi_view",
                    featureless_init="type_only",
                )
                enc = model.explicit_encoder
                assert enc is not None and enc.rel_norm_logits is not None
                # Randomize relation logits to test arbitrary positive w_r
                with torch.no_grad():
                    enc.rel_norm_logits.copy_(torch.linspace(-1.5, 2.0, enc.num_relations))
                model.eval()
                with torch.no_grad():
                    h0 = model.encode_nodes(data.x, data.node_type)
                    rel = model.relation_embedding.weight[data.edge_type]
                    si = torch.zeros(model.relation_embedding.weight.size(0), dtype=torch.bool)
                    if model.self_inverse_relations:
                        si[list(model.self_inverse_relations)] = True
                    op = enc._operator_rel_norm(
                        enc.layers[0], enc.layers[0].norm(h0), data.edge_index, data.edge_type,
                        rel, si[data.edge_type], (), (), data.num_nodes, node_type=data.node_type,
                    )
                    torch.manual_seed(17)
                    x_probe = torch.randn(data.num_nodes, enc.k, enc.ds)
                    y_probe = torch.randn(data.num_nodes, enc.k, enc.ds)
                    dx = enc._delta_hat(op, data.edge_index, x_probe, data.num_nodes)
                    dy = enc._delta_hat(op, data.edge_index, y_probe, data.num_nodes)
                    # Exact symmetry and spectrum in [0, 2]
                    self.assertAlmostEqual(float((x_probe * dy).sum()), float((dx * y_probe).sum()), places=4)
                    quad = float((x_probe * dx).sum())
                    self.assertGreaterEqual(quad, -1e-5)
                    self.assertLessEqual(quad, 2.0 * float((x_probe * x_probe).sum()) + 1e-4)

                # Gradient flow into rel_norm_logits & membership in scalar_parameters()
                self.assertIn(id(enc.rel_norm_logits), [id(p) for p in model.scalar_parameters()])
                model.train()
                out = model(data, epoch=0)
                loss = torch.nn.functional.cross_entropy(
                    out.logits[data.target_train_mask], data.target_y[data.target_train_mask]
                )
                loss.backward()
                self.assertTrue(bool(torch.isfinite(loss)))
                self.assertIsNotNone(enc.rel_norm_logits.grad)
                self.assertGreater(float(enc.rel_norm_logits.grad.abs().sum()), 0.0)
                groups = build_parameter_groups(model, cfg)
                self.assertEqual(sum(len(g["params"]) for g in groups), len(list(model.parameters())))

    def test_v7_pure_sheaf_spectral_upgrades(self) -> None:
        from dataclasses import replace
        from src.builders import build_parameter_groups

        for map_type in ("diag", "ortho2"):
            with self.subTest(map_type=map_type):
                cfg, data, model = _nc(
                    map_type, "full", d=8, explicit_layers=3,
                    explicit_two_branch=True, explicit_path_layers=2,
                    explicit_aug_degree=True, explicit_rel_norm=True,
                    explicit_rel_norm_mode="channel",
                    explicit_no_weight=True,
                    explicit_free_beta=True,
                    classifier_type="linear",
                    use_label_reuse=True,
                    featureless_init="type_only",
                )
                enc = model.explicit_encoder
                assert enc is not None and enc.rel_norm_logits is not None
                # 1. W_t == Identity (no_weight=True)
                self.assertIsInstance(enc.layers[0].weight, torch.nn.Identity)
                self.assertIsInstance(enc.path_layers_list[0].weight, torch.nn.Identity)
                # 2. free_beta puts layer_weights & path_layer_weights in scalar_parameters()
                scalar_ids = {id(p) for p in model.scalar_parameters()}
                self.assertIn(id(enc.layer_weights), scalar_ids)
                self.assertIn(id(enc.path_layer_weights), scalar_ids)
                self.assertIn(id(enc.rel_norm_logits), scalar_ids)
                # 3. linear classifier head has exactly Dropout + 1 Linear
                self.assertEqual(len(model.readout), 2)
                self.assertIsInstance(model.readout[1], torch.nn.Linear)
                # 4. channel-wise rel_norm has shape [R, K] and satisfies exact symmetry & spectrum in [0, 2]
                self.assertEqual(tuple(enc.rel_norm_logits.shape), (enc.num_relations, enc.k))
                with torch.no_grad():
                    torch.manual_seed(9)
                    enc.rel_norm_logits.copy_(torch.randn_like(enc.rel_norm_logits))
                model.eval()
                with torch.no_grad():
                    h0 = model.encode_nodes(data.x, data.node_type)
                    rel = model.relation_embedding.weight[data.edge_type]
                    si = torch.zeros(model.relation_embedding.weight.size(0), dtype=torch.bool)
                    if model.self_inverse_relations:
                        si[list(model.self_inverse_relations)] = True
                    op = enc._operator_rel_norm(
                        enc.layers[0], enc.layers[0].norm(h0), data.edge_index, data.edge_type,
                        rel, si[data.edge_type], (), (), data.num_nodes, node_type=data.node_type,
                    )
                    x_p = torch.randn(data.num_nodes, enc.k, enc.ds)
                    y_p = torch.randn(data.num_nodes, enc.k, enc.ds)
                    dx = enc._delta_hat(op, data.edge_index, x_p, data.num_nodes)
                    dy = enc._delta_hat(op, data.edge_index, y_p, data.num_nodes)
                    self.assertAlmostEqual(float((x_p * dy).sum()), float((dx * y_p).sum()), places=4)
                    quad = float((x_p * dx).sum())
                    self.assertGreaterEqual(quad, -1e-5)
                    self.assertLessEqual(quad, 2.0 * float((x_p * x_p).sum()) + 1e-4)
                # 5. End-to-end forward/backward with Sheaf-native label_reuse
                label_in = torch.nn.functional.one_hot(data.target_y.long(), data.num_classes).float()
                label_in = label_in * data.target_train_mask.unsqueeze(1).float()
                data_lr = replace(data, label_input=label_in)
                model.train()
                out = model(data_lr, epoch=0)
                loss = torch.nn.functional.cross_entropy(
                    out.logits[data.target_train_mask], data.target_y[data.target_train_mask]
                )
                loss.backward()
                self.assertTrue(bool(torch.isfinite(loss)))
                self.assertGreater(float(enc.rel_norm_logits.grad.abs().sum()), 0.0)
                self.assertGreater(float(enc.layer_weights.grad.abs().sum()), 0.0)
                self.assertGreater(float(model.node_encoder.label_encoder.weight.grad.abs().sum()), 0.0)
                groups = build_parameter_groups(model, cfg)
                self.assertEqual(sum(len(g["params"]) for g in groups), len(list(model.parameters())))


if __name__ == "__main__":
    unittest.main()
