"""Unit tests for H2S-NN v7.2 Phase A3:
  1. explicit_map_learner='relation_only' (diag only, zero unused edge_mlp, init=tanh(1),
     self-inverse orientation invariance, finite nonzero gradients, path transport consistency).
  2. explicit_path_res_gate=True (init=0.25, base LR group NOT scalar_parameters, finite nonzero grad,
     exact effective_structural_residual_rms scaling, knockout equals B9/B10).
  3. Diagnostic naming fix: target_ego_gate_mean / target_edge_gate_mean / target_structural_gate_mean
     logged in residual sum mode without mislabeling target_path_gate_mean.
  4. B10 matched control parity (B7 knockout == B10 identical weights).
  5. Phase A3 arm config validation and optimizer grouping across all ACM & DBLP arms.
"""
from __future__ import annotations

import math
import unittest

import torch

from scripts.run_v72_phase_a3 import build_a3_arms
from src.builders import build_optimizer, build_parameter_groups
from src.configs.config import TrainConfig, without_default_pack_keys
from src.models.explicit_sheaf import ExplicitPathSheafEncoder
from src.models.h2snn_model import H2SNN
from tests.test_v72_fixes import _make_cfg, _toy_graph


class TestV72PhaseA3(unittest.TestCase):
    def test_relation_only_init_no_edge_mlp_grads_and_transport(self) -> None:
        x, nt, ei, et, fgs, dims = _toy_graph()
        cfg = _make_cfg(explicit_map_learner="relation_only", explicit_map_type="diag", explicit_path_residual=True)
        model = H2SNN(cfg, dims)
        assert model.explicit_encoder is not None
        self.assertIsNone(model.explicit_encoder.edge_mlp)
        self.assertIsNotNone(model.explicit_encoder.rel_map_raw)
        self.assertEqual(tuple(model.explicit_encoder.rel_map_raw.shape), (2, 32))

        # Exact init tanh(1.0) matching edge_mlp zero-init
        rel = model.relation_embedding.weight[et]
        si = torch.zeros(et.size(0), dtype=torch.bool)
        f_src, f_tgt = model.explicit_encoder.maps(torch.randn(12, 16), ei, rel, si, edge_type=et)
        expected = math.tanh(1.0)
        self.assertTrue(torch.allclose(f_src, torch.full_like(f_src, expected), atol=1e-6))
        self.assertTrue(torch.allclose(f_tgt, torch.full_like(f_tgt, expected), atol=1e-6))

        # Forward + backward finite nonzero grads on rel_map_raw & path transport consistent
        model.train()
        enc = model.encode(x, nt, ei, et, fgs, x.size(0))
        self.assertTrue(torch.isfinite(enc.representation).all())
        self.assertIn("transport_norm_L2", model.last_path_stats)
        self.assertGreater(model.last_path_stats["transport_norm_L2"], 0.0)
        loss = enc.representation.pow(2).mean()
        loss.backward()
        g = model.explicit_encoder.rel_map_raw.grad
        self.assertIsNotNone(g)
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(float(g.abs().sum()), 0.0)

        # Rejects ortho2 for now
        with self.assertRaises(ValueError):
            _make_cfg(explicit_map_learner="relation_only", explicit_map_type="ortho2")

    def test_relation_only_self_inverse_orientation_invariance(self) -> None:
        torch.manual_seed(13)
        num_nodes, d = 8, 12
        enc = ExplicitPathSheafEncoder(
            d=d, d_r=4, layers=2, map_type="diag", alpha_init=0.1, dropout=0.0,
            num_relations=2, map_learner="relation_only", rel_norm=True,
        )
        assert enc.rel_map_raw is not None
        with torch.no_grad():
            enc.rel_map_raw.normal_(0.0, 0.5)
        h0 = torch.randn(num_nodes, d)
        ei = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 0, 5, 6]], dtype=torch.long)
        et = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
        si = torch.tensor([True, True, True, False, False, False], dtype=torch.bool)
        rel = torch.randn(6, 4)

        # Flip edges 0 and 2 of self-inverse relation 0
        ei_flip = ei.clone()
        ei_flip[:, 0] = ei_flip[[1, 0], 0]
        ei_flip[:, 2] = ei_flip[[1, 0], 2]

        enc.eval()
        with torch.no_grad():
            z1 = enc(h0, ei, rel, si, (), (), num_nodes, edge_type=et)
            z2 = enc(h0, ei_flip, rel, si, (), (), num_nodes, edge_type=et)
        self.assertTrue(torch.allclose(z1, z2, atol=1e-6))

        # Flipping directed relation 1 edge MUST change output
        ei_dir = ei.clone()
        ei_dir[:, 3] = ei_dir[[1, 0], 3]
        with torch.no_grad():
            z3 = enc(h0, ei_dir, rel, si, (), (), num_nodes, edge_type=et)
        self.assertFalse(torch.allclose(z1, z3, atol=1e-5))

    def test_learnable_structural_gate_init_base_lr_grad_and_diagnostics(self) -> None:
        x, nt, ei, et, fgs, dims = _toy_graph()
        cfg = _make_cfg(
            explicit_readout_mode="sum",
            explicit_path_residual=True,
            explicit_path_res_gate=True,
            explicit_path_res_gate_init=0.25,
        )
        torch.manual_seed(21)
        model = H2SNN(cfg, dims)
        assert model.explicit_encoder is not None
        assert model.explicit_encoder.theta_res_gate is not None

        # Init == 0.25 and NOT in scalar_parameters (stays in base LR group)
        self.assertAlmostEqual(float(torch.sigmoid(model.explicit_encoder.theta_res_gate)), 0.25, places=6)
        scalar_ids = {id(p) for p in model.scalar_parameters()}
        self.assertNotIn(id(model.explicit_encoder.theta_res_gate), scalar_ids)
        groups = build_parameter_groups(model, cfg)
        base_ids = {id(p) for p in groups[0]["params"]}
        self.assertIn(id(model.explicit_encoder.theta_res_gate), base_ids)

        # Forward + backward finite nonzero grad + clean diagnostic names
        model.train()
        enc = model.encode(x, nt, ei, et, fgs, x.size(0))
        st = model.last_path_stats
        self.assertIn("target_ego_gate_mean", st)
        self.assertIn("target_edge_gate_mean", st)
        self.assertIn("target_structural_gate_mean", st)
        self.assertNotIn("target_path_gate_mean", st)
        self.assertAlmostEqual(st["target_ego_gate_mean"] + st["target_edge_gate_mean"], 1.0, places=5)
        self.assertAlmostEqual(st["target_structural_gate_mean"], 0.25, places=5)
        self.assertAlmostEqual(
            st["effective_structural_residual_rms"],
            0.25 * st["structural_residual_norm_rms"],
            places=5,
        )
        enc.representation.pow(2).mean().backward()
        g = model.explicit_encoder.theta_res_gate.grad
        self.assertIsNotNone(g)
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(float(g.abs()), 0.0)

        # Knockout matches B9/B10 identically
        model.eval()
        cfg_ko = _make_cfg(
            explicit_readout_mode="sum",
            explicit_path_residual=True,
            explicit_path_res_gate=True,
            explicit_path_res_gate_init=0.25,
            arm="no_path_cells",
        )
        m_ko = H2SNN(cfg_ko, dims)
        m_ko.load_state_dict(model.state_dict())
        m_ko.eval()
        with torch.no_grad():
            r1 = model.encode(x, nt, ei, et, (), x.size(0)).representation
            r2 = m_ko.encode(x, nt, ei, et, fgs, x.size(0)).representation
        self.assertTrue(torch.allclose(r1, r2, atol=1e-7))

    def test_b10_matched_control_for_b7_and_a3_optimizer_groups(self) -> None:
        x, nt, ei, et, fgs, dims = _toy_graph()
        for mode in ("multi_view", "sum"):
            cfg_b7 = _make_cfg(explicit_readout_mode=mode, explicit_path_residual=True, explicit_share_weight=False, explicit_w_rank=8, arm="full")
            cfg_b10 = _make_cfg(explicit_readout_mode=mode, explicit_path_residual=True, explicit_share_weight=False, explicit_w_rank=8, arm="no_path_cells")
            torch.manual_seed(31)
            m7 = H2SNN(cfg_b7, dims)
            m10 = H2SNN(cfg_b10, dims)
            m10.load_state_dict(m7.state_dict())
            m7.eval()
            m10.eval()
            with torch.no_grad():
                r7 = m7.encode(x, nt, ei, et, (), x.size(0)).representation
                r10 = m10.encode(x, nt, ei, et, fgs, x.size(0)).representation
            self.assertTrue(torch.allclose(r7, r10, atol=1e-7))

        # Optimizer groups across all Phase A3 arms
        for cell in ("acm", "dblp"):
            for name, raw in build_a3_arms(cell, "data"):
                raw["device"] = "cpu"
                cfg = TrainConfig.from_dict(raw)
                model = H2SNN(cfg, dims)
                groups = build_parameter_groups(model, cfg)
                seen = [id(p) for g in groups for p in g["params"]]
                all_ids = [id(p) for p in model.parameters()]
                self.assertEqual(len(seen), len(set(seen)), msg=f"Dup in {cell} {name}")
                self.assertEqual(set(seen), set(all_ids), msg=f"Mismatch in {cell} {name}")
                build_optimizer(model, cfg)

        # New defaults stripped cleanly from pack keys
        stripped = without_default_pack_keys({
            "model": {"explicit_path_res_gate": False, "explicit_path_res_gate_init": 0.25, "explicit_map_learner": "edge_mlp"}
        })
        self.assertEqual(stripped.get("model", {}), {})

    def test_unified_v72_optuna_space_all_tasks(self) -> None:
        import optuna
        from scripts.run_h2snn_v5_optuna import apply_params_v6, arm_base, suggest_params

        for cell, task_type in (("acm", "node_classification"), ("dblp", "node_classification"),
                                ("imdb", "node_classification"), ("imdb_ma", "link_prediction")):
            raw_ctrl = {
                "data": {"dataset_name": cell, "task_type": task_type, "root": "data"},
                "model": {"propagation": "explicit_anchored"},
                "optim": {"name": "adamw", "lr": 1e-3, "weight_decay": 1e-4},
                "device": "cpu",
            }
            if task_type == "link_prediction":
                raw_ctrl["data"]["target_relation"] = ["movie", "rel_2", "actor"]
            base = arm_base(raw_ctrl, "unified_v72")
            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=42))
            for _ in range(12):
                tr = study.ask()
                p = suggest_params(tr, arm="unified_v72", task_type=task_type, cell=cell)
                resolved = apply_params_v6(base, p)
                cfg = TrainConfig.from_dict(resolved)
                self.assertEqual(cfg.model.explicit_map_learner, "edge_mlp")
                if cfg.model.explicit_path_residual and cfg.model.explicit_readout_mode == "sum":
                    self.assertTrue(cfg.model.explicit_path_res_gate)
                else:
                    self.assertFalse(cfg.model.explicit_path_res_gate)
                if task_type == "link_prediction":
                    self.assertTrue(cfg.model.explicit_path_residual)
                    self.assertEqual(cfg.optim.ema_decay, 0.0)
                study.tell(tr, 0.5)

    def test_unified_v72b_optuna_space_all_tasks(self) -> None:
        import optuna
        from scripts.run_h2snn_v5_optuna import apply_params_v6, arm_base, suggest_params

        seen_walks: set[int] = set()
        seen_transports: set[str] = set()
        seen_label_modes: set[str] = set()
        seen_ranks: set[int] = set()
        for cell, task_type in (("acm", "node_classification"), ("dblp", "node_classification"),
                                ("imdb", "node_classification"), ("imdb_ma", "link_prediction")):
            raw_ctrl = {
                "data": {"dataset_name": cell, "task_type": task_type, "root": "data"},
                "model": {"propagation": "explicit_anchored"},
                "optim": {"name": "adamw", "lr": 1e-3, "weight_decay": 1e-4},
                "device": "cpu",
            }
            if task_type == "link_prediction":
                raw_ctrl["data"]["target_relation"] = ["movie", "rel_2", "actor"]
            base = arm_base(raw_ctrl, "unified_v72b")
            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=7))
            for _ in range(30):
                tr = study.ask()
                p = suggest_params(tr, arm="unified_v72b", task_type=task_type, cell=cell)
                resolved = apply_params_v6(base, p)
                cfg = TrainConfig.from_dict(resolved)
                self.assertEqual(cfg.model.explicit_map_learner, "edge_mlp")
                seen_walks.add(cfg.data.wisp_walks_per_anchor)
                seen_transports.add(cfg.model.explicit_path_transport)
                seen_ranks.add(cfg.model.explicit_w_rank)
                if task_type != "link_prediction":
                    seen_label_modes.add(p["label_mode"])
                    # Mutual exclusivity of label_reuse and label_channel_hops
                    self.assertFalse(cfg.model.use_label_reuse and cfg.model.label_channel_hops > 0)
                else:
                    self.assertTrue(cfg.model.explicit_path_residual)
                    self.assertEqual(cfg.optim.ema_decay, 0.0)
                if cfg.model.explicit_path_residual and cfg.model.explicit_readout_mode == "sum":
                    self.assertTrue(cfg.model.explicit_path_res_gate)
                else:
                    self.assertFalse(cfg.model.explicit_path_res_gate)
                study.tell(tr, 0.5)
        self.assertTrue({2, 4}.issubset(seen_walks), seen_walks)
        self.assertEqual(seen_transports, {"tanh", "unit"})
        self.assertIn(8, seen_ranks)
        self.assertEqual(seen_label_modes, {"none", "reuse", "ch2", "ch3", "ch4"})


if __name__ == "__main__":
    unittest.main()
