"""Unit tests T1-T12 for H2S-NN v7.2 architectural upgrades and Phase A2 runner.

Covers:
  T1  Backward compatibility (explicit_path_residual=False, checkpoint_tie_break='none')
  T2  Zero diffusion => R_p == 0
  T3  Zero-preserving parameter-free Soft-RMS (0 -> 0, Jacobian I at 0, RMS <= 1)
  T4  Small residual stability (1e-6 not amplified)
  T5  Gradient flow into path encoder/gate/layers/betas (sum & multi_view, no dead beta row)
  T6  Matched ego-only control: B6 knockout == B9 with identical weights (sum & multi_view)
  T7  Edge orientation invariance of _rel_1hop_term on self-inverse relations
  T8  Phase A2 replay_metrics_rows uses exact best_epoch under checkpoint smoothing
  T9  Deterministic val_loss tie-breaking in Checkpointer (default vs val_loss)
  T10 Optimizer parameter grouping (no duplicates, complete coverage across B0..B9)
  T11 Weight sharing identity & exact W identity deviation / Frobenius norm diagnostics
  T12 Checkpoint save/reload reproduces exact logits & diagnostics
"""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.run_v72_phase_a2 import build_arms, replay_metrics_rows
from src.builders import build_optimizer, build_parameter_groups
from src.configs.config import TrainConfig, without_default_pack_keys
from src.data.structures import FaceGroup
from src.models.explicit_sheaf import ExplicitPathSheafEncoder, soft_rms
from src.models.h2snn_model import H2SNN, ModelDims
from src.utils.checkpointer import Checkpointer


def _toy_graph(seed: int = 7, num_nodes: int = 12, in_dim: int = 10):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(num_nodes, in_dim, generator=g)
    nt = torch.tensor([0] * 6 + [1] * 6, dtype=torch.long)
    ei = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
         [6, 7, 8, 9, 10, 11, 1, 2, 3, 4, 5, 0]],
        dtype=torch.long,
    )
    et = torch.tensor([0] * 6 + [1] * 6, dtype=torch.long)
    fg2 = FaceGroup(
        template_name="wisp_L2",
        node_type_sequence=(),
        face_node_index=torch.tensor([[0, 6, 1], [1, 7, 2], [2, 8, 3], [3, 9, 4]], dtype=torch.long),
        face_edge_index=torch.tensor([[0, 6], [1, 7], [2, 8], [3, 9]], dtype=torch.long),
        relation_index=torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=torch.long),
        face_edge_sign=torch.tensor([[1, 1], [1, 1], [1, 1], [1, 1]], dtype=torch.long),
        path_weight=torch.ones(4),
    )
    dims = ModelDims(
        in_channels=in_dim,
        num_node_types=2,
        num_relations=2,
        num_classes=3,
        num_nodes=num_nodes,
        type_input_dims=(in_dim, in_dim),
        type_num_nodes=(6, 6),
        type_offsets=(0, 6),
        face_lengths=(2,),
        self_inverse_relations=(),
        path_actions=False,
        target_node_type_id=0,
    )
    return x, nt, ei, et, (fg2,), dims


def _make_cfg(**model_overrides) -> TrainConfig:
    model = {
        "d": 16,
        "d_r": 8,
        "propagation": "explicit_anchored",
        "arm": "full",
        "explicit_layers": 4,
        "explicit_path_layers": 2,
        "explicit_map_type": "diag",
        "explicit_static_maps": True,
        "explicit_two_branch": True,
        "explicit_readout_mode": "multi_view",
        "explicit_aug_degree": True,
        "explicit_rel_norm": True,
        "explicit_rel_norm_mode": "scalar",
        "explicit_share_weight": True,
        "explicit_w_rank": 0,
        "explicit_free_beta": True,
        "explicit_layer_dropout": 0.0,
        "encoder_dropout": 0.0,
        "classifier_dropout": 0.0,
        "classifier_type": "linear",
        "featureless_init": "type_only",
    }
    model.update(model_overrides)
    return TrainConfig.from_dict({
        "data": {"dataset_name": "acm", "root": "data"},
        "model": model,
        "device": "cpu",
    })


class TestV72Fixes(unittest.TestCase):
    def test_t1_backward_compatibility(self) -> None:
        cfg = _make_cfg(explicit_path_residual=False, explicit_readout_mode="multi_view")
        self.assertFalse(cfg.model.explicit_path_residual)
        self.assertEqual(cfg.checkpoint_tie_break, "none")
        # Default pack keys strip new defaults cleanly
        stripped = without_default_pack_keys({"model": {"explicit_path_residual": False}, "checkpoint_tie_break": "none"})
        self.assertNotIn("checkpoint_tie_break", stripped)
        self.assertNotIn("explicit_path_residual", stripped.get("model", {}))

        x, nt, ei, et, fgs, dims = _toy_graph()
        torch.manual_seed(0)
        model = H2SNN(cfg, dims)
        assert model.explicit_encoder is not None
        self.assertEqual(tuple(model.explicit_encoder.path_layer_weights.shape), (3, 16))
        self.assertIsNotNone(model.explicit_encoder.mv_norm_path)
        out = model.encode(x, nt, ei, et, fgs, x.size(0))
        self.assertTrue(torch.isfinite(out.representation).all())

    def test_t2_zero_diffusion_gives_zero_residual(self) -> None:
        x, nt, ei, et, fgs, dims = _toy_graph()
        for mode in ("multi_view", "sum"):
            cfg = _make_cfg(explicit_path_residual=True, explicit_readout_mode=mode)
            torch.manual_seed(1)
            model = H2SNN(cfg, dims)
            model.eval()
            # Force Delta_p == 0 by setting face weights to zero via path_weight=0
            zero_fg = FaceGroup(
                template_name=fgs[0].template_name,
                node_type_sequence=fgs[0].node_type_sequence,
                face_node_index=fgs[0].face_node_index,
                face_edge_index=fgs[0].face_edge_index,
                relation_index=fgs[0].relation_index,
                face_edge_sign=fgs[0].face_edge_sign,
                path_weight=torch.zeros_like(fgs[0].path_weight),
            )
            with torch.no_grad():
                out_z = model.encode(x, nt, ei, et, (zero_fg,), x.size(0))
                stats_z = dict(model.last_path_stats)
                out_empty = model.encode(x, nt, ei, et, (), x.size(0))
            self.assertLess(stats_z["structural_residual_rms"], 1e-6)
            self.assertLess(stats_z["structural_residual_norm_rms"], 1e-6)
            self.assertTrue(torch.allclose(out_z.representation, out_empty.representation, atol=1e-6))

    def test_t3_soft_rms_zero_jacobian_and_bound(self) -> None:
        z = torch.zeros(4, 16, dtype=torch.float64)
        self.assertTrue(torch.equal(soft_rms(z), torch.zeros_like(z)))

        # Jacobian at origin == I_d
        v0 = torch.zeros(8, dtype=torch.float64, requires_grad=True)
        jac = torch.autograd.functional.jacobian(soft_rms, v0)
        self.assertTrue(torch.allclose(jac, torch.eye(8, dtype=torch.float64), atol=1e-12))

        # Bounded RMS <= 1 even for huge inputs
        big = torch.randn(10, 32) * 1e4
        out_big = soft_rms(big)
        rms = out_big.square().mean(dim=-1).sqrt()
        self.assertTrue(bool((rms <= 1.0 + 1e-5).all()))

    def test_t4_small_residual_not_amplified(self) -> None:
        small = torch.randn(8, 32) * 1e-6
        out = soft_rms(small)
        ratio = float(out.norm() / small.norm().clamp_min(1e-12))
        self.assertAlmostEqual(ratio, 1.0, places=5)
        self.assertLess(float(out.abs().max()), 1e-5)

    def test_t5_gradient_flow_and_no_dead_path_beta(self) -> None:
        x, nt, ei, et, fgs, dims = _toy_graph()
        for mode in ("multi_view", "sum"):
            cfg = _make_cfg(explicit_path_residual=True, explicit_readout_mode=mode, explicit_share_weight=False)
            torch.manual_seed(3)
            model = H2SNN(cfg, dims)
            model.train()
            assert model.explicit_encoder is not None
            # No dead row 0: shape is (L_p, d)
            self.assertEqual(tuple(model.explicit_encoder.path_layer_weights.shape), (2, 16))
            enc = model.encode(x, nt, ei, et, fgs, x.size(0))
            loss = enc.representation.pow(2).mean()
            loss.backward()
            # Check finite nonzero grads on path-branch parameters
            for name, p in model.named_parameters():
                if any(tok in name for tok in ("path_layer_weights", "theta_alpha_path", "path_layers_list.0.theta_eta", "path_gate.weight")):
                    self.assertIsNotNone(p.grad, msg=f"{mode}: missing grad for {name}")
                    self.assertTrue(torch.isfinite(p.grad).all(), msg=f"{mode}: non-finite grad for {name}")
                    self.assertGreater(float(p.grad.abs().sum()), 0.0, msg=f"{mode}: zero grad for {name}")

    def test_t6_matched_ego_only_control_b6_knockout_equals_b9(self) -> None:
        x, nt, ei, et, fgs, dims = _toy_graph()
        for mode in ("multi_view", "sum"):
            cfg_b6 = _make_cfg(explicit_path_residual=True, explicit_readout_mode=mode, arm="full")
            cfg_b9 = _make_cfg(explicit_path_residual=True, explicit_readout_mode=mode, arm="no_path_cells")
            torch.manual_seed(5)
            m_b6 = H2SNN(cfg_b6, dims)
            m_b9 = H2SNN(cfg_b9, dims)
            m_b9.load_state_dict(m_b6.state_dict())
            m_b6.eval()
            m_b9.eval()
            with torch.no_grad():
                rep_b6_ko = m_b6.encode(x, nt, ei, et, (), x.size(0)).representation
                rep_b9 = m_b9.encode(x, nt, ei, et, fgs, x.size(0)).representation
            self.assertTrue(torch.allclose(rep_b6_ko, rep_b9, atol=1e-7), msg=f"Mismatch in mode={mode}")

    def test_t7_rel_1hop_self_inverse_orientation_invariance(self) -> None:
        torch.manual_seed(11)
        num_nodes, d = 8, 12
        enc = ExplicitPathSheafEncoder(
            d=d, d_r=4, layers=2, map_type="diag", alpha_init=0.1, dropout=0.0,
            rel_1hop=True, num_relations=2,
        )
        assert enc.rel_1hop_weights is not None
        with torch.no_grad():
            enc.rel_1hop_weights.copy_(torch.tensor([0.7, -0.4, 1.3, 0.9]))
        h0 = torch.randn(num_nodes, d)
        # Rel 0 is self-inverse; Rel 1 is directed.
        ei = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 0, 5, 6]], dtype=torch.long)
        et = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
        si = torch.tensor([True, True, True, False, False, False], dtype=torch.bool)
        # Flip orientation of edges 0 and 2 (both self-inverse rel 0)
        ei_flip = ei.clone()
        ei_flip[:, 0] = ei_flip[[1, 0], 0]
        ei_flip[:, 2] = ei_flip[[1, 0], 2]

        out1 = enc._rel_1hop_term(h0, ei, et, si, num_nodes)
        out2 = enc._rel_1hop_term(h0, ei_flip, et, si, num_nodes)
        self.assertTrue(torch.allclose(out1, out2, atol=1e-6))

        # Flipping a directed edge (rel 1, index 3) MUST change output since forward/backward weights differ
        ei_dir_flip = ei.clone()
        ei_dir_flip[:, 3] = ei_dir_flip[[1, 0], 3]
        out3 = enc._rel_1hop_term(h0, ei_dir_flip, et, si, num_nodes)
        self.assertFalse(torch.allclose(out1, out3, atol=1e-5))

    def test_t8_phase_a2_replay_reads_exact_best_epoch_under_smoothing(self) -> None:
        # Epoch 2 has highest raw val_f1 (0.95), but smoothed-5 peaks at epoch 5 (val=0.92)
        rows = [
            {"epoch": 0, "train": {"macro_f1": 0.50, "path_update_rms": 0.1}, "val": {"macro_f1": 0.50, "loss": 0.9}, "test": {"macro_f1": 0.50}},
            {"epoch": 1, "train": {"macro_f1": 0.60, "path_update_rms": 0.2}, "val": {"macro_f1": 0.60, "loss": 0.8}, "test": {"macro_f1": 0.60}},
            {"epoch": 2, "train": {"macro_f1": 0.70, "path_update_rms": 0.3}, "val": {"macro_f1": 0.95, "loss": 0.5}, "test": {"macro_f1": 0.80}},
            {"epoch": 3, "train": {"macro_f1": 0.80, "path_update_rms": 0.4}, "val": {"macro_f1": 0.90, "loss": 0.4}, "test": {"macro_f1": 0.91}},
            {"epoch": 4, "train": {"macro_f1": 0.85, "path_update_rms": 0.5}, "val": {"macro_f1": 0.90, "loss": 0.3}, "test": {"macro_f1": 0.94}},
            {"epoch": 5, "train": {"macro_f1": 0.88, "path_update_rms": 0.6}, "val": {"macro_f1": 0.92, "loss": 0.25}, "test": {"macro_f1": 0.93}},
            {"epoch": 6, "train": {"macro_f1": 0.90, "path_update_rms": 0.7}, "val": {"macro_f1": 0.92, "loss": 0.20}, "test": {"macro_f1": 0.935}},
        ]
        # At epoch 5: trailing5 = [0.60,0.95,0.90,0.90,0.92]=0.854; at epoch 6: [0.95,0.90,0.90,0.92,0.92]=0.918
        rep = replay_metrics_rows(rows, best_epoch=5, smoothing=5)
        self.assertEqual(rep["best_epoch_verified"], 5)
        self.assertAlmostEqual(rep["train_diag_at_best_epoch"]["path_update_rms"], 0.6)
        self.assertAlmostEqual(rep["logged_test_f1_at_best_epoch"], 0.93)
        self.assertEqual(rep["oracle_epoch"], 4)
        self.assertAlmostEqual(rep["oracle_test_f1"], 0.94)
        self.assertAlmostEqual(rep["epoch_regret"], 0.01)
        self.assertEqual(rep["replay_s5_epoch"], 6)
        self.assertEqual(rep["replay_s5_loss_epoch"], 6)

    def test_t9_checkpointer_tie_breaking(self) -> None:
        m = torch.nn.Linear(4, 2)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        with tempfile.TemporaryDirectory() as tmp:
            # Default: strict '>' ignores ties even with lower loss
            cp_def = Checkpointer(Path(tmp) / "def", metric="macro_f1", mode="max")
            self.assertTrue(cp_def.save_if_best(m, opt, 0, {"macro_f1": 0.90, "loss": 0.30}))
            self.assertFalse(cp_def.save_if_best(m, opt, 1, {"macro_f1": 0.90, "loss": 0.20}))
            self.assertEqual(cp_def.load(m).epoch, 0)

            # Tie-break on val_loss: picks lower loss deterministically
            cp_tb = Checkpointer(Path(tmp) / "tb", metric="macro_f1", mode="max", tie_break_metric="loss", tie_break_mode="min")
            self.assertTrue(cp_tb.save_if_best(m, opt, 0, {"macro_f1": 0.90, "loss": 0.30}))
            self.assertTrue(cp_tb.save_if_best(m, opt, 1, {"macro_f1": 0.90, "loss": 0.20}))
            self.assertFalse(cp_tb.save_if_best(m, opt, 2, {"macro_f1": 0.90, "loss": 0.25}))
            self.assertFalse(cp_tb.save_if_best(m, opt, 3, {"macro_f1": 0.90, "loss": 0.20}))
            self.assertEqual(cp_tb.load(m).epoch, 1)

    def test_t10_optimizer_grouping_all_arms(self) -> None:
        _, _, _, _, _, dims = _toy_graph()
        for cell in ("acm", "dblp"):
            for arm_name, raw in build_arms(cell, "data"):
                raw["device"] = "cpu"
                cfg = TrainConfig.from_dict(raw)
                d_val = cfg.model.d
                dims_c = dims._replace(in_channels=10, type_input_dims=(10, 10))
                model = H2SNN(cfg, dims_c)
                groups = build_parameter_groups(model, cfg)
                seen: list[int] = []
                for g in groups:
                    for p in g["params"]:
                        seen.append(id(p))
                all_ids = [id(p) for p in model.parameters()]
                self.assertEqual(len(seen), len(set(seen)), msg=f"Duplicate param in {cell} {arm_name}")
                self.assertEqual(set(seen), set(all_ids), msg=f"Missing/extra param in {cell} {arm_name}")
                # Build optimizer cleanly without ValueError
                opt = build_optimizer(model, cfg)
                self.assertEqual(len(opt.param_groups), len(groups))
                if arm_name in ("B6", "B7", "B9") and cfg.model.explicit_readout_mode == "multi_view":
                    assert model.explicit_encoder is not None
                    self.assertIsNone(model.explicit_encoder.mv_norm_path)
                    self.assertIsNone(model.explicit_encoder.branch_gate)
                if d_val > 0 and arm_name in ("B2", "B3", "B7"):
                    self.assertEqual(cfg.model.explicit_w_rank, d_val // 2)

    def test_t11_weight_sharing_and_w_identity_deviation(self) -> None:
        x, nt, ei, et, fgs, dims = _toy_graph()
        for share, rank in ((True, 0), (False, 0), (False, 8), (True, 8)):
            cfg = _make_cfg(explicit_share_weight=share, explicit_w_rank=rank)
            model = H2SNN(cfg, dims)
            assert model.explicit_encoder is not None
            ws = [l.weight for l in model.explicit_encoder.layers]
            if share:
                self.assertTrue(all(w is ws[0] for w in ws[1:]))
            else:
                self.assertEqual(len({id(w) for w in ws}), len(ws))
            model.eval()
            with torch.no_grad():
                model.encode(x, nt, ei, et, fgs, x.size(0))
            st = model.last_path_stats
            self.assertAlmostEqual(st["edge_W_identity_deviation"], 0.0, places=6)
            self.assertAlmostEqual(st["edge_W_frobenius_norm"], math.sqrt(16.0), places=5)
            # Perturb first layer weight and verify non-zero deviation
            with torch.no_grad():
                if rank > 0:
                    ws[0].up.weight.fill_(0.1)
                    ws[0].down.weight.fill_(0.1)
                else:
                    ws[0].weight.add_(0.05)
                model.encode(x, nt, ei, et, fgs, x.size(0))
            self.assertGreater(model.last_path_stats["edge_W_identity_deviation"], 0.0)

    def test_t12_checkpoint_save_reload_exact_reproduction(self) -> None:
        x, nt, ei, et, fgs, dims = _toy_graph()
        for mode in ("multi_view", "sum"):
            cfg = _make_cfg(explicit_path_residual=True, explicit_readout_mode=mode, explicit_share_weight=False, explicit_w_rank=8)
            torch.manual_seed(17)
            m1 = H2SNN(cfg, dims)
            opt = build_optimizer(m1, cfg)
            m1.eval()
            with torch.no_grad():
                rep1 = m1.encode(x, nt, ei, et, fgs, x.size(0)).representation
                diag1 = dict(m1.last_path_stats)
            with tempfile.TemporaryDirectory() as tmp:
                cp = Checkpointer(Path(tmp), metric="macro_f1", mode="max")
                cp.save(m1, opt, epoch=7, tag="best", metrics={"macro_f1": 0.91})
                m2 = H2SNN(cfg, dims)
                res = cp.load(m2, tag="best")
                self.assertEqual(res.epoch, 7)
                m2.eval()
                with torch.no_grad():
                    rep2 = m2.encode(x, nt, ei, et, fgs, x.size(0)).representation
                    diag2 = dict(m2.last_path_stats)
            self.assertTrue(torch.allclose(rep1, rep2, atol=1e-7))
            for k in ("structural_residual_rms", "structural_residual_norm_rms", "edge_W_identity_deviation"):
                self.assertAlmostEqual(diag1[k], diag2[k], places=6)


if __name__ == "__main__":
    unittest.main()
