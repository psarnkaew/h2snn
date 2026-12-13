from dataclasses import replace
import io
import unittest

import torch

from scripts.run_v73_phase_a4 import BASELINES, build_a4_arms, format_summary, summarize
from src.builders import build_parameter_groups
from src.configs.config import without_default_pack_keys
from src.models.h2snn_model import H2SNN
from tests.test_v72_fixes import _make_cfg, _toy_graph


class TestPhaseA4(unittest.TestCase):
    def setUp(self):
        self.x, self.nt, self.ei, self.et, self.groups, self.dims = _toy_graph()

    def encode(self, model, groups=None, **kw):
        return model.encode(self.x, self.nt, self.ei, self.et, self.groups if groups is None else groups,
                            len(self.x), **kw)

    def make(self, mode="node", readout="sum", clean=True, **kw):
        cfg = _make_cfg(explicit_path_residual=True, explicit_residual_gate_mode=mode,
                        explicit_readout_mode=readout, explicit_clean_geometry=clean, **kw)
        torch.manual_seed(41)
        return H2SNN(cfg, self.dims), cfg

    def test_reject_incompatible_switches(self):
        for args in (dict(explicit_clean_geometry=1), dict(explicit_residual_gate_mode="adaptive"),
                     dict(explicit_residual_gate_mode=True), dict(explicit_residual_gate_mode="node"),
                     dict(explicit_clean_geometry=True, explicit_static_maps=False),
                     dict(explicit_clean_geometry=True, explicit_map_learner="relation_only"),
                     dict(explicit_residual_gate_mode="node", explicit_path_residual=True,
                          explicit_path_res_gate=True)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                _make_cfg(**args)

    def test_legacy_state_and_fingerprint(self):
        defaults = dict(explicit_clean_geometry=False, explicit_residual_gate_mode="legacy")
        self.assertFalse(without_default_pack_keys({"model": defaults}).get("model"))
        for readout in ("sum", "multi_view"):
            model, _ = self.make("legacy", readout, False)
            torch.manual_seed(41)
            legacy = H2SNN(_make_cfg(explicit_path_residual=True, explicit_readout_mode=readout), self.dims)
            self.assertIsNone(model.explicit_encoder.node_gate_weight)
            self.assertIsNone(model.explicit_encoder.theta_res_gate)
            self.assertEqual(legacy.state_dict().keys(), model.state_dict().keys())
            self.assertTrue(torch.equal(self.encode(legacy.eval()).representation,
                                        self.encode(model.eval()).representation))

    def test_init_grad_groups_and_reload(self):
        for readout in ("sum", "multi_view"):
            model, cfg = self.make(readout=readout)
            global_model, _ = self.make("global", readout)
            enc = model.explicit_encoder
            self.assertIsNone(global_model.explicit_encoder.node_gate_weight)
            self.assertEqual(enc.node_gate_weight.count_nonzero().item(), 0)
            z = self.encode(model.eval()).representation
            self.assertTrue(torch.equal(z, self.encode(global_model.eval()).representation))
            self.assertAlmostEqual(model.last_path_stats["target_structural_gate_mean"], .25)
            self.assertEqual(model.last_path_stats["target_structural_gate_std"], 0)
            self.assertNotIn("target_path_gate_mean", model.last_path_stats)
            self.assertTrue(all(isinstance(v, float) for v in enc.last_diag_stats.values()))
            (z * torch.randn_like(z)).sum().backward()
            groups = build_parameter_groups(model, cfg)
            ids = [id(p) for g in groups for p in g["params"]]
            self.assertCountEqual(ids, [id(p) for p in model.parameters() if p.requires_grad])
            for param in (enc.node_gate_weight, enc.theta_res_gate, enc.edge_mlp[-1].weight):
                self.assertIn(id(param), [id(p) for p in groups[0]["params"]])
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertGreater(param.grad.abs().sum().item(), 0)
            with torch.no_grad():
                enc.node_gate_weight.normal_(std=.1)
            z = self.encode(model).representation
            self.assertGreater(model.last_path_stats["target_structural_gate_std"], 0)
            stream = io.BytesIO()
            torch.save(model.state_dict(), stream)
            stream.seek(0)
            restored, _ = self.make(readout=readout)
            restored.load_state_dict(torch.load(stream, weights_only=True))
            self.assertTrue(torch.equal(z, self.encode(restored.eval()).representation))

    def test_clean_geometry_shared_labels_and_stochastic_signal(self):
        model, _ = self.make(encoder_dropout=.5, input_dropout=.5, explicit_layer_dropout=.5,
                             use_label_reuse=True, label_dropout=.5)
        mlp = model.explicit_encoder.edge_mlp
        with torch.no_grad():
            mlp[-1].weight.normal_(std=.05)
            model.node_encoder.label_encoder.weight.normal_()
        visible = torch.zeros(len(self.x), 3)
        visible[0, 2] = 1
        maps = []
        hook = mlp.register_forward_hook(lambda _, args, out: maps.append(out))
        a = self.encode(model.train(), label_full=visible)
        b = self.encode(model, label_full=visible)
        self.assertFalse(torch.equal(a.h0, b.h0))
        self.assertTrue(torch.equal(maps[0], maps[1]))
        self.encode(model.eval(), label_full=visible)
        self.assertTrue(torch.equal(maps[0], maps[2]))
        self.encode(model, label_full=torch.zeros_like(visible))
        self.assertFalse(torch.equal(maps[0], maps[3]))
        hook.remove()
        maps[0].square().sum().backward()
        grad = model.node_encoder.label_encoder.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad[:, 2].abs().sum().item(), 0)
        self.assertEqual(grad[:, :2].count_nonzero().item(), 0)

    def test_orientation_and_matched_knockout(self):
        self.dims = self.dims._replace(self_inverse_relations=(0,))
        for readout in ("sum", "multi_view"):
            model, _ = self.make(readout=readout)
            with torch.no_grad():
                model.explicit_encoder.edge_mlp[-1].weight.normal_(std=.03)
                model.explicit_encoder.node_gate_weight.normal_(std=.05)
            before = self.encode(model.eval()).representation
            flipped = self.ei.clone()
            flipped[:, :6] = flipped[:, :6].flip(0)
            fg = self.groups[0]
            rev = replace(fg, face_edge_sign=fg.face_edge_sign * torch.tensor([-1, 1]))
            after = model.encode(self.x, self.nt, flipped, self.et, (rev,), len(self.x)).representation
            torch.testing.assert_close(before, after)
            control, _ = self.make(readout=readout, arm="no_path_cells")
            control.load_state_dict(model.state_dict())
            empty = self.encode(model, groups=()).representation
            self.assertTrue(torch.equal(empty, self.encode(control.eval()).representation))
            self.assertEqual(model.last_path_stats["effective_structural_residual_rms"], 0.)

    def test_design_and_reporting(self):
        for cell in ("acm", "dblp"):
            configs = build_a4_arms(cell, "data")
            self.assertEqual(configs["D1"]["model"]["explicit_residual_gate_mode"], "node")
            self.assertTrue(configs["D2"]["model"]["explicit_clean_geometry"])
            self.assertEqual(configs["D4"]["model"], dict(configs["D1"]["model"], explicit_clean_geometry=True))
            self.assertEqual(configs["G4"]["model"], dict(configs["D4"]["model"], explicit_residual_gate_mode="global"))
        rows = {str(i): dict(test_f1=t, val_f1=.97, oracle_test_f1=.96, epoch_regret=.96-t,
                            delta_face_knockout=.01, seconds=4.) for i, t in enumerate([.94, .93, .95])}
        rec = summarize("acm", "D1", rows, {})
        self.assertAlmostEqual(rec["gap_vs_best_sota_pp"], -.47)
        self.assertAlmostEqual(rec["test_std"], .01)
        self.assertIn("H2SGNN 94.47 ± 0.25%", format_summary(rec))
        self.assertIn("vs B7 N/A", format_summary(rec))
        self.assertIn("epoch oracle 96.00", format_summary(rec))
        self.assertEqual(BASELINES["dblp"][:3], ("PSHGCN", 95.27, .13))
        ref = {"B7": dict(cell="acm", arm="B7", per_seed=rows)}
        self.assertEqual(summarize("acm", "D1", rows, ref)["paired_delta_vs_B7"], 0)
