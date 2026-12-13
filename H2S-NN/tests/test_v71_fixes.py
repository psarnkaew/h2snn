"""Unit tests for H2S-NN v7.1 fixes:
1. Fix 1: ortho2 + static_maps + multi_view transport norm preservation & diagnostics.
2. Fix 2: shared_feature_space semantic detection & exact parameter reduction.
3. Fix 3: unbiased per-(anchor, realized_length) WISP stratification.
"""
from __future__ import annotations

from pathlib import Path
import unittest

import torch

from src.configs.config import TrainConfig
from src.data.wisp_sampler import build_action_graph, sample_wisp_walks
from src.models.h2snn_model import H2SNN, ModelDims
from src.models.node_encoder import TypeSpecificNodeEncoder, infer_feature_space_groups
from src.data.structures import FaceGroup


class TestV71Fixes(unittest.TestCase):
    def test_unbiased_wisp_stratification_r8_l4_counterexample(self) -> None:
        """GPT Astra counterexample: r=8, max_length=4 (n_len=3), 2 available actions.
        Old code gave P(a1=1 | l=2) = 0.625 and P(a1=1 | l=4) = 0.375.
        Corrected code must yield 0.500 +/- 0.02 for every realized length."""
        # Simple 3-node graph: node 0 connects via action 0 to node 1, action 1 to node 2;
        # nodes 1 and 2 connect to nodes 3,4,5 so walks of length 2..4 survive.
        # Build ActionGraph manually with 2 actions from node 0 (and 1 action from others).
        # Nodes: 0 (anchor), 1..10 chain-ish so both branches can reach length 4 without revisiting.
        edges = [
            (0, 1, 0), (0, 5, 1),
            (1, 2, 0), (2, 3, 0), (3, 4, 0),
            (5, 6, 1), (6, 7, 1), (7, 8, 1),
        ]
        num_nodes = 9
        ei = torch.tensor([[u for u, _, _ in edges], [v for _, v, _ in edges]], dtype=torch.long)
        et = torch.tensor([r for _, _, r in edges], dtype=torch.long)
        graph = build_action_graph(ei, et, num_nodes, self_inverse=())
        node_type = torch.zeros(num_nodes, dtype=torch.long)
        n_anchors = 2000
        anchors = torch.zeros(n_anchors, dtype=torch.long)
        draw = sample_wisp_walks(
            graph, node_type, anchors, walks_per_anchor=8, max_length=4,
            generator=12345, stratified=True,
        )
        # Check first hop destination (node 1 => action 0, node 5 => action 1) by realized length
        first_hop_dst = draw.nodes[:, 1]
        for L in (2, 3, 4):
            mask = draw.length == L
            self.assertGreater(int(mask.sum()), 3000)
            p_action1 = float((first_hop_dst[mask] == 5).float().mean())
            self.assertAlmostEqual(p_action1, 0.5, delta=0.025,
                                   msg=f"Biased first-action prob at length {L}: {p_action1:.4f}")

    def test_shared_feature_space_detection_and_param_reduction(self) -> None:
        torch.manual_seed(0)
        # ACM-like synthetic graph: type 0 (20 nodes, dim=64), type 1 (15 nodes, dim=64 = nbr union of type 0),
        # type 2 (5 nodes, dim=64 = nbr union of type 0), type 3 (10 featureless nodes).
        dim = 64
        x0 = (torch.rand(20, dim) > 0.85).float()
        u1 = torch.randint(0, 20, (60,))
        v1 = torch.randint(0, 15, (60,)) + 20
        x1 = torch.zeros(15, dim)
        x1.index_add_(0, v1 - 20, x0[u1])
        x1 = (x1 > 0).float()
        u2 = torch.randint(0, 20, (30,))
        v2 = torch.randint(0, 5, (30,)) + 35
        x2 = torch.zeros(5, dim)
        x2.index_add_(0, v2 - 35, x0[u2])
        x2 = (x2 > 0).float()
        x3 = torch.zeros(10, dim)
        x = torch.cat([x0, x1, x2, x3], dim=0)
        nt = torch.tensor([0] * 20 + [1] * 15 + [2] * 5 + [3] * 10, dtype=torch.long)
        ei = torch.stack([torch.cat([u1, u2]), torch.cat([v1, v2])], dim=0)
        groups = infer_feature_space_groups(x, nt, ei, (dim, dim, dim, 0))
        self.assertEqual(groups, (0, 0, 0, -1))

        enc_sep = TypeSpecificNodeEncoder(
            input_dim=dim, hidden_dim=32, num_node_types=4, dropout=0.1,
            type_input_dims=(dim, dim, dim, 0), type_num_nodes=(20, 15, 5, 10),
            type_offsets=(0, 20, 35, 40), featureless_init="type_only",
            feature_space_groups=None,
        )
        enc_shared = TypeSpecificNodeEncoder(
            input_dim=dim, hidden_dim=32, num_node_types=4, dropout=0.1,
            type_input_dims=(dim, dim, dim, 0), type_num_nodes=(20, 15, 5, 10),
            type_offsets=(0, 20, 35, 40), featureless_init="type_only",
            feature_space_groups=groups,
        )
        p_sep = sum(p.numel() for p in enc_sep.parameters())
        p_shr = sum(p.numel() for p in enc_shared.parameters())
        # Two redundant Linear(64, 32)+bias + LN(32) blocks eliminated: 2 * (64*32 + 32 + 64) = 4288
        self.assertEqual(p_sep - p_shr, 2 * (dim * 32 + 32 + 2 * 32))
        self.assertIs(enc_shared.encoders[0], enc_shared.encoders[1])
        self.assertIs(enc_shared.encoders[0], enc_shared.encoders[2])
        out = enc_shared(x, nt)
        self.assertEqual(tuple(out.shape), (50, 32))

        # Unrelated same-dim Gaussian features must NOT be grouped
        x_rand = torch.randn(40, dim)
        nt_rand = torch.tensor([0] * 20 + [1] * 20, dtype=torch.long)
        ei_rand = torch.stack([torch.arange(20), torch.arange(20, 40)], dim=0)
        g_rand = infer_feature_space_groups(x_rand, nt_rand, ei_rand, (dim, dim))
        self.assertEqual(g_rand, (0, 1))

    def test_real_hgb_feature_space_groups_if_available(self) -> None:
        root = Path("data/NC")
        if not (root / "acm" / "raw").exists():
            self.skipTest("data/NC not present")
        from src.data.dataset import build_dataset
        for name, expected in [("acm", (0, 0, 0, -1)), ("dblp", (0, 1, 2, -1)), ("imdb", (0, 1, 1, -1))]:
            cfg = TrainConfig.from_dict({
                "data": {"dataset_name": name, "root": "data", "wisp_walks_per_anchor": 2, "wisp_max_length": 2},
                "device": "cpu",
            })
            data = build_dataset(cfg)
            dims = ModelDims.from_prepared_data(data)
            self.assertEqual(dims.feature_space_groups, expected, msg=f"Unexpected groups for {name}")

    def test_ortho2_static_multi_view_diagnostics_and_no_path_cells(self) -> None:
        torch.manual_seed(7)
        num_nodes, d = 12, 16
        cfg = TrainConfig.from_dict({
            "data": {"dataset_name": "acm", "root": "data"},
            "model": {
                "d": d, "d_r": 8, "propagation": "explicit_anchored", "arm": "full",
                "explicit_layers": 4, "explicit_path_layers": 2,
                "explicit_map_type": "ortho2", "explicit_static_maps": True,
                "explicit_two_branch": True, "explicit_readout_mode": "multi_view",
                "explicit_aug_degree": True, "explicit_rel_norm": True,
                "explicit_rel_norm_mode": "scalar", "explicit_share_weight": True,
                "classifier_type": "linear", "featureless_init": "type_only",
                "feature_projection_policy": "shared_feature_space",
            },
            "device": "cpu",
        })
        dims = ModelDims(
            in_channels=10, num_node_types=2, num_relations=2, num_classes=3,
            num_nodes=num_nodes, type_input_dims=(10, 10), type_num_nodes=(6, 6),
            type_offsets=(0, 6), face_lengths=(2, 3), self_inverse_relations=(),
            path_actions=False, feature_space_groups=(0, 0), target_node_type_id=0,
        )
        model = H2SNN(cfg, dims)
        x = torch.randn(num_nodes, 10)
        nt = torch.tensor([0] * 6 + [1] * 6, dtype=torch.long)
        ei = torch.tensor([[0, 1, 2, 3, 6, 7], [6, 7, 8, 9, 1, 2]], dtype=torch.long)
        et = torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.long)
        fg2 = FaceGroup(
            template_name="wisp_L2", node_type_sequence=(),
            face_node_index=torch.tensor([[0, 6, 1], [1, 7, 2]], dtype=torch.long),
            face_edge_index=torch.tensor([[0, 4], [1, 5]], dtype=torch.long),
            relation_index=torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
            face_edge_sign=torch.tensor([[1, 1], [1, 1]], dtype=torch.long),
            path_weight=torch.ones(2),
        )
        enc = model.encode(x, nt, ei, et, (fg2,), num_nodes)
        self.assertTrue(torch.isfinite(enc.representation).all())
        stats = model.last_path_stats
        self.assertIn("effective_edge_update_rms", stats)
        self.assertIn("effective_path_update_rms", stats)
        self.assertIn("transport_norm_L2", stats)
        self.assertAlmostEqual(stats["transport_norm_L2"], 1.0, places=5)

        # Also check arm="no_path_cells" runs cleanly
        cfg_np = TrainConfig.from_dict({
            "data": {"dataset_name": "acm", "root": "data"},
            "model": {
                "d": d, "d_r": 8, "propagation": "explicit_anchored", "arm": "no_path_cells",
                "explicit_layers": 4, "explicit_path_layers": 2,
                "explicit_map_type": "ortho2", "explicit_static_maps": True,
                "explicit_two_branch": True, "explicit_readout_mode": "multi_view",
                "explicit_aug_degree": True, "explicit_rel_norm": True,
                "classifier_type": "linear", "featureless_init": "type_only",
            },
            "device": "cpu",
        })
        model_np = H2SNN(cfg_np, dims)
        enc_np = model_np.encode(x, nt, ei, et, (fg2,), num_nodes)
        self.assertTrue(torch.isfinite(enc_np.representation).all())


if __name__ == "__main__":
    unittest.main()
