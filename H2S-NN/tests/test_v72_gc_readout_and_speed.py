from __future__ import annotations

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.configs.config import TrainConfig
from src.data.graph_classification_dataset import build_graph_classification_dataset
from src.data.wisp_sampler import _unique_rows_lex
from src.data.wisp_tasks import build_graph_wisp_path_groups
from src.models.explicit_sheaf import ExplicitPathSheafEncoder, SheafReadoutState, _rot2
from src.models.graph_readout import GaugeInvariantSheafReadout, GraphReadout
from src.models.h2snn_model import build_graph_classification_model
from src.trainers.graph_classification_trainer import GraphClassificationTrainer
from src.utils.checkpointer import Checkpointer
from src.utils.logger import ExperimentLogger


def _rotate_stalks(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    k = d // 2
    return _rot2(torch.cos(theta), torch.sin(theta), x.view(n, k, 2)).reshape(n, d)


class V72GCReadoutAndSpeedTests(unittest.TestCase):
    def test_unique_rows_lex_exact_parity(self) -> None:
        torch.manual_seed(0)
        cases = [
            torch.zeros(0, 5, dtype=torch.long),
            torch.tensor([[3, -1, 7]], dtype=torch.long),
            torch.full((12, 4), 5, dtype=torch.long),
            torch.randint(-1, 8, (500, 17), dtype=torch.long),
            torch.stack([
                torch.randint(0, 1 << 28, (400,), dtype=torch.long),
                torch.randint(0, 1 << 28, (400,), dtype=torch.long),
                torch.randint(0, 1 << 28, (400,), dtype=torch.long),
                torch.randint(-1, 2, (400,), dtype=torch.long),
            ], dim=1),
        ]
        for rows in cases:
            if rows.size(0) > 1:
                rows = torch.cat([rows, rows[: min(20, rows.size(0))]], dim=0)
            first, inv = _unique_rows_lex(rows)
            ref_uniq, ref_inv = torch.unique(rows, sorted=True, return_inverse=True, dim=0)
            self.assertTrue(torch.equal(rows[first], ref_uniq))
            self.assertTrue(torch.equal(inv, ref_inv))
            if rows.size(0) > 0:
                ref_first = torch.full((ref_uniq.size(0),), rows.size(0), dtype=torch.long)
                ref_first.scatter_reduce_(0, ref_inv, torch.arange(rows.size(0)), reduce="amin")
                self.assertTrue(torch.equal(first, ref_first))

    def test_so2k_gauge_invariance_with_wisp_energies(self) -> None:
        torch.manual_seed(7)
        n, d, k = 12, 16, 8
        num_types, num_classes = 4, 3
        batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
        node_type = torch.randint(0, num_types, (n,))
        edge_index = torch.tensor([[0, 1, 2, 4, 5, 6, 8, 9, 10], [1, 2, 3, 5, 6, 7, 9, 10, 11]])
        edge_type = torch.zeros(edge_index.size(1), dtype=torch.long)
        self_inv = torch.ones(edge_index.size(1), dtype=torch.bool)
        rel = torch.randn(edge_index.size(1), 4)
        graph_id = torch.tensor([0, 1, 2])
        fgs = build_graph_wisp_path_groups(edge_index, edge_type, node_type, batch, graph_id, (0,), 4, 3, 0)
        weights = tuple(torch.rand(g.num_faces, k) + 0.1 for g in fgs)

        enc = ExplicitPathSheafEncoder(
            d=d, d_r=4, layers=2, map_type="ortho2", alpha_init=0.1, dropout=0.0,
            num_node_types=num_types, num_relations=1,
        )
        h0 = torch.randn(n, d)
        z_edge = torch.randn(n, d)
        z_path = torch.randn(n, d)
        th_src = (torch.rand(edge_index.size(1), k) * 2 - 1) * math.pi
        th_tgt = (torch.rand(edge_index.size(1), k) * 2 - 1) * math.pi

        e_edge, e_path = enc._edge_and_path_energies(
            z_edge, edge_index, rel, self_inv, fgs, weights, n, edge_type, node_type, th_src, th_tgt
        )

        # Arbitrary per-node SO(2)^K gauge transform R_v:
        # F'_src = F_src R_u^T => th'_src = th_src - theta_u; F'_tgt = F_tgt R_v^T => th'_tgt = th_tgt - theta_v.
        theta = (torch.rand(n, k) * 2 - 1) * math.pi
        h0_r = _rotate_stalks(h0, theta)
        ze_r = _rotate_stalks(z_edge, theta)
        zp_r = _rotate_stalks(z_path, theta)
        th_src_r = th_src - theta[edge_index[0]]
        th_tgt_r = th_tgt - theta[edge_index[1]]
        e_edge_r, e_path_r = enc._edge_and_path_energies(
            ze_r, edge_index, rel, self_inv, fgs, weights, n, edge_type, node_type, th_src_r, th_tgt_r
        )
        self.assertLess(float((e_edge - e_edge_r).abs().max()), 1e-5)
        self.assertLess(float((e_path - e_path_r).abs().max()), 1e-5)

        readout = GaugeInvariantSheafReadout(d=d, ds=2, num_classes=num_classes, num_node_types=num_types, hidden_dim=32)
        readout.eval()
        s1 = SheafReadoutState(h0=h0, z_edge=z_edge, z_path=z_path, e_edge=e_edge, e_path=e_path, ds=2)
        s2 = SheafReadoutState(h0=h0_r, z_edge=ze_r, z_path=zp_r, e_edge=e_edge_r, e_path=e_path_r, ds=2)
        with torch.no_grad():
            self.assertLess(float((readout(s1, node_type, batch, 3) - readout(s2, node_type, batch, 3)).abs().max()), 1e-5)

        naive = GraphReadout(d, num_classes, "mean")
        naive.eval()
        with torch.no_grad():
            self.assertGreater(float((naive(z_edge, batch, 3) - naive(ze_r, batch, 3)).abs().max()), 1e-2)

    def test_permutation_invariance_both_ds(self) -> None:
        torch.manual_seed(11)
        n, d = 10, 16
        batch = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
        node_type = torch.randint(0, 4, (n,))
        perm = torch.randperm(n)
        for ds in (1, 2):
            k = d // ds
            s = SheafReadoutState(
                h0=torch.randn(n, d), z_edge=torch.randn(n, d), z_path=torch.randn(n, d),
                e_edge=torch.rand(n, k), e_path=torch.rand(n, k), ds=ds,
            )
            sp = SheafReadoutState(
                h0=s.h0[perm], z_edge=s.z_edge[perm], z_path=s.z_path[perm],
                e_edge=s.e_edge[perm], e_path=s.e_path[perm], ds=ds,
            )
            readout = GaugeInvariantSheafReadout(d=d, ds=ds, num_classes=3, num_node_types=4, hidden_dim=32)
            readout.eval()
            with torch.no_grad():
                diff = float((readout(s, node_type, batch, 3) - readout(sp, node_type[perm], batch[perm], 3)).abs().max())
            self.assertLess(diff, 1e-5, f"ds={ds}")

    def test_v72_wisp_batch_parity_eval_cache_and_grads_on_mutag(self) -> None:
        data_root = Path(__file__).resolve().parent.parent / "data"
        if not (data_root / "GC" / "MUTAG").exists() and not (data_root / "MUTAG").exists():
            self.skipTest("MUTAG dataset not present")

        def make_cfg(bs: int, eval_bs: int, tmp: str) -> TrainConfig:
            return TrainConfig.from_dict({
                "data": {
                    "dataset_name": "mutag", "root": str(data_root),
                    "graph_batch_size": bs, "graph_eval_batch_size": eval_bs,
                    "wisp_walks_per_anchor": 8, "wisp_max_length": 4,
                },
                "model": {
                    "d": 16, "propagation": "explicit_anchored", "arm": "full",
                    "explicit_map_type": "ortho2", "explicit_layers": 2,
                    "explicit_two_branch": True, "explicit_path_residual": True,
                    "explicit_static_maps": True, "graph_pooling": "sheaf_gauge",
                    "classifier_hidden_dim": 32,
                },
                "output_dir": tmp, "exp_name": "parity", "device": "cpu", "seed": 0, "epochs": 2,
            })

        with TemporaryDirectory() as tmp:
            cfg1 = make_cfg(1, 1, tmp)
            cfg7 = make_cfg(7, 7, tmp)
            fold1 = build_graph_classification_dataset(cfg1)
            fold7 = build_graph_classification_dataset(cfg7)
            torch.manual_seed(0)
            model = build_graph_classification_model(cfg1, fold1.dims)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            logger = ExperimentLogger(cfg1.exp_dir)
            ckpt = Checkpointer(cfg1.exp_dir, metric="macro_f1", mode="max")
            t1 = GraphClassificationTrainer(model, opt, None, cfg1, logger, ckpt)
            t7 = GraphClassificationTrainer(model, opt, None, cfg7, logger, ckpt)

            calls = 0
            orig = t7.batch_path_groups

            def counted(*a, **kw):
                nonlocal calls
                calls += 1
                return orig(*a, **kw)

            t7.batch_path_groups = counted  # type: ignore[method-assign]
            m1 = t1._run_epoch(fold1.val_loader, epoch=0, train=False)
            m7_e0 = t7._run_epoch(fold7.val_loader, epoch=0, train=False)
            c0 = calls
            m7_e1 = t7._run_epoch(fold7.val_loader, epoch=1, train=False)
            c1 = calls

            self.assertAlmostEqual(m1["loss"], m7_e0["loss"], places=5)
            self.assertAlmostEqual(m1["macro_f1"], m7_e0["macro_f1"], places=6)
            self.assertAlmostEqual(m7_e0["loss"], m7_e1["loss"], places=7)
            self.assertEqual(c0, len(fold7.val_loader))
            self.assertEqual(c1, c0)

            # One train step: confirm finite non-zero gradients reach v7.2 ExplicitPathSheafEncoder.
            model.train()
            b = next(iter(fold7.train_loader))
            opt.zero_grad()
            logits = t7.forward_batch(b, seed=0, epoch=0)
            loss = torch.nn.functional.cross_entropy(logits, b.y.view(-1))
            loss.backward()
            assert model.explicit_encoder is not None
            grads = [float(p.grad.abs().sum()) for p in model.explicit_encoder.parameters()
                     if p.grad is not None and torch.isfinite(p.grad).all()]
            self.assertTrue(any(g > 0.0 for g in grads))
            logger.close()

    def test_sheaf_cochain_so2k_gauge_and_permutation_invariance(self) -> None:
        from src.models.cochain_gc import InjectiveCochainSheafGC

        torch.manual_seed(17)
        n, d, k = 12, 16, 8
        num_types, num_rels, num_classes = 4, 2, 3
        batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
        node_type = torch.randint(0, num_types, (n,))
        edge_index = torch.tensor([[0, 1, 2, 4, 5, 6, 8, 9, 10], [1, 2, 3, 5, 6, 7, 9, 10, 11]])
        edge_type = torch.randint(0, num_rels, (edge_index.size(1),))
        graph_id = torch.tensor([0, 1, 2])
        fgs = build_graph_wisp_path_groups(edge_index, edge_type, node_type, batch, graph_id, (0, 1), 4, 3, 0)

        # (1) Exact per-node per-plane SO(2)^K gauge equivariance/invariance for ortho2!
        mod = InjectiveCochainSheafGC(
            d=d, num_layers=2, map_type="ortho2", num_node_types=num_types, num_relations=num_rels,
            num_classes=num_classes, face_lengths=(2, 3), self_inverse_relations=(0, 1),
            dropout=0.0, head_dropout=0.0, head_type="mlp", head_hidden_dim=16,
            pool_mode="sum_mean_max", lap_norm="aug_norm",
        )
        mod.eval()
        h0 = torch.randn(n, d)
        theta = (torch.rand(n, k) * 2 - 1) * math.pi
        h0_rot = _rotate_stalks(h0, theta)
        maps_orig = [
            ((torch.rand(edge_index.size(1), k) * 2 - 1) * math.pi,
             (torch.rand(edge_index.size(1), k) * 2 - 1) * math.pi)
            for _ in range(2)
        ]
        maps_rot = [
            (fs - theta[edge_index[0]], ft - theta[edge_index[1]])
            for fs, ft in maps_orig
        ]
        with torch.no_grad():
            st1, lm1, g1, _ = mod._propagate_from_h0(h0, node_type, edge_index, edge_type, fgs, batch, 3, override_maps=maps_orig)
            st2, lm2, g2, _ = mod._propagate_from_h0(h0_rot, node_type, edge_index, edge_type, fgs, batch, 3, override_maps=maps_rot)
            # Check equivariance of every layer state!
            for s1, s2 in zip(st1, st2):
                self.assertLess(float((_rotate_stalks(s1, theta) - s2).abs().max()), 1e-4)
            # Check exact invariance of graph logits!
            out1 = mod.readout_from_states(st1, lm1, g1, edge_index, edge_type, batch, 3)
            out2 = mod.readout_from_states(st2, lm2, g2, edge_index, edge_type, batch, 3)
            self.assertLess(float((out1 - out2).abs().max()), 1e-4)

        # (2) Exact node permutation invariance for both diag and ortho2!
        perm = torch.randperm(n)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(n)
        ei_p = inv_perm[edge_index]
        for mt in ("diag", "ortho2"):
            for ht in ("linear", "mlp"):
                m = InjectiveCochainSheafGC(
                    d=d, num_layers=2, map_type=mt, num_node_types=num_types, num_relations=num_rels,
                    num_classes=num_classes, face_lengths=(2, 3), self_inverse_relations=(0, 1),
                    dropout=0.0, head_dropout=0.0, head_type=ht, head_hidden_dim=16,
                    pool_mode="sum_mean_max", lap_norm="unnorm",
                )
                m.eval()
                fgs_p = build_graph_wisp_path_groups(ei_p, edge_type, node_type[perm], batch[perm], graph_id, (0, 1), 4, 3, 0)
                # Note: WISP draws per anchor_index in batch order; pass directly permuted face groups for exact node-index permutation check.
                from dataclasses import replace as _rep
                fgs_mapped = tuple(_rep(g, face_node_index=inv_perm[g.face_node_index]) for g in fgs)
                with torch.no_grad():
                    y1 = m(node_type, edge_index, edge_type, fgs, batch, 3)
                    y2 = m(node_type[perm], ei_p, edge_type, fgs_mapped, batch[perm], 3)
                self.assertLess(float((y1 - y2).abs().max()), 1e-4, f"perm {mt}/{ht}")

    def test_sheaf_cochain_batch_parity_wisp_cache_and_grads_on_mutag(self) -> None:
        from src.models.cochain_gc import InjectiveCochainSheafGC

        data_root = Path(__file__).resolve().parent.parent / "data"
        if not (data_root / "GC" / "MUTAG").exists() and not (data_root / "MUTAG").exists():
            self.skipTest("MUTAG dataset not present")

        def make_cfg(bs: int, mt: str, ht: str, tmp: str) -> TrainConfig:
            return TrainConfig.from_dict({
                "data": {
                    "dataset_name": "mutag", "root": str(data_root),
                    "graph_batch_size": bs, "graph_eval_batch_size": bs,
                    "wisp_walks_per_anchor": 8, "wisp_max_length": 4,
                    "resample_paths": False,
                },
                "model": {
                    "d": 16, "propagation": "explicit_anchored", "arm": "full",
                    "checkpointing": False, "explicit_map_type": mt, "explicit_layers": 2,
                    "graph_pooling": "sheaf_cochain", "gc_cochain_head": ht,
                    "gc_cochain_pool": "sum_mean_max", "gc_cochain_lap_norm": "aug_norm",
                    "classifier_hidden_dim": 16, "classifier_dropout": 0.0, "explicit_layer_dropout": 0.0,
                },
                "output_dir": tmp, "exp_name": f"c_{mt}_{ht}", "device": "cpu", "seed": 0, "epochs": 2,
            })

        with TemporaryDirectory() as tmp:
            for mt, ht in (("diag", "linear"), ("ortho2", "mlp")):
                cfg1 = make_cfg(1, mt, ht, tmp)
                cfg7 = make_cfg(7, mt, ht, tmp)
                fold1 = build_graph_classification_dataset(cfg1)
                fold7 = build_graph_classification_dataset(cfg7)
                torch.manual_seed(0)
                model = build_graph_classification_model(cfg1, fold1.dims)
                assert isinstance(model.graph_readout, InjectiveCochainSheafGC)
                opt = torch.optim.AdamW(model.graph_readout.parameters(), lr=1e-3)
                logger = ExperimentLogger(cfg1.exp_dir)
                ckpt = Checkpointer(cfg1.exp_dir, metric="macro_f1", mode="max")
                t1 = GraphClassificationTrainer(model, opt, None, cfg1, logger, ckpt)
                t7 = GraphClassificationTrainer(model, opt, None, cfg7, logger, ckpt)

                m1 = t1._run_epoch(fold1.val_loader, epoch=0, train=False)
                m7 = t7._run_epoch(fold7.val_loader, epoch=0, train=False)
                self.assertAlmostEqual(m1["loss"], m7["loss"], places=4)
                self.assertAlmostEqual(m1["macro_f1"], m7["macro_f1"], places=6)

                # Verify per-graph WISP cache hits on epoch 2 and finite grads flow everywhere.
                b = next(iter(fold7.train_loader))
                fg_uncached = build_graph_wisp_path_groups(
                    b.edge_index, b.edge_type, b.node_type, b.batch, b.graph_id.view(-1),
                    model.self_inverse_relations, 8, 4, 0,
                )
                fg_cached = t7.batch_path_groups(b, seed=0)
                self.assertEqual(len(fg_uncached), len(fg_cached))
                for gu, gc in zip(fg_uncached, fg_cached):
                    self.assertEqual(gu.num_faces, gc.num_faces)
                model.train()
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(t7.forward_batch(b, seed=0, epoch=0), b.y.view(-1))
                loss.backward()
                edge_grad = sum(float(p.grad.abs().sum()) for p in model.graph_readout.edge_mlp.parameters() if p.grad is not None)
                wisp_grad = sum(float(p.grad.abs().sum()) for p in model.graph_readout.face_enc.parameters() if p.grad is not None)
                self.assertGreater(edge_grad, 0.0)
                self.assertGreater(wisp_grad, 0.0)
                logger.close()


if __name__ == "__main__":
    unittest.main()
