"""Win-plan card V4 (H2S-NN v4 architecture, Stage 1), card §7: minimal tests on synthetic fixtures.

1. Defaults: every new key written at its off value builds the same model (state dict, evaluation logits)
   and the same tuning fingerprint as the key left out (fe25277 itself: `test_v3b_golden`, the mb0 compare
   and the cross-checkout state comparison of the card's wave T).
2. V1 operator: applications equal the materialised block-diagonal maps; blocks in SO(4); the stored
   orientation of a rho(r) = r fact does not change L.
3. V1 non-cancellation on a symmetric 2-hop path u -r-> m <-r- v.
4. V3: gradcheck of the weighted-anchor solve; isolated featureless node; all-featureless graph = default;
   `type_only` has no per-node parameter.
5. V2: h_geom / h_anchor dropout in train and eval mode.
6. V4b: finite forward/backward with gradients on both layers; the gate arms, alone and with V1.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from tests.partMB_fixtures import restore_real_data, unreachable_real_data

GOLDEN_SCRIPT = Path(__file__).resolve().parents[2] / "docs" / "legacy_evidence" / "v3b_golden.py"
F64 = torch.float64


def setUpModule() -> None:
    unreachable_real_data()


def tearDownModule() -> None:
    restore_real_data()


def _golden():
    spec = importlib.util.spec_from_file_location("v3b_golden_v4", GOLDEN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


GOLDEN = _golden()


def _nc_data(cfg, drop=("term",), extra_term: int = 0):
    """The golden NC fixture (ACM-shaped); `drop`: node types without features."""
    from src.data.dataset import build_dataset
    from tests.partO_fixtures import acm_like_hetero, patched_acm_loader

    hetero = acm_like_hetero(seed=9)
    for name in drop:
        del hetero[name].x
    if extra_term:
        hetero["term"].num_nodes = hetero["term"].num_nodes + extra_term
    with patched_acm_loader(hetero):
        return build_dataset(cfg)


def _model(model_keys=None, ablation=None, drop=("term",), extra_term: int = 0, seed: int = 0):
    from src.models.h2snn_model import build_model

    cfg = GOLDEN._config(model=model_keys or {}, ablation=ablation or {})
    data = _nc_data(cfg, drop, extra_term)
    torch.manual_seed(seed)
    return build_model(cfg, data), data, cfg


def _train_step(model, data):
    model.train()
    torch.manual_seed(1)
    logits = model(data, epoch=0).logits
    mask = data.target_train_mask
    loss = torch.nn.functional.cross_entropy(logits[mask], data.target_y[mask])
    loss.backward()
    return loss


def _eval_logits(model, data):
    model.eval()
    with torch.no_grad():
        return model(data).logits


class DefaultsTests(unittest.TestCase):
    OFF = {"sheaf_stalk_dim": None, "geom_dropout": None, "featureless_init": "embedding",
           "featureless_anchor_weight": 1.0, "num_solves": 1}

    def test_keys_at_off_values_build_the_same_model(self) -> None:
        base, data, _ = _model()
        off, _, _ = _model(self.OFF)
        self.assertEqual(off.v4_keys, ())
        a, b = base.state_dict(), off.state_dict()
        self.assertEqual(list(a), list(b))
        for name in a:
            self.assertTrue(torch.equal(a[name], b[name]), name)
        self.assertTrue(torch.equal(_eval_logits(base, data), _eval_logits(off, data)))

    def test_fingerprints_strip_the_keys_at_off_values(self) -> None:
        from scripts.run_h2snn_wandb_tuning import base_config_fingerprint

        base = GOLDEN._config()
        off = GOLDEN._config(model=self.OFF)
        on = GOLDEN._config(model={"num_solves": 2})
        self.assertEqual(base_config_fingerprint(base), base_config_fingerprint(off))
        self.assertNotEqual(base_config_fingerprint(base), base_config_fingerprint(on))

    def test_refusals(self) -> None:
        bad = [
            dict(model={"sheaf_stalk_dim": 3}),
            dict(model={"sheaf_stalk_dim": 4, "arm": "free_cell_maps"}),
            dict(model={"num_solves": 2, "arm": "hub_A"}),
            dict(model={"num_solves": 2}, ablation={"ego_head": True}),
            dict(model={"num_solves": 2}, ablation={"path_weight_input": "uniform"}),
            dict(model={"geom_dropout": 1.0}),
            dict(model={"featureless_init": "structural"}),
            dict(model={"featureless_anchor_weight": 0.0}),
            dict(model={"num_solves": 3}),
        ]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                GOLDEN._config(**kw)
        with self.assertRaisesRegex(ValueError, "card V4"):  # graph classification
            from src.configs.config import TrainConfig
            TrainConfig.from_dict({"device": "cpu", "data": {"dataset_name": "mutag",
                                                             "task_type": "graph_classification"},
                                   "model": {"d": 8, "num_solves": 2}})


# ----------------------------------------------------------------------------- V1
def _block_sheaf(d=8, num_relations=2, shared=(1,), seed=0):
    from src.models.sheaf_maps import BlockSONodeToEdgeSheaf

    torch.manual_seed(seed)
    sheaf = BlockSONodeToEdgeSheaf(d=d, d_r=3, num_relations=num_relations, hidden_dim=6, stalk_dim=4,
                                   scale_eps=0.1, checkpoint=False, shared_role_relations=shared).double()
    with torch.no_grad():  # perturb the zero-initialised skew rows: C_e != 0
        sheaf.edge_mlp[-1].weight.normal_(0.0, 0.7)
        sheaf.edge_mlp[-1].bias.normal_(0.0, 0.7)
    return sheaf


class BlockOperatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sheaf = _block_sheaf()
        g = torch.Generator().manual_seed(2)
        self.h = torch.randn(6, 8, generator=g, dtype=F64)
        self.rel = torch.randn(2, 3, generator=g, dtype=F64)
        self.edge_index = torch.tensor([[0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 5, 5]])
        self.edge_type = torch.tensor([0, 1, 0, 1, 1, 0])

    def _maps(self, edge_index):
        return self.sheaf(self.h, edge_index, self.edge_type, self.rel).maps

    def test_applications_equal_the_materialised_maps(self) -> None:
        maps = self._maps(self.edge_index)
        g = torch.Generator().manual_seed(3)
        for op in (maps.src, maps.tgt):
            dense = op.materialize()
            for shape in ((6, 8), (6, 3, 8)):
                x = torch.randn(*shape, generator=g, dtype=F64)
                mat = dense if len(shape) == 2 else dense.unsqueeze(1)
                ref = (mat @ x.unsqueeze(-1)).squeeze(-1)
                ref_t = (mat.transpose(-2, -1) @ x.unsqueeze(-1)).squeeze(-1)
                inv = torch.linalg.inv(dense)
                inv = inv if len(shape) == 2 else inv.unsqueeze(1)
                ref_i = (inv @ x.unsqueeze(-1)).squeeze(-1)
                ref_it = (inv.transpose(-2, -1) @ x.unsqueeze(-1)).squeeze(-1)
                torch.testing.assert_close(op.apply(x), ref)
                torch.testing.assert_close(op.apply_T(x), ref_t)
                torch.testing.assert_close(op.apply_inverse(x), ref_i)
                torch.testing.assert_close(op.apply_inverse_T(x), ref_it)

    def test_blocks_are_in_so4(self) -> None:
        maps = self._maps(self.edge_index)
        frames = self.sheaf.frames()
        for blocks in (maps.src.blocks, maps.tgt.blocks, frames):
            self.assertIsNotNone(blocks)
            eye = torch.eye(4, dtype=F64).expand_as(blocks)
            torch.testing.assert_close(blocks @ blocks.transpose(-2, -1), eye, atol=1e-6, rtol=0)
            torch.testing.assert_close(torch.linalg.det(blocks), torch.ones(blocks.shape[:-2], dtype=F64),
                                       atol=1e-6, rtol=0)

    def test_shared_role_orientation_does_not_change_L(self) -> None:
        from src.models.sheaf_energy import SheafEnergyOperator, materialize

        def laplacian(edge_index):
            op = SheafEnergyOperator(self._maps(edge_index), edge_index, 6, ())
            return materialize(op.apply, op.layout.rows, 8, F64)

        flipped = self.edge_index.clone()
        shared_rows = (self.edge_type == 1)
        flipped[:, shared_rows] = self.edge_index[:, shared_rows].flip(0)
        torch.testing.assert_close(laplacian(self.edge_index), laplacian(flipped), atol=1e-10, rtol=0)


class BlockNonCancellationTests(unittest.TestCase):
    def test_symmetric_two_hop_transport_differs_from_identity_on_every_channel(self) -> None:
        from src.models.map_operators import PathTransportOperator

        d = 16
        sheaf = _block_sheaf(d=d, num_relations=1, shared=(), seed=5)
        g = torch.Generator().manual_seed(6)
        h = torch.randn(3, d, generator=g, dtype=F64)  # u = 0, m = 1, v = 2; h_u != h_v
        edge_index = torch.tensor([[0, 2], [1, 1]])    # u -r-> m and v -r-> m
        edge_type = torch.tensor([0, 0])
        maps = sheaf(h, edge_index, edge_type, torch.randn(1, 3, generator=g, dtype=F64)).maps
        paths = d  # one copy of the path u, m, v per basis vector
        transport = PathTransportOperator(
            maps.src, maps.tgt, torch.tensor([[0, 1, 2]]).repeat(paths, 1),
            torch.tensor([[0, 1]]).repeat(paths, 1), edge_index, shared_scale=True,
            face_edge_sign=torch.tensor([[1, -1]]).repeat(paths, 1))
        holonomy = transport.apply_holonomy(torch.eye(d, dtype=F64)).T  # column i = T e_i
        for c in range(d // 4):
            block = holonomy[4 * c:4 * c + 4, 4 * c:4 * c + 4]
            self.assertGreater(float((block - torch.eye(4, dtype=F64)).norm()), 1e-3, f"channel {c}")
        # block-diagonal: no mixing between channels
        mask = torch.block_diag(*[torch.ones(4, 4)] * (d // 4)).bool()
        self.assertLess(float(holonomy[~mask].abs().max()), 1e-12)


# ----------------------------------------------------------------------------- V3
class _ToyOperator:
    """`L_hat(w) = B^T diag(exp(w)) B + diag(0 on nodes, 1 on the extra rows)`: SPD with the anchor."""

    def __init__(self, basis: torch.Tensor, w: torch.Tensor, num_nodes: int) -> None:
        rows = basis.size(1)
        extra = torch.zeros(rows, dtype=basis.dtype)
        extra[num_nodes:] = 1.0
        self.matrix = basis.T @ torch.diag(torch.exp(w)) @ basis + torch.diag(extra)
        self.num_nodes = num_nodes
        self.layout = SimpleNamespace(rows=rows)

    def apply_normalized(self, y: torch.Tensor) -> torch.Tensor:
        return self.matrix @ y

    def initial_guess(self, h0: torch.Tensor) -> torch.Tensor:
        y = h0.new_zeros((self.layout.rows, h0.size(-1)))
        y[:self.num_nodes] = h0
        return y


class WeightedAnchorTests(unittest.TestCase):
    def test_gradcheck_and_dense_solution(self) -> None:
        from src.models.anchored_solve import SolveStats, anchored_solve

        g = torch.Generator().manual_seed(7)
        nodes, rows = 4, 6
        basis = torch.randn(5, rows, generator=g, dtype=F64)
        for lam in (torch.ones(nodes, dtype=F64), torch.tensor([1.0, 0.05, 1.0, 0.05], dtype=F64)):
            with self.subTest(lam=lam.tolist()):
                def solve(h0, theta, w):
                    return anchored_solve(lambda w_: _ToyOperator(basis, w_, nodes), h0, theta, (w,),
                                          1e-13, 500, SolveStats(), anchor_weight=lam)

                h0 = torch.randn(nodes, 2, generator=g, dtype=F64, requires_grad=True)
                theta = torch.tensor(0.3, dtype=F64, requires_grad=True)
                w = torch.randn(5, generator=g, dtype=F64, requires_grad=True)
                self.assertTrue(torch.autograd.gradcheck(solve, (h0, theta, w), eps=1e-6, atol=1e-6))
                op = _ToyOperator(basis, w.detach(), nodes)
                lam_p = torch.zeros(rows, dtype=F64)
                lam_p[:nodes] = lam
                m = torch.diag(lam_p) + torch.exp(theta.detach()) * op.matrix
                b = torch.zeros(rows, 2, dtype=F64)
                b[:nodes] = lam.unsqueeze(-1) * h0.detach()
                torch.testing.assert_close(solve(h0, theta, w).detach(), torch.linalg.solve(m, b))

    def test_isolated_featureless_node_gives_finite_output(self) -> None:
        keys = {"featureless_init": "type_only", "featureless_anchor_weight": 0.05}
        model, data, _ = _model(keys, extra_term=1)
        isolated = data.num_nodes - 1
        self.assertEqual(int(torch.isin(torch.tensor([isolated]), data.edge_index.reshape(-1)).sum()), 0)
        lam = model.anchor_weights(data.node_type)
        self.assertAlmostEqual(float(lam[isolated]), 0.05)
        model.eval()
        with torch.no_grad():
            encoded = model.encode(data.x, data.node_type, data.edge_index, data.edge_type,
                                   data.face_groups, data.num_nodes)
        self.assertTrue(bool(torch.isfinite(encoded.x_star).all()))
        loss = _train_step(model, data)
        self.assertTrue(bool(torch.isfinite(loss)))

    def test_all_featureless_graph_gives_the_default_output(self) -> None:
        every = ("paper", "author", "subject", "term")
        base, data, _ = _model(drop=every)
        weighted, _, _ = _model({"featureless_anchor_weight": 0.05}, drop=every)
        self.assertIsNone(weighted.anchor_weights(data.node_type))  # Lambda = I after normalisation
        self.assertTrue(torch.equal(_eval_logits(base, data), _eval_logits(weighted, data)))
        loss_a, loss_b = _train_step(base, data), _train_step(weighted, data)
        self.assertTrue(torch.equal(loss_a, loss_b))

    def test_type_only_has_no_per_node_parameter(self) -> None:
        model, data, _ = _model({"featureless_init": "type_only"})
        base, _, _ = _model()
        encoder = model.node_encoder
        self.assertFalse(any(isinstance(m, torch.nn.Embedding) for m in encoder.identity_embeddings.modules()))
        base_count = sum(p.numel() for p in base.parameters())
        count = sum(p.numel() for p in model.parameters())
        terms = int((data.node_type == 3).sum())
        self.assertEqual(base_count - count, terms * 8 + 2 * 8)  # Embedding rows + their LayerNorm
        model.train()
        h_clean = encoder(data.x, data.node_type, return_clean=True)
        rows = h_clean[data.node_type == 3]
        self.assertTrue(torch.equal(rows, rows[:1].expand_as(rows)))


# ----------------------------------------------------------------------------- V2
class GeometryDropoutTests(unittest.TestCase):
    def test_h_geom_and_h_anchor(self) -> None:
        model, data, _ = _model({"d": 16, "encoder_dropout": 0.9, "geom_dropout": 0.0})
        model.train()
        torch.manual_seed(4)
        h_anchor, h_geom = model.encode_inputs(data.x, data.node_type)
        self.assertEqual(int((h_geom == 0).sum()), 0)
        zero_share = float((h_anchor == 0).double().mean())
        self.assertTrue(0.85 < zero_share < 0.95, zero_share)
        model.eval()
        h_anchor, h_geom = model.encode_inputs(data.x, data.node_type)
        self.assertTrue(torch.equal(h_anchor, h_geom))
        self.assertTrue(torch.equal(h_anchor, model.node_encoder(data.x, data.node_type, return_clean=True)))


# ----------------------------------------------------------------------------- V4b
class TwoSolveTests(unittest.TestCase):
    def test_gradients_reach_both_layers(self) -> None:
        model, data, _ = _model({"num_solves": 2})
        loss = _train_step(model, data)
        self.assertTrue(bool(torch.isfinite(loss)))
        modules = {"node_to_edge": model.node_to_edge.edge_mlp, "node_to_edge_l2": model.node_to_edge_l2.edge_mlp,
                   "path_encoder": model.path_encoder, "path_encoder_l2": model.path_encoder_l2,
                   "path_gate": model.path_gate, "path_gate_l2": model.path_gate_l2, "mix": model.mix}
        for name, module in modules.items():
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(grads and any(bool(g.abs().sum() > 0) for g in grads), name)
            self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads), name)
        for name in ("theta_tau", "theta_tau_l2"):
            grad = getattr(model, name).grad
            self.assertTrue(grad is not None and float(grad.abs()) > 0, name)
        scalars = model.diffusion_scalars()
        for key in ("tau_2", "pcg_fwd_iters_l2", "pcg_bwd_iters_l2", "path_log_w_mean_l2"):
            self.assertIn(key, scalars)

    def test_gate_arms_alone_and_with_v1(self) -> None:
        arms = [({"arm": "no_path_cells"}, {}), ({}, {"fact_maps_identity": True}),
                ({}, {"path_weight_input": "endpoints"})]
        for extra in ({}, {"sheaf_stalk_dim": 4}):
            for model_keys, ablation in arms:
                with self.subTest(extra=extra, model=model_keys, ablation=ablation):
                    model, data, _ = _model({"num_solves": 2, **extra, **model_keys}, ablation)
                    loss = _train_step(model, data)
                    self.assertTrue(bool(torch.isfinite(loss)))
                    self.assertTrue(all(bool(torch.isfinite(p.grad).all())
                                        for p in model.parameters() if p.grad is not None))
                    self.assertTrue(bool(torch.isfinite(_eval_logits(model, data)).all()))


if __name__ == "__main__":
    unittest.main()
