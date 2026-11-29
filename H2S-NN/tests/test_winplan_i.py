"""Win-plan card I: the LP head options (I1 pair_mlp decoder, I2 hard negatives, I3 BPR / margin loss,
I4 role endpoint projections). Minimal tests (card I): one per option, and the evaluation negatives unchanged."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]


def _trainer(**data_fields):
    from src.trainers.link_prediction_trainer import LinkPredictionTrainer

    cfg = SimpleNamespace(device="cpu", data=SimpleNamespace(eval_draws=1, **data_fields),
                          optim=SimpleNamespace(ema_decay=0.0), checkpoint_smoothing=1, min_epochs=0)
    return LinkPredictionTrainer(model=torch.nn.Linear(1, 1), optimizer=None, scheduler=None, cfg=cfg,
                                 logger=None, checkpointer=None)


class PairMlpDecoderTests(unittest.TestCase):  # I1
    def test_pair_mlp_scores_and_config(self) -> None:
        from src.configs.config import TrainConfig
        from src.models.link_readout import LinkPredictionReadout

        readout = LinkPredictionReadout(d=4, decoder_type="pair_mlp", input_dim=4)
        scores = readout(torch.randn(6, 4), torch.tensor([[0, 1, 2], [3, 4, 5]]))
        self.assertEqual(scores.shape, (3,))
        self.assertEqual(readout.pair_scorer[0].in_features, 16)
        cfg = TrainConfig.from_dict({"data": {"dataset_name": "imdb_ma", "decoder_type": "pair_mlp"}})
        self.assertEqual(cfg.data.decoder_type, "pair_mlp")


class HardNegativeTests(unittest.TestCase):  # I2
    def test_hard_tails_are_walk_ends_and_heads_unchanged(self) -> None:
        # bipartite heads 0..2, tails 3..6; walk head-tail-head-tail
        pos = torch.tensor([[0, 0, 1, 1, 2], [3, 4, 4, 5, 6]])
        data = SimpleNamespace(train_pos_edge_index=pos, num_nodes=7, dst_node_offset=3, num_dst_nodes=4,
                               run_seed=0)
        uniform = torch.tensor([[0] * 50 + [2] * 50, [6] * 50 + [3] * 50])
        trainer = _trainer(hard_neg_fraction=1.0)
        out = trainer.with_hard_negatives(data, uniform, epoch=0)
        self.assertTrue(torch.equal(out[0], uniform[0]))
        # head 0: walks 0-{3,4}-{0,1}-{3,4,5}; not a known positive -> 5 or the uniform 6
        self.assertTrue(set(out[1, :50].tolist()) <= {5, 6})
        self.assertIn(5, out[1, :50].tolist())
        self.assertTrue(set(out[1, 50:].tolist()) == {3})  # head 2: walk ends at 6 (known), uniform kept
        self.assertTrue(torch.equal(_trainer(hard_neg_fraction=0.0).with_hard_negatives(data, uniform, 0)
                                    [0], uniform[0]))


class PairwiseLossTests(unittest.TestCase):  # I3
    def test_bpr_and_margin(self) -> None:
        pos = torch.tensor([2.0, 0.0])
        neg = torch.tensor([1.0, 3.0, 0.0, -1.0])  # 2 negatives per positive
        bpr = _trainer(lp_loss="bpr")._pairwise_loss(pos, neg)
        expected = -torch.nn.functional.logsigmoid(torch.tensor([1.0, -1.0, 0.0, 1.0])).mean()
        self.assertAlmostEqual(float(bpr), float(expected), places=6)
        margin = _trainer(lp_loss="margin", lp_margin=1.0)._pairwise_loss(pos, neg)
        self.assertAlmostEqual(float(margin), (0 + 2 + 1 + 0) / 4, places=6)


class RoleProjectionTests(unittest.TestCase):  # I4
    def test_role_projects_tails_separately(self) -> None:
        from src.models.link_readout import LinkPredictionReadout

        self.assertFalse(hasattr(LinkPredictionReadout(d=4, decoder_type="dot", input_dim=4), "tail_projection"))
        torch.manual_seed(0)
        readout = LinkPredictionReadout(d=4, decoder_type="dot", input_dim=4, endpoint_projection="role")
        x, index = torch.randn(4, 4), torch.tensor([[0, 1], [2, 3]])
        expected = (readout.endpoint_projection(x[[0, 1]]) * readout.tail_projection(x[[2, 3]])).sum(-1)
        self.assertTrue(torch.allclose(readout(x, index), expected))


class EvaluationNegativesUnchangedTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / "data").exists(), "data/ not linked")
    def test_val_and_test_negatives_do_not_depend_on_card_i_options(self) -> None:
        import os

        from src.configs.config import TrainConfig
        from src.data.link_prediction_dataset import build_link_prediction_dataset

        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            base = {"dataset_name": "imdb_ma", "root": "data"}
            on = {**base, "neg_sampling_ratio": 5, "hard_neg_fraction": 0.5, "lp_loss": "bpr",
                  "decoder_type": "pair_mlp", "link_endpoint_projection": "role"}
            a = build_link_prediction_dataset(TrainConfig.from_dict({"data": base}))
            b = build_link_prediction_dataset(TrainConfig.from_dict({"data": on}))
        finally:
            os.chdir(cwd)
        for name in ("val_pos_edge_index", "val_neg_edge_index", "test_pos_edge_index", "test_neg_edge_index",
                     "test_neg_random_edge_index", "train_pos_edge_index"):
            x, y = getattr(a, name), getattr(b, name)
            self.assertTrue((x is None and y is None) or torch.equal(x, y), name)


if __name__ == "__main__":
    unittest.main()
