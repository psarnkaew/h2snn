"""Win-plan card LPS: `data.path_seed` (the seed of the LP WISP draws) and `data.eval_draws` in the LP trainer.
Minimal tests (card LPS): default bit-identical, path_seed = seed gives the default draw, K = 3 = mean of 3 draws."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from src.configs.config import TrainConfig, link_path_seed, without_default_pack_keys
from tests.test_task_heads import _write_tiny_lastfm


def _config(root: Path, seed: int = 3, **data) -> TrainConfig:
    return TrainConfig.from_dict({"device": "cpu", "seed": seed, "data": {
        "dataset_name": "lastfm", "root": str(root), "wisp_walks_per_anchor": 2, "wisp_max_length": 3,
        **data}, "model": {"d": 8, "d_r": 4, "classifier_hidden_dim": 8, "face_mlp_hidden_dim": 8,
                           "edge_mlp_hidden_dim": 8}})


def _cells(groups) -> list:
    return [(g.face_node_index.tolist(), g.face_edge_index.tolist(), g.path_weight.tolist()) for g in groups]


class LpsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _write_tiny_lastfm(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _trainer(self, config, data):
        from src.models.h2snn_model import build_link_prediction_model
        from src.trainers.link_prediction_trainer import LinkPredictionTrainer

        torch.manual_seed(0)
        model = build_link_prediction_model(config, data)
        return LinkPredictionTrainer(model, None, None, config, logger=None, checkpointer=None)

    def test_default_is_off(self) -> None:
        from src.utils.misc import dataclass_to_dict
        from src.data.link_prediction_dataset import build_link_prediction_dataset

        config = _config(self.root)
        self.assertIsNone(config.data.path_seed)
        self.assertEqual(link_path_seed(config), config.seed)
        # the fingerprint view drops the unset key (existing sweeps resume unchanged)
        self.assertNotIn("path_seed", without_default_pack_keys(dataclass_to_dict(config))["data"])
        data = build_link_prediction_dataset(config)
        trainer = self._trainer(config, data)
        self.assertEqual((trainer.eval_draws, trainer._extra_eval_draws), (1, ()))

    def test_path_seed_equal_to_seed_is_the_default_draw(self) -> None:
        from src.data.link_prediction_dataset import build_link_prediction_dataset

        default = build_link_prediction_dataset(_config(self.root))
        same = build_link_prediction_dataset(_config(self.root, path_seed=3))
        other = build_link_prediction_dataset(_config(self.root, path_seed=5))
        seed5 = build_link_prediction_dataset(_config(self.root, seed=5))
        self.assertEqual(_cells(default.face_groups), _cells(same.face_groups))
        self.assertEqual(_cells(other.face_groups), _cells(seed5.face_groups))  # path draw follows path_seed
        self.assertNotEqual(_cells(other.face_groups), _cells(default.face_groups))
        self.assertEqual(other.run_seed, 3)  # negatives etc. keep `seed`
        # training draws: path_seed + epoch
        t_default = self._trainer(_config(self.root), default)
        t_same = self._trainer(_config(self.root, path_seed=3), same)
        t_other = self._trainer(_config(self.root, path_seed=5), other)
        t_seed5 = self._trainer(_config(self.root, seed=5), seed5)
        self.assertEqual(_cells(t_default.training_draw(default, default, 2).face_groups),
                         _cells(t_same.training_draw(same, same, 2).face_groups))
        self.assertEqual(_cells(t_other.training_draw(other, other, 2).face_groups),
                         _cells(t_seed5.training_draw(seed5, seed5, 2).face_groups))

    def test_three_draws_score_is_the_mean_of_the_single_draw_scores(self) -> None:
        from dataclasses import replace

        from src.data.link_prediction_dataset import build_link_prediction_dataset
        from src.utils.misc import compute_link_prediction_metrics

        config = _config(self.root, eval_draws=3)
        data = build_link_prediction_dataset(config)
        trainer = self._trainer(config, data)
        trainer.build_eval_draws(data, data)
        self.assertEqual(len(trainer._extra_eval_draws), 2)
        draws = (data, *trainer._extra_eval_draws)
        self.assertNotEqual(_cells(draws[1].face_groups), _cells(draws[2].face_groups))
        pos, neg = data.val_pos_edge_index, data.val_neg_edge_index
        pos_rel, neg_rel = data.val_pos_edge_relation, data.val_neg_edge_relation
        single = self._trainer(_config(self.root), data)  # K = 1, same weights (seeded init)
        probs_pos, probs_neg = [], []
        for draw in draws:
            single._eval_warm_starts = {}
            score = single.averaged_scorer(replace(draw))
            probs_pos.append(torch.sigmoid(score(pos, pos_rel)))
            probs_neg.append(torch.sigmoid(score(neg, neg_rel)))
        mean_pos, mean_neg = torch.stack(probs_pos).mean(0), torch.stack(probs_neg).mean(0)
        val, _ = trainer._eval_averaged(data)
        score = trainer.averaged_scorer(data)
        self.assertTrue(torch.allclose(torch.sigmoid(score(pos, pos_rel)), mean_pos, atol=1e-5))
        self.assertTrue(torch.allclose(torch.sigmoid(score(neg, neg_rel)), mean_neg, atol=1e-5))
        expected = compute_link_prediction_metrics(torch.logit(mean_pos.double()), torch.logit(mean_neg.double()),
                                                   pos_edge_index=pos, neg_edge_index=neg)
        self.assertAlmostEqual(val["auroc"], expected["auroc"], places=5)


if __name__ == "__main__":
    unittest.main()
