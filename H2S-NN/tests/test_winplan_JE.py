"""Win-plan card JE: `data.eval_draws` in the mini-batch NC trainer (as card 23 C4; default 1 = off).

K = 1: the evaluation is that of today (same ids, logits, labels as the single-draw code path).
K = 3: the returned logits are log of the mean of the three single-draw softmax probabilities, where
draw k is the single evaluation draw of a K = 1 trainer with seed `seed + EVAL_DRAW_SEED_STRIDE * k`.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import torch

from src.configs.config import EVAL_DRAW_SEED_STRIDE
from src.trainers.minibatch_trainer import MiniBatchNodeTrainer
from tests.partMB_fixtures import restore_real_data, unreachable_real_data
from tests.test_partMB_trainer import trainer_for


def setUpModule() -> None:
    unreachable_real_data()


def tearDownModule() -> None:
    restore_real_data()


def _with(cfg, tr, **overrides) -> MiniBatchNodeTrainer:
    top = {k: v for k, v in overrides.items() if k != "eval_draws"}
    data = replace(cfg.data, eval_draws=overrides.get("eval_draws", cfg.data.eval_draws))
    return MiniBatchNodeTrainer(tr.model, None, replace(cfg, data=data, **top), tr.logger, tr.checkpointer)


class WinplanJETests(unittest.TestCase):
    def test_k1_is_today(self) -> None:
        with trainer_for(8, 16) as (cfg, graph, _, tr):
            self.assertEqual(tr.eval_draws, 1)
            mask = graph.target_val_mask
            targets = graph.target_indices[mask]
            expected = tr._forward_split(graph, targets, tr.evaluation_cells(graph), 4)
            got = tr.evaluate(graph, mask, batch_size=4)
            for a, b in zip(got, expected):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual(tr._extra_evaluation_cells, {})

    def test_k3_is_the_mean_of_three_single_draw_forwards(self) -> None:
        with trainer_for(8, 16) as (cfg, graph, model, tr):
            model.double()
            graph64 = replace(graph, x=graph.x.double())
            mask = graph64.target_test_mask
            k3 = _with(cfg, tr, eval_draws=3)
            _, logits, _ = k3.evaluate(graph64, mask, batch_size=4)
            singles = [torch.softmax(_with(cfg, tr, seed=cfg.seed + EVAL_DRAW_SEED_STRIDE * k)
                                     .evaluate(graph64, mask, batch_size=4)[1], dim=-1) for k in range(3)]
            mean = torch.stack(singles).mean(dim=0)
            self.assertTrue(torch.allclose(logits.exp(), mean, rtol=0, atol=1e-12))
            self.assertFalse(torch.allclose(singles[0], singles[1]))  # the draws differ


if __name__ == "__main__":
    unittest.main()
