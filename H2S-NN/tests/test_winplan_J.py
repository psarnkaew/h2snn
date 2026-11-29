"""Win-plan card J: the mini-batch NC trainer options (one minimal test per option; defaults = off).

J5 log_solver_stats: logging only (same result as off) and tau / PCG keys in the train block.
J1 patience_unit evals: patience counted per evaluation, not per `eval_period` epochs.
J2 lr_schedule warmup_cosine: linear warm-up to lr, cosine to 0 over all steps.
J6 loss: weighted CE = F.cross_entropy(weight=w); focal with gamma 0 = (weighted) CE.
tau options (model.tau_learnable false = theta_tau frozen; model.tau_max = cap): one epoch leaves a frozen
theta unchanged; a cap below tau_init gives tau = tau_max.
"""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from unittest import mock

import torch

from src.configs.config import MiniBatchTrainerOptions
from tests.partMB_fixtures import restore_real_data, unreachable_real_data
from tests.test_partMB_trainer import trainer_for


def setUpModule() -> None:
    unreachable_real_data()


def tearDownModule() -> None:
    restore_real_data()


def _fit(**top) -> tuple[dict, list[dict]]:
    with trainer_for(8, 16, **top) as (cfg, graph, _, tr):
        tr.fit(graph)
        best = json.loads((cfg.exp_dir / "best_test_metrics.json").read_text())
        rows = [json.loads(line) for line in tr.logger.metrics_path.read_text().splitlines()]
    return best, rows


class WinplanJTests(unittest.TestCase):
    def test_j5_logging_only(self) -> None:
        off, rows_off = _fit()
        on, rows_on = _fit(minibatch_trainer={"log_solver_stats": True})
        self.assertEqual(off, on)
        self.assertEqual([r["val"] for r in rows_off], [r["val"] for r in rows_on])
        self.assertNotIn("tau", rows_off[0]["train"])
        for key in ("tau", "pcg_fwd_iters_max", "pcg_bwd_iters_mean", "pcg_fwd_rel_residual_max", "lr"):
            self.assertIn(key, rows_on[-1]["train"])

    def test_j1_patience_in_evaluations(self) -> None:
        stops = {}
        for unit in ("epochs", "evals"):
            with trainer_for(8, 16, epochs=40, early_stopping_patience=3,
                             minibatch_trainer={"patience_unit": unit}) as (cfg, graph, _, tr):
                cfg.data.eval_period = 2
                with mock.patch.object(tr.checkpointer, "save_if_best", side_effect=[True] + [False] * 40):
                    tr.fit(graph)
                stops[unit] = [json.loads(x)["epoch"] for x in tr.logger.metrics_path.read_text().splitlines()]
        self.assertEqual(stops["epochs"], [0, 2, 4])     # bad += 2 per evaluation
        self.assertEqual(stops["evals"], [0, 2, 4, 6])   # bad += 1 per evaluation

    def test_j2_warmup_cosine(self) -> None:
        with trainer_for(8, 16, epochs=10, minibatch_trainer={"lr_schedule": "warmup_cosine",
                                                              "warmup_fraction": 0.2}) as (cfg, graph, _, tr):
            base = [g["lr"] for g in tr.optimizer.param_groups]
            scheduler = tr._lr_scheduler(graph)  # 10 epochs x 2 steps = 20 steps, warm-up 4
            ratio = tr.optimizer.param_groups[-1]["lr"] / tr.optimizer.param_groups[0]["lr"]
            self.assertAlmostEqual(ratio, base[-1] / base[0])  # every group scaled alike
            lrs = []
            for _ in range(20):
                lrs.append(tr.optimizer.param_groups[0]["lr"])
                tr.optimizer.step()
                scheduler.step()
            self.assertAlmostEqual(lrs[0], base[0] / 4)
            self.assertAlmostEqual(lrs[3], base[0])
            self.assertAlmostEqual(lrs[4], base[0])
            self.assertTrue(all(a >= b for a, b in zip(lrs[4:], lrs[5:])))
            self.assertLess(lrs[-1], 0.05 * base[0])

    def test_j6_weighted_and_focal(self) -> None:
        with trainer_for(8, 16) as (cfg, graph, _, tr):
            logits = torch.randn(7, 3, dtype=torch.float64)
            labels = torch.tensor([0, 1, 2, 2, 1, 0, 2])
            w = (1.0, 5.0, 2.0)
            tr.options = MiniBatchTrainerOptions(loss="weighted_cross_entropy", class_weights=w)
            expect = torch.nn.functional.cross_entropy(logits, labels, weight=torch.tensor(w, dtype=torch.float64))
            self.assertTrue(torch.allclose(tr._train_loss(logits, labels, False), expect))
            tr.options = MiniBatchTrainerOptions(loss="focal", focal_gamma=0.0)
            self.assertTrue(torch.allclose(tr._train_loss(logits, labels, False),
                                           torch.nn.functional.cross_entropy(logits, labels)))
            tr.options = replace(tr.options, focal_gamma=2.0)
            self.assertLess(float(tr._train_loss(logits, labels, False)),
                            float(torch.nn.functional.cross_entropy(logits, labels)))


class TauOptionTests(unittest.TestCase):
    def test_tau_freeze_and_cap(self) -> None:
        import tests.test_partMB_trainer as mb

        original = mb._raw
        for model_keys in ({"tau_learnable": False, "tau_init": 2.0}, {"tau_init": 4.0, "tau_max": 1.5}):
            def raw(*args, _keys=model_keys, **kwargs):
                payload = original(*args, **kwargs)
                payload["model"].update(_keys)
                return payload

            with self.subTest(**model_keys), mock.patch.object(mb, "_raw", raw), \
                    trainer_for(8, 16) as (cfg, graph, model, tr):
                from src.trainers.minibatch_trainer import TrainingOrder

                theta = float(model.theta_tau.detach())
                tr.train_epoch(graph, TrainingOrder(graph.target_indices[graph.target_train_mask], cfg.seed), 0)
                if "tau_max" in model_keys:
                    self.assertAlmostEqual(float(model.tau()), 1.5, places=5)
                else:
                    self.assertEqual(float(model.theta_tau.detach()), theta)
                    self.assertAlmostEqual(float(model.tau()), 2.0, places=5)


if __name__ == "__main__":
    unittest.main()
