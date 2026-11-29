"""Win-plan card C: the LP trainer's `min_epochs` (C2) and `checkpoint_smoothing` (C3), and
`optim.scheduler: warmup_cosine` (C5). Minimal tests (card C)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


class _Logger:
    def log(self, *_a, **_k): return None
    def info(self, *_a, **_k): return None
    def log_summary(self, *_a, **_k): return None


def _run_lp(sequence, patience=2, min_epochs=0, smoothing=1):
    """(best epoch, number of epochs run) of the LP trainer on a synthetic validation AUROC sequence."""
    from src.trainers.link_prediction_trainer import LinkPredictionTrainer
    from src.utils.checkpointer import Checkpointer

    with tempfile.TemporaryDirectory() as tmp:
        cfg = SimpleNamespace(device="cpu", epochs=len(sequence), early_stopping_patience=patience,
                              checkpoint_metric="auroc", log_every=1000, exp_dir=Path(tmp),
                              data=SimpleNamespace(resample_paths=False, eval_draws=1),
                              optim=SimpleNamespace(ema_decay=0.0, grad_clip=0.0),
                              checkpoint_smoothing=smoothing, min_epochs=min_epochs)
        model = torch.nn.Linear(1, 1)
        trainer = LinkPredictionTrainer(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                                        scheduler=None, cfg=cfg, logger=_Logger(),
                                        checkpointer=Checkpointer(Path(tmp), "auroc", "max"))
        values = iter(sequence)
        ran = []
        trainer._train_epoch = lambda _d, e: ran.append(e) or {"loss": 0.0}  # type: ignore[method-assign]
        trainer._eval_epoch = lambda _d, _s, _e=-1: {"loss": 0.0, "auroc": next(values), "mrr": 0.0}  # type: ignore
        trainer._eval_test_sets = lambda _d: {"2hop_auroc": None, "random_auroc": 0.5,  # type: ignore
                                              "2hop_mrr": None, "random_mrr": 0.5}
        trainer.fit(SimpleNamespace(to=lambda _device: SimpleNamespace()))
        return trainer._best_epoch, len(ran)


class MinEpochsTests(unittest.TestCase):
    SEQUENCE = (0.5, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.7, 0.6, 0.6, 0.6, 0.6)

    def test_zero_keeps_the_stop_epoch_and_positive_defers_it(self) -> None:
        self.assertEqual(_run_lp(self.SEQUENCE, min_epochs=0), (1, 4))  # stop at epoch 3, patience 2
        best, ran = _run_lp(self.SEQUENCE, min_epochs=8)
        self.assertGreaterEqual(ran, 8)  # no stop before 8 epochs
        self.assertEqual((best, ran), (7, 10))  # the later improvement is found, then patience stops

    def test_config_default_and_validation(self) -> None:
        from src.configs.config import TrainConfig

        self.assertEqual(TrainConfig.from_dict({}).min_epochs, 0)
        lp = {"data": {"task_type": "link_prediction", "dataset_name": "acm_pp"}}
        self.assertEqual(TrainConfig.from_dict({**lp, "min_epochs": 150}).min_epochs, 150)
        for raw in ({**lp, "min_epochs": -1}, {"min_epochs": 150}):  # negative; NC
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                TrainConfig.from_dict(raw)


class LpSmoothingTests(unittest.TestCase):
    SEQUENCE = (0.50, 0.80, 0.40, 0.70, 0.72, 0.71, 0.30)

    def test_w1_is_today_and_w3_is_the_trailing_mean_argmax(self) -> None:
        self.assertEqual(_run_lp(self.SEQUENCE, patience=100, smoothing=1)[0], 1)
        self.assertEqual(_run_lp(self.SEQUENCE, patience=100, smoothing=3)[0], 5)


class WarmupCosineTests(unittest.TestCase):
    def test_factor(self) -> None:
        from src.builders import warmup_cosine_factor

        self.assertAlmostEqual(warmup_cosine_factor(0, 500), 1 / 20)
        self.assertAlmostEqual(warmup_cosine_factor(19, 500), 1.0)
        self.assertAlmostEqual(warmup_cosine_factor(20, 500), 1.0)
        self.assertAlmostEqual(warmup_cosine_factor(260, 500), 0.5)
        self.assertAlmostEqual(warmup_cosine_factor(500, 500), 0.0)


if __name__ == "__main__":
    unittest.main()
