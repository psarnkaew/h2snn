"""Win-plan card NCL: training-loss options of the full-batch NC trainer (minimal tests, as carded)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from src.configs.config import OptimConfig
from src.trainers.trainer import Trainer


def _trainer(**optim) -> Trainer:
    trainer = object.__new__(Trainer)
    trainer.cfg = SimpleNamespace(optim=OptimConfig(**optim))
    trainer.criterion = nn.CrossEntropyLoss()
    return trainer


def _data(multilabel: bool):
    g = torch.Generator().manual_seed(0)
    n, c = 40, 4
    y = (torch.rand(n, c, generator=g) < 0.3).long() if multilabel else torch.randint(0, c, (n,), generator=g)
    mask = torch.zeros(n, dtype=torch.bool)
    mask[:30] = True
    data = SimpleNamespace(target_y=y, target_train_mask=mask, is_multilabel=multilabel)
    output = SimpleNamespace(logits=torch.randn(n, c, generator=g))
    return data, output


class NCLossTests(unittest.TestCase):
    def test_defaults_bit_identical(self) -> None:
        for multilabel in (False, True):
            data, output = _data(multilabel)
            trainer = _trainer()
            a, _ = trainer._compute_metrics(output, data, data.target_train_mask, 0, training=True)
            b, _ = trainer._compute_metrics(output, data, data.target_train_mask, 0)
            self.assertTrue(torch.equal(a, b))

    def test_posweight_power_zero_is_bce(self) -> None:
        data, output = _data(True)
        m = data.target_train_mask
        got = _trainer(multilabel_loss="bce_posweight", posweight_power=0.0)._train_loss(
            output.logits[m], data.target_y[m], data)
        ref = nn.functional.binary_cross_entropy_with_logits(output.logits[m], data.target_y[m].float())
        torch.testing.assert_close(got, ref)

    def test_focal_gamma_zero_is_ce_and_bce(self) -> None:
        for multilabel in (False, True):
            data, output = _data(multilabel)
            m = data.target_train_mask
            if multilabel:
                trainer = _trainer(multilabel_loss="focal", focal_gamma=0.0)
                ref = nn.functional.binary_cross_entropy_with_logits(output.logits[m], data.target_y[m].float())
            else:
                trainer = _trainer(nc_loss="focal", focal_gamma=0.0)
                ref = nn.functional.cross_entropy(output.logits[m], data.target_y[m])
            torch.testing.assert_close(trainer._train_loss(output.logits[m], data.target_y[m], data), ref)

    def test_label_smoothing_matches_torch(self) -> None:
        data, output = _data(False)
        m = data.target_train_mask
        loss, _ = _trainer(label_smoothing=0.1)._compute_metrics(output, data, m, 0, training=True)
        torch.testing.assert_close(loss, nn.CrossEntropyLoss(label_smoothing=0.1)(output.logits[m], data.target_y[m]))


if __name__ == "__main__":
    unittest.main()
