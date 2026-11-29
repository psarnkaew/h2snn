"""Win-plan card E (docs/winplan/card_E.md on design-docs): training-recipe options, off by default.

(E1) `optim.scheduler: warmup_cosine`; (E2) `optim.label_smoothing`; (E4) `optim.adam_beta2`
(`optim.grad_clip` already exists). One test per option; bit-identity at the defaults is covered by
tests/test_v3b_golden.py and tests/test_card23.py, run with this file.
"""

from __future__ import annotations

import math
import unittest

import torch
from torch import nn

from src.builders import build_optimizer, build_scheduler, warmup_cosine_factor
from src.configs.config import (OptimConfig, TrainConfig, reject_full_batch_nc_options,
                                without_default_pack_keys)
from src.trainers.trainer import build_trainer
from src.utils import dataclass_to_dict


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 2)
        self.tau = nn.Parameter(torch.zeros(()))

    def scalar_parameters(self):
        return [self.tau]


def _cfg(**optim) -> TrainConfig:
    return TrainConfig.from_dict({"device": "cpu", "epochs": 100, "data": {"dataset_name": "acm"},
                                  "optim": optim})


class WarmupCosine(unittest.TestCase):
    def test_e1_warmup_cosine(self) -> None:
        f = warmup_cosine_factor(100)  # W = 5
        self.assertAlmostEqual(f(0), 0.2)
        self.assertAlmostEqual(f(4), 1.0)
        self.assertAlmostEqual(f(5), 1.0)
        self.assertAlmostEqual(f(5 + 95 // 2), 0.5 * (1 + math.cos(math.pi * 47 / 95)))
        self.assertAlmostEqual(f(100), 0.0)
        opt = build_optimizer(_Tiny(), _cfg(lr=0.01))
        self.assertIsNone(build_scheduler(opt, _cfg()))  # default stays none
        sched = build_scheduler(opt, _cfg(lr=0.01, scheduler="warmup_cosine"))
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.002)
        for _ in range(5):
            opt.step()
            sched.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.01)
        self.assertAlmostEqual(opt.param_groups[1]["lr"], 0.1)  # scalar group keeps its scale


class LabelSmoothing(unittest.TestCase):
    def test_e2_label_smoothing(self) -> None:
        self.assertEqual(OptimConfig().label_smoothing, 0.0)
        model = _Tiny()
        cfg = _cfg(label_smoothing=0.1)
        trainer = build_trainer(model, build_optimizer(model, cfg), None, cfg, None, None)
        self.assertEqual(trainer.criterion.label_smoothing, 0.1)
        logits, labels = torch.randn(6, 2), torch.tensor([0, 1, 0, 1, 1, 0])
        self.assertTrue(torch.equal(trainer.criterion(logits, labels),
                                    nn.functional.cross_entropy(logits, labels, label_smoothing=0.1)))
        base = build_trainer(model, build_optimizer(model, _cfg()), None, _cfg(), None, None)
        self.assertEqual(base.criterion.label_smoothing, 0.0)
        with self.assertRaisesRegex(ValueError, "label_smoothing"):  # full-batch NC only
            reject_full_batch_nc_options(cfg, "MiniBatchNodeTrainer")
        reject_full_batch_nc_options(_cfg(), "MiniBatchNodeTrainer")


class AdamBeta2(unittest.TestCase):
    def test_e4_adam_beta2_and_fingerprint(self) -> None:
        self.assertEqual(build_optimizer(_Tiny(), _cfg()).param_groups[0]["betas"], (0.9, 0.999))
        opt = build_optimizer(_Tiny(), _cfg(adam_beta2=0.99, grad_clip=1.0))
        self.assertEqual(opt.param_groups[0]["betas"], (0.9, 0.99))
        with self.assertRaises(ValueError):
            _cfg(adam_beta2=1.0)
        # At their off values the new keys leave the tuning fingerprint view unchanged.
        view = without_default_pack_keys(dataclass_to_dict(_cfg()))
        self.assertNotIn("label_smoothing", view["optim"])
        self.assertNotIn("adam_beta2", view["optim"])
        on = without_default_pack_keys(dataclass_to_dict(_cfg(adam_beta2=0.99)))
        self.assertEqual(on["optim"]["adam_beta2"], 0.99)


if __name__ == "__main__":
    unittest.main()
