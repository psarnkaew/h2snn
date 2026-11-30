"""Win-plan card LPL: the LP training loss matched to the evaluation (bce_bpr, global pair negatives).
Minimal tests (card LPL): defaults identical, bce_bpr at weight 0 = BCE, global negatives avoid the training
positives and have the right node types."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch


class _Model(torch.nn.Module):
    """One embedding per node; dot-product readout (enough for the trainer's epoch loop)."""

    def __init__(self, num_nodes: int) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Parameter(torch.randn(num_nodes, 4))

    def encode(self, **_: object) -> SimpleNamespace:
        return SimpleNamespace(representation=self.emb)

    def link_readout(self, node_representation, edge_label_index, edge_relation):  # noqa: ANN001
        return (node_representation[edge_label_index[0]] * node_representation[edge_label_index[1]]).sum(-1)

    def diffusion_scalars(self) -> dict:
        return {}


def _data(ratio: int = 2) -> SimpleNamespace:
    # heads (type 0) 0..3, tails (type 1) 4..9; one target relation
    pos = torch.tensor([[0, 0, 1, 2, 3, 3], [4, 5, 6, 7, 8, 9]])
    return SimpleNamespace(train_pos_edge_index=pos, train_pos_edge_relation=torch.zeros(6, dtype=torch.long),
                           num_nodes=10, src_node_offset=0, num_src_nodes=4, dst_node_offset=4, num_dst_nodes=6,
                           run_seed=0, neg_sampling_mode="resample_each_epoch", neg_sampling_ratio=ratio,
                           x=None, node_type=None, edge_index=None, edge_type=None, face_groups=None)


def _epoch(**data_fields) -> torch.Tensor:
    from src.trainers.link_prediction_trainer import LinkPredictionTrainer

    model = _Model(10)
    cfg = SimpleNamespace(device="cpu", data=SimpleNamespace(eval_draws=1, link_batch_size=4, **data_fields),
                          optim=SimpleNamespace(ema_decay=0.0, grad_clip=0.0), checkpoint_smoothing=1,
                          min_epochs=0)
    trainer = LinkPredictionTrainer(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                                    scheduler=None, cfg=cfg, logger=None, checkpointer=None)
    torch.manual_seed(1)
    trainer._train_epoch(_data(), epoch=3)
    return model.emb.detach().clone()


class DefaultsTests(unittest.TestCase):
    def test_defaults_identical(self) -> None:
        from src.configs.config import TrainConfig, without_default_pack_keys
        from src.utils.misc import dataclass_to_dict

        cfg = TrainConfig.from_dict({"data": {"dataset_name": "imdb_ma"}})
        self.assertEqual((cfg.data.lp_pair_weight, cfg.data.lp_pair_negatives), (1.0, "own"))
        view = without_default_pack_keys(dataclass_to_dict(cfg))
        self.assertNotIn("lp_pair_weight", view["data"])
        self.assertNotIn("lp_pair_negatives", view["data"])
        self.assertTrue(torch.equal(_epoch(), _epoch(lp_pair_weight=1.0, lp_pair_negatives="own")))
        with self.assertRaises(ValueError):
            TrainConfig.from_dict({"data": {"dataset_name": "imdb_ma", "lp_pair_negatives": "global"}})


class BceBprTests(unittest.TestCase):
    def test_weight_zero_equals_bce(self) -> None:
        bce = _epoch(lp_loss="bce")
        for negatives in ("own", "global"):
            mixed = _epoch(lp_loss="bce_bpr", lp_pair_weight=0.0, lp_pair_negatives=negatives)
            self.assertTrue(torch.allclose(bce, mixed, atol=1e-7), negatives)
        self.assertFalse(torch.allclose(bce, _epoch(lp_loss="bce_bpr", lp_pair_weight=1.0)))


class GlobalNegativeTests(unittest.TestCase):
    def test_types_and_no_training_positive(self) -> None:
        from src.trainers.link_prediction_trainer import LinkPredictionTrainer

        cfg = SimpleNamespace(device="cpu", data=SimpleNamespace(eval_draws=1, lp_loss="bpr",
                                                                 lp_pair_negatives="global"),
                              optim=SimpleNamespace(ema_decay=0.0), checkpoint_smoothing=1, min_epochs=0)
        trainer = LinkPredictionTrainer(model=torch.nn.Linear(1, 1), optimizer=None, scheduler=None, cfg=cfg,
                                        logger=None, checkpointer=None)
        data = _data()
        out = trainer.global_pair_negatives(data, 5000, epoch=0)
        self.assertEqual(out.shape, (2, 5000))
        self.assertTrue(bool(((out[0] >= 0) & (out[0] < 4)).all()))
        self.assertTrue(bool(((out[1] >= 4) & (out[1] < 10)).all()))
        known = set(map(tuple, data.train_pos_edge_index.t().tolist()))
        self.assertFalse(known & set(map(tuple, out.t().tolist())))
        self.assertEqual(len(set(out[0].tolist())), 4)  # heads not tied to the positives' heads
        self.assertFalse(torch.equal(out, trainer.global_pair_negatives(data, 5000, epoch=1)))  # redrawn


if __name__ == "__main__":
    unittest.main()
