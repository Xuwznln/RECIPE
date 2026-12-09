import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from recipe.checkpoints import build_model, save, load
from recipe.descriptors import descriptor_mask
from recipe.evaluation import evaluate
from recipe.runtime import seed_all


class CoreTests(unittest.TestCase):
    def test_ceder_mask(self):
        m = descriptor_mask("ceder")
        self.assertEqual(int(m.sum()), 367)
        self.assertEqual(
            np.flatnonzero(m == 0).tolist(), [362, 363, 368, 369, 371, 372, 373]
        )
        self.assertIsNone(descriptor_mask("retro"))

    def test_missing_truth_and_competition_rank(self):
        cache = [{"correct_idx": 1}, {"correct_idx": None}, {"correct_idx": 0}]

        class Model:
            def eval(self):
                return self

        with patch(
            "recipe.evaluation.score_sample",
            side_effect=[np.array([2.0, 2.0, 1.0]), np.array([1.0, 2.0, 0.0])],
        ):
            m = evaluate(Model(), cache, 4, "cpu")
        self.assertEqual(m["combo_1_full"], 25.0)
        self.assertEqual(m["combo_5_full"], 50.0)
        self.assertEqual(m["combo_mrr_full"], 0.375)
        self.assertEqual(m["valid"], 2)

    def test_roundtrip_and_backward(self):
        torch.set_num_threads(2)
        seed_all(42)
        for mixture in [False, True]:
            config = {
                "dataset": "ceder" if mixture else "retro",
                "mixture_pooling": mixture,
                "dropout": 0.0,
            }
            m = build_model("reranker", config)
            feats = torch.rand(1, 4, 374)
            te = torch.tensor([[8, 26, 0]])
            tf = torch.tensor([[0.6, 0.4, 0.0]])
            tm = te > 0
            ce = torch.tensor([[[8, 26, 0]] * 4])
            cf = torch.tensor([[[0.5, 0.5, 0.0]] * 4])
            cm = ce > 0
            batch = (feats, te, tf, tm, ce, cf, cm, torch.full((1, 4), 2.0))
            scores, cov = m(*batch)
            self.assertEqual(tuple(scores.shape), (1, 4))
            self.assertEqual(tuple(cov.shape), (1, 4, 118))
            loss = scores.square().mean() + cov.square().mean()
            loss.backward()
            self.assertTrue(
                all(
                    torch.isfinite(p.grad).all()
                    for p in m.parameters()
                    if p.grad is not None
                )
            )
            self.assertFalse(
                any(
                    "count_head" in k or "charge_proj" in k or "slot_cross_attn" in k
                    for k in m.state_dict()
                )
            )
            with tempfile.TemporaryDirectory() as d:
                m.eval()
                save(Path(d) / "m.pt", m, "reranker", config)
                other, _ = load(Path(d) / "m.pt")
                with torch.no_grad():
                    torch.testing.assert_close(
                        m(*batch)[0], other(*batch)[0], rtol=0, atol=0
                    )


if __name__ == "__main__":
    unittest.main()
