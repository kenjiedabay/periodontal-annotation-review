"""Offline model-contract checks: no downloaded weights or research data."""
import unittest
import torch
import train_cv as core


class BackboneTests(unittest.TestCase):
    def test_forward_backward_and_probabilities(self):
        torch.set_num_threads(2)
        for name in ("resnet18", "efficientnet_b0", "densenet121"):
            with self.subTest(backbone=name):
                model = core.build_model(2, False, name)
                logits = model(torch.randn(2, 3, 64, 128))
                self.assertEqual(tuple(logits.shape), (2, 2))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                p, z = core.probs_and_pred(logits, "ordinal")
                self.assertTrue(torch.isfinite(p).all())
                self.assertTrue((p >= 0).all())
                self.assertTrue(torch.allclose(p.sum(1), torch.ones(2)))
                self.assertTrue(((z >= 0) & (z <= 2)).all())

    def test_legacy_resnet_keys(self):
        self.assertEqual(list(core.build_model(2, False).state_dict()),
                         list(core.build_model(2, False, "resnet18").state_dict()))


if __name__ == "__main__":
    unittest.main()
