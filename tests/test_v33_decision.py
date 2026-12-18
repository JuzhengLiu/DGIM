"""T4 controls recall pressure per image pair without rewarding false peaks."""

import math
import unittest

import torch

from src.losses.d13_decision import decision_loss


class AdaptiveRetentionTests(unittest.TestCase):
    def test_false_retention_scales_only_its_own_pair_and_is_detached(self):
        # Logit(.75) - log(3) = 0, giving a soft retention of .5 at threshold .5.
        p = torch.full((5,), .75, requires_grad=True)
        delta = torch.full_like(p, -math.log(3), requires_grad=True)
        pair = torch.tensor([0, 0, 1, 2, 2])
        valid = torch.ones(5, dtype=torch.bool)
        good = torch.tensor([True, False, True, False, False])
        loss, stats = decision_loss('T4', p, delta, valid, good, pair, 3, .5)
        # Pair 0 gets half pressure, pair 1 full pressure, pair 2 has no positives.
        self.assertAlmostEqual(loss.item(), .08 * (.94 - .5) * .75)
        self.assertAlmostEqual(stats['gate_retention'].item(), .5)
        self.assertAlmostEqual(stats['gate_false_retention'].item(), .25)
        self.assertAlmostEqual(stats['gate_weight'].item(), .06)
        self.assertEqual(stats['gate_loss'].item(), loss.item())
        self.assertFalse(any(x.requires_grad for x in stats.values()))
        loss.backward()
        self.assertIsNone(p.grad)
        self.assertLess(delta.grad[0].item(), 0.)
        self.assertAlmostEqual(delta.grad[0].item() * 2, delta.grad[2].item())
        self.assertEqual(delta.grad[[1, 3, 4]].tolist(), [0., 0., 0.])

    def test_excludes_invalid_and_originally_rejected_peaks(self):
        p = torch.tensor([.2, .1, .05, .2, .1, .2])
        delta = torch.tensor([-1., .8, .8, .8, .8, .8], requires_grad=True)
        pair = torch.zeros(6, dtype=torch.long)
        valid = torch.tensor([True, True, True, False, True, False])
        good = torch.tensor([True, False, False, False, True, True])
        args = (p, delta, valid, good, pair, 1, .1)
        base, _ = decision_loss('N06', *args)
        loss, stats = decision_loss('T4', *args)
        self.assertGreater(loss.item(), 0.)
        self.assertEqual(loss.item(), base.item())
        self.assertEqual(stats['gate_false_retention'].item(), 0.)
        self.assertAlmostEqual(stats['gate_weight'].item(), .08)
        loss.backward()
        self.assertLess(delta.grad[0].item(), 0.)
        self.assertEqual(delta.grad[1:].tolist(), [0.] * 5)

    def test_empty_all_negative_saturated_and_above_target(self):
        for good_flags, offsets in [([], []), ([False], [0.]), ([True, False], [-1., 50.]),
                                    ([True], [0.])]:
            with self.subTest(good=good_flags, offsets=offsets):
                good = torch.tensor(good_flags, dtype=torch.bool)
                delta = torch.tensor(offsets, requires_grad=True)
                p = torch.full_like(delta, .2)
                loss, stats = decision_loss('T4', p, delta, torch.ones_like(good), good,
                                            torch.zeros_like(good, dtype=torch.long), 4, .1)
                self.assertEqual(loss.item(), 0.)
                self.assertTrue(all(torch.isfinite(x) for x in stats.values()))
                loss.backward()
                self.assertEqual(delta.grad.tolist(), [0.] * len(offsets))


if __name__ == '__main__':
    unittest.main()
