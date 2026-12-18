"""Teacher distribution, geometric veto and gradient isolation tests."""
import unittest

import torch

from src.dgim.utils.fine_geometry import _fit_log_prob, _redistribute, _verify_teacher


class TeacherTests(unittest.TestCase):
    def test_kl_uses_actual_fit_mass_but_only_trains_trusted_logits(self):
        logits = torch.tensor([[2., -1., 8., -8.]], requires_grad=True)
        quality = torch.tensor([[.3, .8, .99, 0.]], requires_grad=True)
        trusted = torch.tensor([[True, True, False, False]])
        q = torch.tensor([[.2, .8, 0., 0.]])
        log_p = _fit_log_prob(logits, quality, trusted)
        expected = quality * logits.sigmoid() * trusted
        torch.testing.assert_close(log_p.exp(), expected / expected.sum())
        (-(q * log_p).sum()).backward()
        self.assertIsNone(quality.grad)
        torch.testing.assert_close(logits.grad, (log_p.exp() - q) * (-logits).sigmoid())
        self.assertEqual(logits.grad[0, 2:].tolist(), [0., 0.])

    def test_weight_mass_preserved(self):
        w = torch.tensor([[.3, .2, .1, .4]])
        trusted = torch.tensor([[False, True, False, True]])
        proposal = _redistribute(w, trusted, torch.tensor([[0., .75, 0., .25]]))
        torch.testing.assert_close(proposal, torch.tensor([[.3, .45, .1, .15]]))

    def test_projection_with_different_scales_and_wrong_candidate(self):
        # x -> y has a true resized shift of (8,0), while the observed
        # destination has no shift. Four good supports and one outlier.
        pair = torch.zeros(4, dtype=torch.long)
        xy = torch.full((4, 2), 32.)
        h = torch.tensor([[[.5, 0., 8.], [0., 2., 0.], [0., 0., 1.]]])
        data = dict(T_0to1=h, T_1to0=h.inverse(), scale0=torch.tensor([[2., 1.]]),
                    scale1=torch.tensor([[1., 2.]]))
        dx = torch.tensor([[[-1., -1.], [1., -1.], [-1., 1.], [1., 1.], [0., 2.]]]).repeat(4,1,1)
        dy = dx + torch.tensor([1., 0.])
        dy[:, -1, 0] -= .75
        dx[3, :, 1] = 0.  # collinear
        good = torch.tensor([.25, .25, .25, .25, 0.])
        bad = torch.full((5,), .2)
        w = torch.stack([bad, good, bad, bad]).requires_grad_()
        q = torch.stack([good, bad, good, good])
        accepted, stats = _verify_teacher(data, pair, xy, xy, dx, dy, w, q.bool() | w.bool(), q,
                                          torch.tensor([True, True, False, True]))
        self.assertEqual(accepted.tolist(), [True, False, False, False])
        self.assertEqual(stats['geo_acceptance'].item(), .5)
        self.assertGreater(stats['geo_gain_px'].item(), 0.)
        self.assertTrue(all(not v.requires_grad for v in stats.values()))
