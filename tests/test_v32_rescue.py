"""Endpoint, window and teacher evidence must remain distinct in D13 variants."""
import unittest

import torch

from src.dgim.utils.d13_rescue import D13Rescue


def batch():
    b = torch.arange(5)
    u = torch.tensor([18, 20, 19, 24, 27])
    v = torch.tensor([18, 17, 19, 24, 27])
    pair = torch.zeros_like(b)
    mid = torch.full_like(b, 12)
    real = torch.tensor([True, True, True, False, True])
    active = torch.tensor([True, True, True, True, False])
    common = torch.full((5, 6), .12)
    common[2, 0] = .8
    conf = torch.full((5, 25, 25), .001)
    conf[:, 12, 12] = common[:, 0]
    logits = torch.zeros(5, requires_grad=True)
    src = torch.stack((u % 8, u // 8), 1).float() * 8
    dst = torch.stack((v % 8, v // 8), 1).float() * 8
    # Pixel 0 is correct. Pixel 1 is wrong. Pixel 2 already has high confidence.
    # Pixels 3 and 4 are respectively a GT injection and an inactive point.
    data = dict(study_windows=(torch.ones(5, 25, 8), torch.ones(5, 25, 8)),
                study_aux=torch.tensor(.03), guide_stats={}, hw0_c=(8, 8), hw1_c=(8, 8),
                T_0to1=torch.eye(3)[None], fine_strength=1., study_teacher=torch.tensor(.01))
    for k in (0, 1):
        data[f'teacher_feature{k}'] = torch.eye(64).reshape(1, 64, 8, 8)
        data[f'teacher_mask{k}'] = torch.ones(1, 8, 8, dtype=torch.bool)
    return (torch.tensor([-.3, -.1, .2, -.2, -.3]), logits, common, conf, b, mid, mid,
            pair, u, v, real, active, src, dst, data)


class RescueTests(unittest.TestCase):
    def test_neutral_heads_no_rng_drift_and_no_labels_for_inference(self):
        for mode in ('N04', 'N05', 'N08'):
            args = batch()
            state = torch.get_rng_state()
            model = D13Rescue(mode)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            torch.testing.assert_close(model(*args), args[0], atol=0., rtol=0.)
            if mode != 'N08':
                args[-1]['study_aux'].backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            model.eval().half()
            # The study windows are the only input from the batch at inference.
            windows = {'study_windows': tuple(f.half() for f in args[-1]['study_windows'])}
            torch.testing.assert_close(model(*args[:-1], windows), args[0])

    def test_window_never_changes_a_positive_correction(self):
        model = D13Rescue('N04').eval()
        args = batch()
        with torch.no_grad():
            model.window[-1].bias.fill_(100)
        out = model(*args)
        torch.testing.assert_close(out, args[0] - .35 * args[0].clamp_max(0))
        with torch.no_grad():
            model.window[-1].bias.fill_(-10)
        torch.testing.assert_close(model(*args), args[0])

    def test_visual_limits_and_boundary_support(self):
        model = D13Rescue('N05')
        for sign, change in ((1., .90), (-1., -.45)):
            args = batch()
            with torch.no_grad():
                model.visual[-1].bias.fill_(sign * 100)
            out = model(*args)
            torch.testing.assert_close(out[:2], args[0][:2] + change)
            self.assertEqual(out[2].item(), args[0][2].item())
            self.assertEqual(args[-1]['guide_stats']['rescue_band'].item(), .5)

    def test_teacher_only_changes_loss_and_only_at_risk_positive_gradients(self):
        model = D13Rescue('N08')
        args = batch()
        data = args[-1]
        model(*args)
        self.assertEqual(data['guide_stats']['rescue_teacher'].item(), .25)
        self.assertGreater(data['study_teacher'].item(), .01)
        data['study_teacher'].backward()
        torch.testing.assert_close(args[1].grad, torch.tensor([-.00125, 0., 0., 0., 0.]))
        data['teacher_mask1'].zero_()
        model(*args)
        self.assertEqual(data['guide_stats']['rescue_teacher'].item(), 0.)
        # Scheduled stop: neither the teacher cache nor a GT key is needed.
        torch.testing.assert_close(model(*args[:-1], {'fine_strength': 0.}), args[0])

    def test_no_selected_candidates(self):
        for mode in ('N04', 'N05', 'N08'):
            args = batch()
            data = args[-1]
            out = D13Rescue(mode)(*(v[:0] for v in args[:-1]), data)
            self.assertEqual(len(out), 0)
            total = data['study_aux'] + data['study_teacher']
            self.assertAlmostEqual(total.item(), .04)
            total.backward()

    def test_teacher_percentile_requires_diverse_valid_rivals_in_both_views(self):
        model = D13Rescue('N08')
        args = batch()
        data = args[-1]
        data['teacher_mask0'].zero_()
        data['teacher_mask0'].flatten()[18] = True
        model(*args)
        self.assertEqual(data['guide_stats']['rescue_teacher'].item(), 0.)
        self.assertAlmostEqual(data['study_teacher'].item(), .01)


if __name__ == '__main__':
    unittest.main()
