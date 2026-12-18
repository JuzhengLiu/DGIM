"""CPU-sized tests for the LSNet geometry heads and teacher-only signals."""

import unittest

import torch

from src.config.fine_study import V33_STUDIES, V34_ABLATIONS
from src.dgim.utils.fine_geometry import FineGeometry, _affine_error, _conflicts, _window_targets


def fixture():
    # Full coarse prediction support, with identity correspondences.
    ids = torch.arange(64)
    zeros = torch.zeros_like(ids)
    eye = torch.eye(64)[None]
    u = torch.tensor([18, 20, 28, 36, 37, 45, 18])
    v = torch.tensor([18, 20, 28, 36, 18, 45, 18])
    w = torch.arange(len(u))
    f = torch.eye(64).reshape(1, 64, 8, 8)
    mask = torch.ones(1, 8, 8, dtype=torch.bool)
    conf = torch.full((len(u), 25, 25), .001)
    conf[:, 12, 12] = .2
    conf.requires_grad_()
    mid = torch.full_like(w, 12)
    data = dict(b_ids=torch.zeros_like(w), i_ids=u, j_ids=v,
                gt_mask=w == len(w)-1, T_0to1=torch.eye(3)[None], T_1to0=torch.eye(3)[None],
                hw0_c=(8, 8), hw1_c=(8, 8), mask0=mask, mask1=mask,
                conf_matrix_0_to_1=eye, conf_matrix_1_to_0=eye,
                full_coarse_ids=(zeros, ids, ids, torch.ones_like(ids).float()),
                study_windows=(torch.ones(7, 25, 8), torch.ones(7, 25, 8)),
                teacher_feature0=f, teacher_feature1=f, teacher_mask0=mask,
                teacher_mask1=mask, fine_strength=1.)

    def center(cell):
        return torch.stack((cell % 8, cell // 8), 1).float() * 8
    return (conf, w, mid, mid, conf.detach()[:, 12, 12], center(u), center(v), data)


class GeometryTests(unittest.TestCase):
    def test_identity_recalibration_and_excluding_injected_gt(self):
        for mode in ('M01', 'D13', 'M02', 'D14', 'M05', *V33_STUDIES, *V34_ABLATIONS):
            args = fixture()
            model = FineGeometry({'mode': mode})
            q = model(*args)
            torch.testing.assert_close(q, args[4], rtol=0, atol=0)
            data = args[-1]
            self.assertGreater(data['guide_stats']['geo_active'].item(), 0.)
            self.assertGreater(data['guide_stats']['geo_neg'].item(), 0.)
            self.assertLessEqual(data['guide_stats']['geo_pos'].item(), 5.)
            total = data['study_aux'] + data.get('study_teacher', 0.)
            total.backward()
            for param in model.parameters():
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
            if mode in ('D13', 'D14', *V34_ABLATIONS):
                self.assertGreater(data['guide_stats']['geo_teacher_fraction'].item(), 0.)
                self.assertGreaterEqual(data['study_teacher'].item(), 0.)
            with torch.no_grad():
                model.head[-1].bias.fill_(-4)
            corrected = model(*fixture())
            self.assertLess(corrected[4].item(), .1)
            self.assertEqual(corrected[-1].item(), args[4][-1].item())

    def test_teacher_never_needed_at_evaluation_or_after_schedule(self):
        for mode in ('D13', 'D14', *V33_STUDIES, *V34_ABLATIONS):
            args = fixture()
            data = args[-1]
            for key in list(data):
                if key.startswith('teacher_'):
                    del data[key]
            model = FineGeometry({'mode': mode})
            data['fine_strength'] = 0.
            q = model(*args)
            self.assertNotIn('study_teacher', data)
            for key in ('T_0to1', 'T_1to0', 'gt_mask', 'mask0', 'mask1'):
                del data[key]
            model.eval()
            data['fine_strength'] = 1.
            torch.testing.assert_close(model(*args), q)
            half = model.half()
            torch.testing.assert_close(half(args[0].half(), *args[1:]), q)

    def test_corrected_coordinates_follow_affine_support_and_reject_collinearity(self):
        x = torch.tensor([[[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]]])
        y = x @ torch.tensor([[1., .5], [.25, 2.]])
        w = torch.tensor([[.2, .3, .15, .35]])
        err, ok = _affine_error(x, y, w)
        self.assertTrue(ok.item())
        self.assertLess(err.item(), 1e-5)
        err, _ = _affine_error(x, y + torch.tensor([3., 4.]), w)
        self.assertAlmostEqual(err.item(), 5., places=4)
        _, ok = _affine_error(x * torch.tensor([1., 0.]), y, w)
        self.assertFalse(ok.item())

    def test_empty_support_and_no_selected_peaks(self):
        for mode in ('M01', 'D13', 'M02', 'D14', 'M05', *V33_STUDIES, *V34_ABLATIONS):
            args = fixture()
            data = args[-1]
            model = FineGeometry({'mode': mode})
            data['full_coarse_ids'] = tuple(t[:0] for t in data['full_coarse_ids'])
            out = model(*(t[:0] for t in args[:-1]), data)
            self.assertEqual(out.numel(), 0)
            total = data['study_aux'] + data.get('study_teacher', 0.)
            self.assertEqual(total.item(), 0.)
            total.backward()

    def test_gate_input_ablations_keep_eligibility_and_all_other_evidence(self):
        def evidence(mode):
            args = fixture()
            model = FineGeometry({'mode': mode})
            features = []
            model.head.register_forward_pre_hook(lambda _, x: features.append(x[0].detach()))
            model(*args)
            return features[0], args[-1]['guide_stats']['geo_active']

        full, eligible = evidence('D13')
        for mode, cols in [('W01', slice(6, 8)), ('W02', slice(0, 4))]:
            measured, active = evidence(mode)
            expected = full.clone()
            self.assertTrue(expected[:, cols].any())
            expected[:, cols] = 0.
            torch.testing.assert_close(measured, expected)
            torch.testing.assert_close(active, eligible)

    def test_window_feasibility_respects_scale_padding_and_uncertainty(self):
        data = fixture()[-1]
        data['scale0'] = data['scale1'] = torch.tensor([[.875, .875]])
        pair = torch.zeros(3, dtype=torch.long)
        tags = torch.tensor([18, 18, 18])
        dest = torch.tensor([18, 20, 21])
        # For centre separations 0, 16, 24 and scale 0.875: certain, impossible, impossible.
        good, valid = _window_targets(data, pair, tags, dest)
        self.assertEqual(good.tolist(), [True, False, False])
        self.assertEqual(valid.tolist(), [True, True, True])
        data['scale0'] = data['scale1'] = torch.tensor([[.75, .75]])
        good, valid = _window_targets(data, pair, tags, dest)
        self.assertEqual(valid.tolist(), [True, False, True])
        data['mask0'].zero_()
        good, _ = _window_targets(data, pair, tags, dest)
        self.assertFalse(good.any())

    def test_conflicts_never_mix_pairs_or_repeated_samples(self):
        x = torch.tensor([[0, 0], [0, 0], [0, 0], [0, 0], [8, 8]])
        y = torch.tensor([[0, 0], [0, 0], [1, 1], [2, 2], [8, 8]])
        batch = torch.tensor([0, 0, 1, 0, 0])
        eligible = torch.tensor([True, True, True, False, True])
        p = torch.full((5,), .5)
        _, active = _conflicts(x, y, batch, p, eligible)
        self.assertFalse(active[eligible].any())
        features, active = _conflicts(x, y, batch, p, torch.ones_like(eligible))
        self.assertEqual(active.tolist(), [True, True, False, True, False])
        self.assertAlmostEqual(features[3, 1].item(), .5)


if __name__ == '__main__':
    unittest.main()
