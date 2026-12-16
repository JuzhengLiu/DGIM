import unittest

import torch

from src.losses.lsnet_fine import _sample, fine_auxiliary


def options(mode, **overrides):
    base = dict(mode=mode, hard_k=64, hard_weight=.02, hard_error=7.,
                teacher_margin=.05, teacher_boost=.5, triplet_margin=.15,
                triplet_weight=.03, samples=128, relation_temperature=.2, relation_weight=.02)
    return {**base, **overrides}


def peaks():
    scores = torch.tensor([.7, .8, .3, .9, .4], requires_grad=True)
    return dict(
        fine_peak_scores=scores, fine_window_ids=torch.tensor([2, 1, 0, 3, 4]),
        gt_mask=torch.tensor([False, True, False, False, False]),
        m_bids=torch.tensor([0, 0, 0, 0, 1]),
        mkpts0_f=torch.tensor([[8., 8.]] * 5),
        mkpts1_f=torch.tensor([[24., 8.], [24., 8.], [16., 8.], [15., 8.], [8., 16.]]),
        hw0_c=(5, 5), hw1_c=(5, 5), T_0to1=torch.eye(3).repeat(2, 1, 1),
        mask0=torch.ones(2, 5, 5, dtype=torch.bool), mask1=torch.ones(2, 5, 5, dtype=torch.bool),
        scale0=torch.ones(2, 2), scale1=torch.ones(2, 2))


def maps():
    # The homography in original pixels is anisotropic. Only after accounting for
    # both resize factors is the true correspondence one cell to the right.
    h, w = 6, 7
    batch = dict(T_0to1=torch.tensor([[[.5, 0., 8.], [0., 2., 0.], [0., 0., 1.]]]),
                 scale0=torch.tensor([[2., 1.]]), scale1=torch.tensor([[1., 2.]]),
                 hw0_c=(h, w), hw1_c=(h, w), window_sampling_seed=78)
    basis = torch.eye(h * w).reshape(1, h * w, h, w)
    rng = torch.Generator().manual_seed(29)
    for v in (0, 1):
        batch[f'teacher_feature{v}'] = basis.roll(v, dims=3).requires_grad_()
        batch[f'teacher_mask{v}'] = torch.ones(1, h, w, dtype=torch.bool)
        batch[f'fine_map{v}'] = torch.randn(1, 5, 4 * h, 4 * w, generator=rng, requires_grad=True)
    return batch


class LSNetFineTests(unittest.TestCase):
    def test_hard_peaks_exclude_gt_and_nearby_and_limit_per_pair(self):
        data = peaks()
        loss, stats = fine_auxiliary(data, options('L2', hard_k=1), 0.)
        p = torch.tensor([.7, .4])
        torch.testing.assert_close(loss, -.02 * (p.square() * torch.log1p(-p)).mean())
        self.assertEqual(stats['hard_peaks'].item(), 1)
        loss.backward()
        self.assertEqual((data['fine_peak_scores'].grad > 0).tolist(), [True, False, False, False, True])

    def test_padding_and_projective_horizon(self):
        data = peaks()
        data['mask1'][0, :, 2:] = False
        data['T_0to1'][1, 2, 0] = -1. / 8
        loss, stats = fine_auxiliary(data, options('L2'), 0.)
        self.assertEqual(stats['hard_peaks'].item(), 0)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(data['fine_peak_scores'].grad.abs().sum().item(), 0)

    def test_zero_candidates(self):
        data = peaks()
        for key in ('fine_peak_scores', 'fine_window_ids', 'm_bids', 'mkpts0_f', 'mkpts1_f'):
            data[key] = data[key][:0]
        loss, stats = fine_auxiliary(data, options('L6'), 0.)
        self.assertEqual(stats['hard_peaks'].item(), 0)
        self.assertEqual(loss.item(), 0)
        loss.backward()

    def test_teacher_weighted_peaks_preserve_total_weight_and_disable_cleanly(self):
        data = peaks()
        baseline, _ = fine_auxiliary(data, options('L2'), 0.)
        off, stats = fine_auxiliary(data, options('L6'), 0.)
        torch.testing.assert_close(off, baseline, atol=0, rtol=0)
        self.assertEqual(stats['teacher_delta'].item(), 0.)
        for v in (0, 1):
            feat = torch.zeros(2, 2, 5, 5)
            feat[:, 0] = 1
            if v == 1:
                feat[0, :, 1, 3] = torch.tensor([0., 1.])
            data[f'teacher_feature{v}'] = feat.requires_grad_()
            data[f'teacher_mask{v}'] = torch.ones(2, 5, 5, dtype=torch.bool)
        loss, stats = fine_auxiliary(data, options('L6'), 1.)
        self.assertGreater(loss.item(), baseline.item())
        torch.testing.assert_close(stats['teacher_delta'], (loss - baseline).detach())
        self.assertFalse(stats['teacher_delta'].requires_grad)
        p = torch.tensor([.7, .3, .4])
        focal = -p.square() * torch.log1p(-p)
        expected = .02 * ((1.5 * focal[0] + focal[1]) / 2.5 + focal[2]) / 2
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNone(data['teacher_feature0'].grad)
        data['teacher_mask1'][0, 1, 3] = False
        masked, _ = fine_auxiliary(data, options('L6'), 1.)
        torch.testing.assert_close(masked, baseline)

    def test_sampling_unique_bounded_and_reproducible(self):
        valid = torch.arange(60).reshape(3, 4, 5) % 3 != 0
        valid[0] = False
        valid[1, 1:] = False
        a, used = _sample(valid, 6, 541)
        b, _ = _sample(valid, 6, 541)
        torch.testing.assert_close(a, b)
        self.assertEqual(used.sum(1).tolist(), [0, 3, 6])
        for idx, keep, mask in zip(a, used, valid):
            self.assertTrue(mask.flatten()[idx[keep]].all())
            self.assertEqual(idx[keep].unique().numel(), keep.sum().item())

    def test_triplet_translation_and_ambiguous_teacher(self):
        data = maps()
        for v in (0, 1):
            data[f'fine_map{v}'] = (data[f'teacher_feature{v}'].detach()
                                     .repeat_interleave(4, 2).repeat_interleave(4, 3))
        loss, stats = fine_auxiliary(data, options('L7'), 1.)
        self.assertEqual(stats['triplets'].item(), 36)
        self.assertEqual(loss.item(), 0)
        data['fine_map1'] = data['fine_map1'].roll(-4, dims=3)
        wrong, _ = fine_auxiliary(data, options('L7'), 1.)
        self.assertGreater(wrong.item(), 0)
        for v in (0, 1):
            data[f'teacher_feature{v}'] = torch.ones_like(data[f'teacher_feature{v}'])
        loss, stats = fine_auxiliary(data, options('L7'), 1.)
        self.assertEqual(stats['triplets'].item(), 0)
        self.assertEqual(loss.item(), 0)

    def test_relations_align_the_pool_centres(self):
        data = maps()
        for v in (0, 1):
            feat = data[f'teacher_feature{v}'].detach()
            for dim in (2, 3):
                feat = .625 * feat + .375 * feat.roll(-1, dims=dim)
            data[f'fine_map{v}'] = feat.repeat_interleave(4, 2).repeat_interleave(4, 3)
        loss, stats = fine_auxiliary(data, options('L8'), 1.)
        self.assertEqual(stats['relation_centres'].item(), 12)
        self.assertLess(abs(loss.item()), 1e-7)

    def test_distillation_gradients_and_schedule(self):
        for mode in ('L7', 'L8'):
            with self.subTest(mode=mode):
                data = maps()
                loss, _ = fine_auxiliary(data, options(mode), 1.)
                half, _ = fine_auxiliary(data, options(mode), .5)
                self.assertGreater(loss.item(), 0)
                torch.testing.assert_close(half, .5 * loss)
                loss.backward()
                for v in (0, 1):
                    grad = data[f'fine_map{v}'].grad
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().sum().item(), 0)
                    self.assertIsNone(data[f'teacher_feature{v}'].grad)
                    data[f'teacher_mask{v}'].zero_()
                masked, _ = fine_auxiliary(data, options(mode), 1.)
                self.assertEqual(masked.item(), 0)
                off, _ = fine_auxiliary({'loss': torch.tensor(1.)}, options(mode), 0.)
                self.assertEqual(off.item(), 0)


if __name__ == '__main__':
    unittest.main()
