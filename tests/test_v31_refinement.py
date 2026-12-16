"""Regression tests for the P20 reranking, offset and sampling variants."""

import unittest

import torch
from torch.nn import functional as F

from src.dgim.dgim_module.fine_preprocess import FinePreprocess, LocalAffine, self_similarity
from src.dgim.utils.fine_matching import FineMatching
from src.dgim.utils.fine_refinement import FineRefinement
from src.dgim.utils.supervision import spvs_fine


def config(mode):
    return dict(fine_window_size=5, backbone=dict(block_dims=[4, 6, 8]),
                fine=dict(dsmax_temperature=.1, thr=.1), fine_study=dict(mode=mode))


def frame(n=1):
    return dict(hw0_i=(64, 64), hw1_i=(64, 64), hw0_c=(8, 8), hw1_c=(8, 8),
                hw0_f=(32, 32), hw1_f=(32, 32), b_ids=torch.zeros(n, dtype=torch.long),
                i_ids=torch.full((n,), 27), j_ids=torch.full((n,), 27),
                gt_mask=torch.zeros(n, dtype=torch.bool), T_0to1=torch.eye(3)[None],
                T_1to0=torch.eye(3)[None], count_fine_windows=True)


class FineRefinementTests(unittest.TestCase):
    def test_rerank_true_alternative_preserves_threshold_and_trains(self):
        ref = FineRefinement({'mode': 'M03'}, 4)
        data = frame(3)
        conf = torch.zeros(3, 25, 25)
        # The strongest false peak has an adjacent shoulder. NMS must skip
        # that shoulder and retain the genuine runner-up at the window centre.
        conf[0, 10, 14], conf[0, 10, 13], conf[0, 12, 12] = .31, .30, .29
        conf[1, 10, 14], conf[1, 12, 12] = .15, .09
        conf[2, 12, 12] = .09
        x = torch.zeros(3, 25, 4)
        x[:, 12, 0] = 1.
        with torch.no_grad():
            ref.rerank[0].weight.zero_()
            ref.rerank[0].bias.zero_()
            ref.rerank[0].weight[0, 0] = 1.
        win, i, j, score = ref.select(conf, x, x, data, .1)
        self.assertEqual(win.tolist(), [0, 1])
        self.assertEqual(i.tolist(), [10, 10])
        self.assertEqual(j.tolist(), [14, 14])
        self.assertEqual(data['guide_stats']['rank_recoverable'], .5)
        data['study_aux'].backward()
        self.assertLess(ref.rerank[-1].weight.grad[0, 0].item(), 0.)
        with torch.no_grad():
            ref.rerank[-1].weight[0, 0] = 3.
        ref.eval()
        win, i, j, score = ref.select(conf, x, x, {}, .1)
        self.assertEqual(i.tolist(), [12, 10])
        self.assertEqual(j.tolist(), [12, 14])
        torch.testing.assert_close(score, torch.tensor([.29, .15]))

    def test_offset_only_corrects_reachable_peaks(self):
        ref = FineRefinement({'mode': 'M08'}, 4)
        data = frame(3)
        data['gt_mask'][-1] = True
        conf = torch.rand(3, 25, 25)
        win = torch.arange(3)
        indices = torch.tensor([0, 12, 24])
        logits = torch.randn(3, 4)
        torch.testing.assert_close(ref.offset(logits, conf, win, indices, indices), logits)
        # 6 px can be brought below 5, 8 px cannot. The third is injected GT.
        src = torch.full((3, 2), 24., requires_grad=True)
        dst = torch.tensor([[30., 24.], [32., 24.], [30., 24.]], requires_grad=True)
        ref.offset_loss(src, dst, win, data)
        self.assertEqual(data['guide_stats']['near_reachable'], 1)
        data['study_aux'].backward()
        self.assertLess(src.grad[0, 0], 0.)
        self.assertGreater(dst.grad[0, 0], 0.)
        self.assertEqual(dst.grad[1:].abs().sum(), 0.)

    def test_empty_selection_has_finite_aux_and_gradient(self):
        for mode in ('M03', 'M08'):
            model = FineMatching(config(mode))
            d = frame()
            x = torch.zeros(1, 25, 4)
            out = model.get_fine_match(torch.zeros(1, 25, 25), x, x, d)
            self.assertEqual(len(out['mconf_f']), 0)
            self.assertEqual(d['study_aux'], 0.)
            d['study_aux'].backward()
            self.assertTrue(all(p.grad is not None for p in model.refinement.parameters()))

    def test_affine_sampling_is_bilinear_and_differentiable(self):
        f = torch.arange(32.).view(2, 1, 4, 4).requires_grad_()
        pair = torch.tensor([1, 0])
        xy = torch.tensor([[[1.5, 1.25], [3.25, 2.5]], [[-.25, .5], [.2, 1.2]]], requires_grad=True)
        y = LocalAffine.sample(f, pair, xy)
        oracle = F.grid_sample(f[pair], (xy[:, None] + .5) / 2 - 1, align_corners=False)
        torch.testing.assert_close(y, oracle[:, :, 0].transpose(1, 2))
        y.sum().backward()
        torch.testing.assert_close(xy.grad[0, 0], torch.tensor([1., 4.]))
        self.assertGreater(f.grad.abs().sum(), 0.)

    def test_affine_supervision_and_output_use_same_coordinates(self):
        d = frame()
        d.update(image0=torch.zeros(1, 1, 64, 64), image1=torch.zeros(1, 1, 64, 64),
                 mask0=torch.ones(1, 8, 8, dtype=torch.bool), mask1=torch.ones(1, 8, 8, dtype=torch.bool))
        model = LocalAffine(6)
        with torch.no_grad():
            model.predict[-1].bias[2] = torch.atanh(torch.tensor(.8))
        q = torch.randn(1, 6, 16, 16)
        target = torch.randn(1, 4, 32, 32)
        model(q, q, target, d, stride=4)
        spvs_fine(d, {'DGIM': {'RESOLUTION': (8, 2), 'FINE_WINDOW_SIZE': 5}})
        # A +1 target translation leaves four valid target columns. Source
        # centre now maps at index 11 rather than 12.
        labels = d['conf_matrix_f_gt']
        self.assertEqual(labels.sum(), 20)
        self.assertEqual(labels[0, 12, 11], 1.)
        pt = FineRefinement.warp_target(torch.tensor([[12, 12]]), torch.tensor([0]),
                                        torch.tensor([11]), torch.tensor([[.25, 0.]]), 2., d)
        torch.testing.assert_close(pt, torch.tensor([[24.5, 24.]]))

    def test_m09_m10_common_initialization_and_gradients(self):
        def make(mode):
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(66)
                return FinePreprocess(config(mode)), FineMatching(config(mode))

        fpn0, matcher0 = make('')
        x2 = torch.randn(2, 6, 16, 16)
        x1 = torch.randn(2, 4, 32, 32)
        coarse = (torch.randn(1, 64, 8), torch.randn(1, 64, 8))

        def run(fpn, matcher):
            d = frame()
            d.update(feats_x2=x2, feats_x1=x1)
            a, b = fpn(*coarse, d)
            matcher(a, b, d)
            return a, b, d['conf_matrix_fine']

        reference = run(fpn0, matcher0)
        for mode in ('M09', 'M10'):
            fpn, matcher = make(mode)
            torch.testing.assert_close(matcher.subpixel_mlp.state_dict(), matcher0.subpixel_mlp.state_dict())
            a, b, scores = run(fpn, matcher)
            torch.testing.assert_close((a, b, scores), reference)
            (b.square().sum() + scores.square().sum()).backward()
            grad = (fpn.affine.predict[-1].weight.grad if mode == 'M09'
                    else matcher.refinement.structure_weight.grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0.)

    def test_self_similarity_suppresses_flat_regions(self):
        d = frame()
        f = torch.ones(1, 4, 32, 32)
        self.assertEqual(self_similarity(f, d['b_ids'], d['i_ids'], 4).abs().sum(), 0.)
