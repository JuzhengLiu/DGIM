"""LSNet fine study, including the hooks used by the training-only losses."""

import unittest

import torch

from src.dgim.dgim_module.fine_preprocess import FinePreprocess
from src.dgim.utils.fine_matching import FineMatching


def config(mode):
    return dict(fine_window_size=5, backbone=dict(block_dims=[4, 6, 8]),
                fine=dict(dsmax_temperature=0.1, thr=0.1),
                fine_study=dict(mode=mode, quality_limit=0.5, norm_min=0.8,
                                norm_max=1.2, norm_alpha=0.25, fusion_limit=0.15))


def sample():
    batch = dict(hw0_i=(64, 64), hw0_c=(8, 8), hw1_c=(8, 8), hw0_f=(32, 32),
                 b_ids=torch.zeros(4, dtype=torch.long), i_ids=torch.full((4,), 27),
                 j_ids=torch.tensor([27, 29, 27, 27]), gt_mask=torch.tensor([False] * 3 + [True]),
                 conf_matrix_0_to_1=torch.full((1, 64, 64), 0.4),
                 conf_matrix_1_to_0=torch.full((1, 64, 64), 0.6),
                 T_0to1=torch.eye(3)[None], count_fine_windows=True)
    c = torch.zeros(4, 25, 25)
    c[:, 12, 12] = torch.tensor([0.09, 0.11, 0.21, 0.80])
    return batch, c.requires_grad_(), torch.ones(4, 25, 4, requires_grad=True)


class FineVariants(unittest.TestCase):
    def test_hard_peaks_keep_autograd_and_window_ids(self):
        for mode in ('L2', 'L6'):
            d, c, f = sample()
            out = FineMatching(config(mode)).get_fine_match(c, f, f, d)
            self.assertEqual(d['fine_window_ids'].tolist(), [1, 2, 3])
            torch.testing.assert_close(d['fine_peak_scores'], out['mconf_f'])
            d['fine_peak_scores'].sum().backward()
            self.assertEqual(c.grad[:, 12, 12].tolist(), [0., 1., 1., 1.])

    def test_reliability_preserves_initial_predictions_and_ignores_gt_injection(self):
        d, c, f = sample()
        model = FineMatching(config('L3'))
        self.assertEqual(sum(p.numel() for p in model.quality_head.parameters()), 833)
        out = model.get_fine_match(c, f, f, d)
        torch.testing.assert_close(out['mconf_f'], c[1:, 12, 12])
        self.assertEqual(d['retained_windows'], 3)
        self.assertEqual(d['guide_stats']['quality_good'], 2)
        self.assertEqual(d['guide_stats']['quality_bad'], 1)
        self.assertEqual(d['guide_stats']['quality_changed_fraction'], 0)
        (d['quality_loss'] + out['mkpts0_f_train'].sum()).backward()
        for head in (model.quality_head, model.subpixel_mlp):
            self.assertIsNotNone(head[-1].weight.grad)
            self.assertTrue(torch.isfinite(head[-1].weight.grad).all())
        # Inference can both rescue a rejected peak and discard a weak winner.
        del d['T_0to1'], d['gt_mask']
        model.eval()
        for sign, n in ((1., 4), (-1., 2)):
            with torch.no_grad():
                model.quality_head[-1].bias.fill_(4. * sign)
                out = model.get_fine_match(c, f, f, d)
            self.assertEqual(len(out['mconf_f']), n)
            self.assertEqual(d['retained_windows'], n)

    def test_reliability_handles_no_predictions_and_gt_only(self):
        for empty in (False, True):
            d, c, f = sample()
            d['gt_mask'].fill_(True)
            model = FineMatching(config('L3'))
            model.get_fine_match(torch.zeros_like(c) if empty else c, f, f, d)
            self.assertEqual(d['quality_loss'].item(), 0.)
            d['quality_loss'].backward()
            self.assertTrue(all(p.grad is not None for p in model.quality_head.parameters()))

    def test_norm_shrinkage_ignores_padding_and_preserves_regressor_inputs(self):
        model = FineMatching(config('L4'))
        features = torch.tensor([[[1.], [4.], [8.], [0.]], [[0.]] * 4])
        result = model._calibrate_norm(features)
        torch.testing.assert_close(result[0, :, 0], torch.tensor([1.2, 4., 7., 0.]))
        torch.testing.assert_close(result[1], features[1])
        d, _, _ = sample()
        f = torch.zeros(4, 25, 4)
        f[:, :, 1] = 1.
        f[:, 12, 0] = 2.
        captured = []
        model.subpixel_mlp.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
        model(f, f, d)
        torch.testing.assert_close(captured[0], torch.cat([f[:, 12], f[:, 12]], 1))

    def test_zero_gate_preserves_common_weights_and_initial_fusion(self):
        def make(mode):
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(66)
                return FinePreprocess(config(mode)), FineMatching(config(mode))

        reference, original = make('')
        fusion, matcher = make('L5')
        torch.testing.assert_close(original.state_dict(), matcher.state_dict())
        inputs = [torch.randn(2, c, n, n) for c, n in ((8, 4), (6, 8), (4, 16))]
        actual = fusion.inter_fpn(*inputs, stride=4)
        torch.testing.assert_close(actual, reference.inter_fpn(*inputs, stride=4))
        actual.square().mean().backward()
        self.assertGreater(fusion.fusion_gate.weight.grad.abs().sum().item(), 0.)

    def test_relation_and_triplet_maps_are_differentiable_before_unfold(self):
        for mode in ('L7', 'L8'):
            fpn = FinePreprocess(config(mode))
            d, _, _ = sample()
            d.update(hw1_i=d['hw0_i'], feats_x1=torch.randn(2, 4, 32, 32),
                     feats_x2=torch.randn(2, 6, 16, 16))
            a, b = fpn(torch.randn(1, 64, 8), torch.randn(1, 64, 8), d)
            for side, windows in enumerate((a, b)):
                dense = d[f'fine_map{side}']
                self.assertTrue(dense.requires_grad)
                self.assertEqual(tuple(dense.shape), (1, 4, 32, 32))
                torch.testing.assert_close(windows[0, 12], dense[0, :, 12, 12])
