import unittest

import torch

from src.dgim import DGIM, default_cfg
from src.dgim.backbone import build_backbone
from src.dgim.backbone.backbone import REPVGG_NAMES
from src.dgim.backbone.repvgg_edits import CrossScaleChannelGate, UnsignedOrientation, WeakLowPass


class LocalRepVGGTests(unittest.TestCase):
    def test_pyramid_initial_values_and_new_parameter_gradients(self):
        image = torch.linspace(0, 1, 2 * 32 * 40).reshape(2, 1, 32, 40)
        torch.manual_seed(66)
        reference = build_backbone(dict(default_cfg, backbone_type='RepVGG'))
        with torch.no_grad():
            original = reference(image)
        for name in REPVGG_NAMES[1:]:
            with self.subTest(backbone=name):
                torch.manual_seed(66)
                backbone = build_backbone(dict(default_cfg, backbone_type=name))
                output = backbone(image)
                for key in ('feats_x1', 'feats_x2', 'feats_c'):
                    self.assertEqual(output[key].shape, original[key].shape)
                    if name == 'RepVGGAntiAlias' and key == 'feats_c':
                        self.assertFalse(torch.equal(output[key], original[key]))
                    else:
                        self.assertTrue(torch.equal(output[key], original[key]))
                output['feats_c'].square().mean().backward()
                extra = set(dict(backbone.named_parameters())) - set(dict(reference.named_parameters()))
                grads = [dict(backbone.named_parameters())[k].grad for k in extra]
                for g in grads:
                    self.assertIsNotNone(g)
                    self.assertTrue(torch.isfinite(g).all())
                if extra:
                    self.assertTrue(any(g.abs().sum() > 0 for g in grads))

    def test_unsigned_orientation_is_invariant_to_intensity_reversal(self):
        branch = UnsignedOrientation(6)
        with torch.no_grad():
            branch.scale.fill_(1.)
        gray = torch.rand(2, 1, 31, 45)
        expected = branch(gray)
        self.assertEqual(expected.shape, (2, 6, 16, 23))
        self.assertGreater(expected.abs().max().item(), .1)
        torch.testing.assert_close(branch(1 - gray), expected, atol=2e-6, rtol=1e-5)
        self.assertTrue(torch.isfinite(branch(torch.zeros_like(gray))).all())

    def test_cross_scale_statistics_ignore_padded_cells(self):
        gate = CrossScaleChannelGate(12, 16)
        torch.nn.init.normal_(gate.expand.weight)
        valid = torch.tensor([[[True, False], [True, False]]])
        shallow = torch.randn(1, 12, 8, 8)
        middle = torch.rand(1, 16, 4, 4)
        ref = gate(shallow, middle, valid)
        shallow[:, :, :, 4:] = 200
        middle[:, :, :, 2:] = -300
        torch.testing.assert_close(gate(shallow, middle, valid)[:, :, :, :2], ref[:, :, :, :2])
        torch.testing.assert_close(gate.pool(shallow, None), shallow.mean(dim=(2, 3)))

    @torch.no_grad()
    def test_matcher_propagates_each_mask_through_both_image_size_paths(self):
        matcher = DGIM(dict(default_cfg, backbone_type='RepVGGCrossScale')).eval()
        image = torch.rand(1, 1, 64, 64)
        mask0 = torch.ones(1, 8, 8, dtype=torch.bool)
        mask1 = mask0.clone()
        mask1[:, :, -2:] = False
        wide_image = torch.rand(1, 1, 64, 96)
        wide_mask = torch.ones(1, 8, 12, dtype=torch.bool)
        received = []
        def record_mask(module, inputs):
            received.append(inputs[2])
        handle = matcher.backbone.gate.register_forward_pre_hook(record_mask)
        matcher(dict(image0=image, image1=image, mask0=mask0, mask1=mask1))
        matcher(dict(image0=image, image1=wide_image, mask0=mask0, mask1=wide_mask))
        matcher(dict(image0=image, image1=image))
        handle.remove()
        for actual, expected in zip(received[:3], (torch.cat((mask0, mask1)), mask0, wide_mask)):
            torch.testing.assert_close(actual, expected)
        self.assertEqual(len(received), 4)
        self.assertIsNone(received[-1])

    def test_binomial_filter_has_centered_support_and_preserves_constants(self):
        branch = WeakLowPass(2)
        flat = torch.full((1, 2, 9, 9), 4.)
        torch.testing.assert_close(branch(flat), flat, rtol=0, atol=0)
        impulse = torch.zeros_like(flat)
        impulse[0, 1, 4, 4] = 1
        out = branch(impulse)
        self.assertEqual(out[0, 1, 4, 4], .8125)
        self.assertEqual(out[0, 1, 4, 3], .03125)
        self.assertEqual(out[0, 1, 3, 3], .015625)
        self.assertEqual(out[0, 0].abs().sum(), 0)

    def test_learned_context_is_present_after_deploy_conversion(self):
        backbone = build_backbone(dict(default_cfg, backbone_type='RepVGGContext')).eval()
        block = backbone.layer3[-2]
        x = torch.randn(2, 256, 5, 7)
        with torch.no_grad():
            baseline = block(x)
            block.context.scale.fill_(1.25)
            expected = block(x)
            self.assertGreater((expected - baseline).abs().max().item(), .1)
            block.switch_to_deploy()
            torch.testing.assert_close(block(x), expected, atol=1e-5, rtol=1e-4)


if __name__ == '__main__':
    unittest.main()
