import copy
import unittest

import torch

from src.dgim import default_cfg
from src.dgim.backbone import build_backbone
from src.dgim.backbone.coarse_studies import (
    LSBlock, STUDY_STAGES, checkpoint_block, local_aggregate_reference,
)


class V21BackboneTests(unittest.TestCase):
    def test_study_pyramids_from_factory_are_capacity_matched_and_differentiable(self):
        baseline = 10_781_112
        expected = {'InceptionWide': 10_802_040, 'InceptionShort': 10_800_504,
                    'InceptionSquare': 10_886_520, 'InceptionLocalTail': 10_801_656,
                    'InceptionScale': 10_802_040, 'StripNet': 10_775_544,
                    'MogaNet': 10_758_656, 'LSNet': 10_853_176}
        self.assertEqual(set(STUDY_STAGES), set(expected))
        for name, target in expected.items():
            with self.subTest(name=name):
                backbone = build_backbone(dict(default_cfg, backbone_type=name))
                size = sum(p.numel() for p in backbone.parameters())
                self.assertEqual(target, size)
                self.assertLess(abs(size / baseline - 1), .05, (name, size))
                features = backbone(torch.randn(2, 1, 32, 48))
                for key, shape in [('feats_x1', (2, 128, 16, 24)),
                                   ('feats_x2', (2, 196, 8, 12)), ('feats_c', (2, 256, 4, 6))]:
                    self.assertEqual(features[key].shape, shape)
                features['feats_c'].square().mean().backward()
                for key, parameter in backbone.named_parameters():
                    self.assertIsNotNone(parameter.grad, key)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), key)

    def test_inception_ablation_fields_and_common_initialization(self):
        def build(name):
            torch.manual_seed(66)
            return build_backbone(dict(default_cfg, backbone_type=name))
        wide = build('InceptionWide')
        for variant in ('InceptionShort', 'InceptionSquare', 'InceptionLocalTail', 'InceptionScale'):
            other = build(variant)
            for i, (old, new) in enumerate(zip(wide.blocks, other.blocks)):
                expected = {'InceptionShort': (3, 3), 'InceptionSquare': (11, 11),
                            'InceptionLocalTail': (3, 3) if i >= 6 else (1, 11),
                            'InceptionScale': (1, 11)}[variant]
                self.assertEqual(new.horizontal.kernel_size, expected)
                self.assertEqual(new.vertical.kernel_size, expected[::-1])
                self.assertTrue(torch.equal(old.mlp[0].weight, new.mlp[0].weight))
                self.assertTrue(torch.equal(old.square.weight, new.square.weight))
                self.assertTrue(torch.all(new.scale == (1e-4 if variant == 'InceptionScale' else 1e-6)))

    def test_checkpoint_preserves_gradients_and_batchnorm_running_statistics(self):
        block = LSBlock(16, True)
        original = copy.deepcopy(block)
        x = torch.randn(2, 16, 5, 7, requires_grad=True)
        x2 = x.detach().clone().requires_grad_()
        upstream = torch.randn_like(x)
        a, b = original(x), checkpoint_block(block, x2)
        torch.testing.assert_close(a, b)
        a.backward(upstream)
        b.backward(upstream)
        torch.testing.assert_close(x.grad, x2.grad)
        for p, q in zip(original.parameters(), block.parameters()):
            torch.testing.assert_close(p.grad, q.grad)
        for p, q in zip(original.buffers(), block.buffers()):
            torch.testing.assert_close(p, q)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required for the LSNet Triton kernel')
    def test_cuda_dynamic_kernel_forward_and_both_gradients_at_borders(self):
        from src.dgim.backbone.local_aggregate import local_aggregate
        for dtype in (torch.float32, torch.float16):
            x = torch.randn(2, 32, 7, 11, device='cuda', dtype=dtype, requires_grad=True)
            w = torch.randn(2, 4, 9, 7, 11, device='cuda', dtype=dtype, requires_grad=True)
            upstream = torch.randn_like(x)
            reference_x = x.detach().float().requires_grad_()
            reference_w = w.detach().float().requires_grad_()
            expected = local_aggregate_reference(reference_x, reference_w)
            actual = local_aggregate(x, w)
            expected.backward(upstream.float())
            actual.backward(upstream)
            tol = 0.001 if dtype == torch.float16 else 2e-5
            for result, ref in [(actual, expected), (x.grad, reference_x.grad), (w.grad, reference_w.grad)]:
                torch.testing.assert_close(result, ref.to(dtype), rtol=tol, atol=tol)


if __name__ == '__main__':
    unittest.main()
