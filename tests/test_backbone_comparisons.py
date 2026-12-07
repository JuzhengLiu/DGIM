import hashlib
import unittest
from unittest.mock import patch

import torch

from src.dgim import DGIM, default_cfg
from src.dgim.backbone import build_backbone
from src.dgim.backbone.experimental import PolyKernelBlock
from src.utils.checkpoint import load_matcher


def head_digest(matcher):
    result = hashlib.sha256()
    for name, tensor in matcher.named_parameters():
        if not name.startswith('backbone.'):
            result.update(name.encode())
            result.update(tensor.detach().numpy().tobytes())
    return result.digest()


class BackboneComparisonTests(unittest.TestCase):
    def test_trainable_pyramids_and_parameters(self):
        for name, expected in [('InceptionNeXt', 9030264), ('PKIv2', 9281400),
                               ('FasterNet', 9677688), ('MambaOut', 9170808)]:
            with self.subTest(backbone=name):
                model = build_backbone(dict(default_cfg, backbone_type=name))
                self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
                result = model(torch.randn(1, 1, 32, 48))
                for key, shape in [('feats_x1', (1, 128, 16, 24)), ('feats_x2', (1, 196, 8, 12)),
                                   ('feats_c', (1, 256, 4, 6))]:
                    self.assertEqual(tuple(result[key].shape), shape)
                result['feats_c'].square().mean().backward()
                for param in model.parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())

    def test_poly_kernel_folding_at_image_boundaries(self):
        block = PolyKernelBlock(8)
        block(torch.randn(2, 8, 12, 15))
        block.eval()
        with torch.no_grad():
            block.scale.fill_(1.0)
            x = torch.randn(2, 8, 12, 15)
            expected = block(x)
            block.switch_to_deploy()
            torch.testing.assert_close(block(x), expected, rtol=1e-4, atol=1e-5)

    def test_normal_checkpoint_loader_recovers_pki_and_fuses_for_scoring(self):
        config = dict(default_cfg, backbone_type='PKIv2', shared_head_seed=66)
        matcher = DGIM(config).eval()
        checkpoint = {'dgim_config': config, 'state_dict': {
            'matcher.' + key: value for key, value in matcher.state_dict().items()}}
        with patch('src.utils.checkpoint.torch.load', return_value=checkpoint):
            loaded = load_matcher('test.ckpt', device='cpu')
        x = torch.randn(1, 1, 32, 48)
        with torch.no_grad():
            torch.testing.assert_close(loaded.backbone(x)['feats_c'], matcher.backbone(x)['feats_c'])
        self.assertIsNotNone(loaded.backbone.blocks[0].fused_spatial)

    def test_depth_diagnostic_changes_only_middle_blocks(self):
        torch.manual_seed(66)
        deep = build_backbone(dict(default_cfg, backbone_type='RepViT'))
        torch.manual_seed(66)
        short = build_backbone(dict(default_cfg, backbone_type='RepViT14'))
        self.assertEqual(len(deep.stage3) + len(deep.stage4), 30)
        self.assertEqual(len(short.stage3) + len(short.stage4), 14)
        original = deep.state_dict()
        for name, tensor in short.state_dict().items():
            self.assertTrue(torch.equal(tensor, original[name]), name)

    def test_common_head_init_does_not_change_sampling_rng(self):
        previous = torch.get_rng_state()
        baseline = DGIM(dict(default_cfg, backbone_type='RepVGG', shared_head_seed=66))
        expected = head_digest(baseline)
        del baseline
        other = DGIM(dict(default_cfg, backbone_type='InceptionNeXt', shared_head_seed=66))
        self.assertEqual(head_digest(other), expected)
        self.assertTrue(torch.equal(torch.get_rng_state(), previous))
