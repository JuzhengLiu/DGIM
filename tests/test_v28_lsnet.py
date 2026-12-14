import unittest

import torch

from src.dgim import DGIM, default_cfg, reparameter
from src.dgim.backbone import BACKBONE_NAMES, build_backbone


class LSNetInterventionTests(unittest.TestCase):
    def test_common_weights_and_matching_head_are_identical(self):
        def build(name):
            self.assertEqual(BACKBONE_NAMES[name.lower()], name)
            return DGIM(dict(default_cfg, backbone_type=name, shared_head_seed=66)).eval()

        baseline = build('LSNet').state_dict()
        for name in ('LSNetAntiAlias', 'LSNetCrossScale'):
            with self.subTest(backbone=name):
                matcher = build(name)
                state = matcher.state_dict()
                for key, tensor in baseline.items():
                    self.assertTrue(torch.equal(tensor, state[key]), key)
                build(name).load_state_dict(state, strict=True)
                reparameter(matcher)

    @torch.no_grad()
    def test_weak_filter_only_affects_coarse_branch(self):
        image = torch.rand(2, 1, 32, 48)
        torch.manual_seed(66)
        original = build_backbone(dict(default_cfg, backbone_type='LSNet')).eval()(image)
        torch.manual_seed(66)
        variant = build_backbone(dict(default_cfg, backbone_type='LSNetAntiAlias')).eval()
        impulse = torch.zeros(1, 196, 9, 9)
        impulse[0, 0, 4, 4] = 1
        self.assertEqual(variant.lowpass(impulse)[0, 0, 4, 4], .90625)
        received = []
        variant.down.register_forward_pre_hook(lambda module, args: received.append(args[0]))
        result = variant(image)
        for key in ('feats_x1', 'feats_x2'):
            self.assertTrue(torch.equal(original[key], result[key]))
        torch.testing.assert_close(received[0], variant.lowpass(original['feats_x2']))
        self.assertFalse(torch.equal(original['feats_c'], result['feats_c']))

    def test_gate_is_identity_then_modulates_both_paths_with_masks(self):
        image = torch.rand(2, 1, 32, 48)
        mask = torch.ones(2, 4, 6, dtype=torch.bool)
        mask[1, :, -2:] = False
        matcher = DGIM(dict(default_cfg, backbone_type='LSNetCrossScale', shared_head_seed=66))
        backbone = matcher.backbone
        received, down_inputs = [], []
        backbone.gate.register_forward_pre_hook(lambda module, args: received.append(args[2]))
        backbone.down.register_forward_pre_hook(lambda module, args: down_inputs.append(args[0]))
        torch.manual_seed(66)
        with torch.no_grad():
            original = build_backbone(dict(default_cfg, backbone_type='LSNet'))(image)
        result = matcher._extract(image, mask[:1], mask[1:])
        self.assertTrue(torch.equal(received[0], mask))
        for key in ('feats_x1', 'feats_x2', 'feats_c'):
            self.assertTrue(torch.equal(original[key], result[key]))
        result['feats_c'].square().mean().backward()
        grad = backbone.gate.expand.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)
        with torch.no_grad():
            backbone.gate.expand.bias.fill_(1.)
            changed = matcher._extract(image, mask)
        self.assertTrue(torch.equal(received[-1], mask))
        self.assertFalse(torch.equal(original['feats_x2'], changed['feats_x2']))
        self.assertTrue(torch.equal(down_inputs[-1], changed['feats_x2']))


if __name__ == '__main__':
    unittest.main()
