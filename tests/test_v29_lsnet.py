"""Regression tests for weak anti-aliasing with the R2 and R4 branches."""

import unittest

import torch

from src.dgim import DGIM, default_cfg, reparameter
from src.dgim.backbone import BACKBONE_NAMES
from src.dgim.backbone.repvgg_edits import DepthwiseContext


def build(name='LSNetAAContextGate'):
    return DGIM(dict(default_cfg, backbone_type=name, shared_head_seed=66))


class CombinedLSNetTests(unittest.TestCase):
    @torch.no_grad()
    def test_initial_features_and_all_common_weights_match_weak_antialias(self):
        self.assertEqual(BACKBONE_NAMES['lsnetaacontextgate'], 'LSNetAAContextGate')
        reference = build('LSNetAntiAlias').eval()
        model = build().eval()
        state = model.state_dict()
        for key, tensor in reference.state_dict().items():
            self.assertTrue(torch.equal(tensor, state[key]), key)
        context = model.backbone.blocks[-2].mix.context
        self.assertEqual([m for m in model.modules() if isinstance(m, DepthwiseContext)], [context])
        self.assertEqual(context.filter.weight.shape, (384, 1, 7, 7))
        self.assertEqual(context.filter.groups, 384)
        self.assertEqual(model.backbone.lowpass.blend, 0.125)
        image = torch.rand(2, 1, 32, 48)
        expected = reference.backbone(image)
        actual = model.backbone(image)
        for key in ('feats_x1', 'feats_x2', 'feats_c'):
            self.assertTrue(torch.equal(actual[key], expected[key]))

    def test_checkpointed_gradients_and_masked_gate(self):
        model = build().train()
        backbone = model.backbone
        context = backbone.blocks[-2].mix.context
        image = torch.linspace(0, 1, 2 * 32 * 48).reshape(2, 1, 32, 48)
        mask = torch.ones(2, 4, 6, dtype=torch.bool)
        mask[1, :, -2:] = False
        masks, down_inputs = [], []
        backbone.gate.register_forward_pre_hook(lambda m, args: masks.append(args[2]))
        backbone.down.register_forward_pre_hook(lambda m, args: down_inputs.append(args[0]))
        result = model._extract(image, mask[:1], mask[1:])
        self.assertTrue(torch.equal(masks[0], mask))
        result['feats_c'][:, :, 1, 1].sum().backward()
        for parameter in (backbone.gate.expand.bias, context.scale):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)
        with torch.no_grad():
            context.scale.fill_(0.5)
            backbone.gate.expand.bias.fill_(0.5)
        changed = model._extract(image, mask)
        self.assertFalse(torch.equal(result['feats_x2'], changed['feats_x2']))
        torch.testing.assert_close(down_inputs[-1], backbone.lowpass(changed['feats_x2']))
        changed['feats_c'][:, :, 1, 1].sum().backward()
        self.assertGreater(context.filter.weight.grad.abs().sum().item(), 0.)

    @torch.no_grad()
    def test_trained_context_survives_strict_reload_and_deploy(self):
        model = build().eval()
        image = torch.rand(2, 1, 32, 48)
        model.backbone.gate.expand.bias.fill_(0.5)
        before = model.backbone(image)
        model.backbone.blocks[-2].mix.context.scale.fill_(1.)
        after = model.backbone(image)
        self.assertFalse(torch.equal(before['feats_c'], after['feats_c']))
        self.assertTrue(torch.equal(before['feats_x2'], after['feats_x2']))
        loaded = build().eval()
        loaded.load_state_dict(model.state_dict(), strict=True)
        deployed = reparameter(loaded).backbone(image)
        for key in ('feats_x1', 'feats_x2', 'feats_c'):
            torch.testing.assert_close(deployed[key], after[key])


if __name__ == '__main__':
    unittest.main()
