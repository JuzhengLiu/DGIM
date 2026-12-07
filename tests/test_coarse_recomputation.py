from copy import deepcopy
import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

from src.dgim.dgim_module.transformer import LocalFeatureTransformer


def small_transformer():
    return LocalFeatureTransformer({
        'mp': False, 'half': False,
        'coarse': {'d_model': 16, 'nhead': 2, 'agg_size': 4, 'no_flash': False,
                   'rope': True, 'npe': [512] * 4, 'layer_names': ['self', 'cross']},
    })


class CoarseRecomputationTests(unittest.TestCase):
    def test_training_outputs_and_gradients_match_with_padded_pairs(self):
        torch.manual_seed(66)
        original = small_transformer().train()
        recomputed = deepcopy(original)
        recomputed.checkpoint_layers = True
        views = [torch.randn(2, 16, 8, 12) for _ in range(2)]
        mask = torch.ones(2, 8, 12, dtype=torch.bool)
        mask[1, :, 8:] = False

        def run(model):
            inputs = [v.detach().requires_grad_() for v in views]
            outputs = model(*inputs, mask, mask)
            loss = outputs[0].square().mean() + outputs[1].sin().mean()
            return outputs, torch.autograd.grad(loss, [*inputs, *model.parameters()])

        with patch('src.dgim.dgim_module.transformer.checkpoint', wraps=checkpoint) as replay:
            expected, expected_grads = run(original)
            replay.assert_not_called()
            actual, actual_grads = run(recomputed)
            self.assertEqual(replay.call_count, 4)
            self.assertTrue(all(c.kwargs['use_reentrant'] is False for c in replay.call_args_list))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_grads, expected_grads)
        self.assertEqual(original.state_dict().keys(), recomputed.state_dict().keys())

    def test_inference_and_no_grad_skip_recomputation(self):
        model = small_transformer()
        model.checkpoint_layers = True
        x = torch.randn(1, 16, 8, 8)
        with patch('src.dgim.dgim_module.transformer.checkpoint') as replay:
            model.eval()(x, x)
            with torch.no_grad():
                model.train()(x, x)
            replay.assert_not_called()
