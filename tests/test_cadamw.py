"""Focused checks for the GeoAlign cautious update and Lightning-style stepping."""

import copy
import unittest

import torch

from src.config.default import get_cfg_defaults
from src.optimizers import CAdamW, build_optimizer


class CAdamWTests(unittest.TestCase):
    def test_normalization_and_decoupled_decay(self):
        param = torch.nn.Parameter(torch.ones(2))
        optimizer = CAdamW([param], lr=0.1, betas=(0.5, 0.5), eps=0, weight_decay=0.1)
        # All active, one of two active, then both inactive. Decay applies to both.
        gradients = ([1, -1], [-0.25, -1], [-0.05, 0.1])
        expected = ([0.89, 1.09], [0.8811, 1.2791], [0.872289, 1.266309])
        for grad, values in zip(gradients, expected):
            param.grad = param.new_tensor(grad)
            optimizer.step()
            torch.testing.assert_close(param, param.new_tensor(values))

    def test_checkpoint_and_closure(self):
        model = torch.nn.Linear(2, 1, bias=False)
        config = get_cfg_defaults()
        default_optimizer = build_optimizer(model, config)
        self.assertIsInstance(default_optimizer, torch.optim.AdamW)
        self.assertEqual(default_optimizer.param_groups[0]["weight_decay"], 0.1)
        config.TRAINER.OPTIMIZER = "cadamw"
        optimizer = build_optimizer(model, config)
        self.assertIsInstance(optimizer, CAdamW)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], config.TRAINER.CADAMW_DECAY)

        def update(layer, opt):
            def closure():
                opt.zero_grad()
                loss = layer.weight.square().sum()
                loss.backward()
                return loss
            return opt.step(closure)

        loss = update(model, optimizer)
        self.assertIsNotNone(loss.grad_fn)
        restored_model = copy.deepcopy(model)
        restored_opt = build_optimizer(restored_model, config)
        restored_opt.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        update(model, optimizer)
        update(restored_model, restored_opt)
        torch.testing.assert_close(model.weight, restored_model.weight, rtol=0, atol=0)
        self.assertEqual(restored_opt.state[restored_model.weight]["step"], 2)
