"""Check the gradient boundary of the paired fine-matching experiments."""

from types import SimpleNamespace
import unittest

import torch

from src.config.default import get_cfg_defaults
from src.dgim.utils.fine_matching import FineMatching
from src.losses.dgim_loss import DGIMLoss


def one_window(no_grad_match):
    fine = dict(dsmax_temperature=0.1, thr=0.1)
    if no_grad_match is not None:
        fine["no_grad_match"] = no_grad_match
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(66)
        matcher = FineMatching(dict(fine=fine, fine_window_size=5, backbone=dict(block_dims=[4])))
    features = torch.zeros(1, 25, 4)
    features[0, 12, 0] = 1.5
    left, right = features.clone().requires_grad_(), features.clone().requires_grad_()
    data = dict(
        hw0_i=(64, 64), hw0_c=(8, 8), hw1_c=(8, 8), hw0_f=(32, 32),
        b_ids=torch.tensor([0]), i_ids=torch.tensor([27]), j_ids=torch.tensor([27]),
        T_0to1=torch.eye(3)[None], conf_matrix_f_gt=torch.eye(25)[None],
        conf_matrix_gt=torch.ones(1, 1, 1),
        conf_matrix_0_to_1=torch.full((1, 1, 1), 0.3, requires_grad=True),
        conf_matrix_1_to_0=torch.full((1, 1, 1), 0.3, requires_grad=True),
    )
    data["T_0to1"][0, 0, 2] = 2
    matcher(left, right, data)
    loss_config = {k.lower(): v for k, v in get_cfg_defaults().DGIM.LOSS.items()}
    DGIMLoss({"dgim": {"loss": loss_config}})(data)
    return matcher, data, left, right


class FineMatchGradients(unittest.TestCase):
    def test_only_subpixel_gradients_change(self):
        normal = one_window(False)
        detached = one_window(True)
        torch.testing.assert_close(normal[0].state_dict(), detached[0].state_dict())
        for key in ("mkpts0_f_train", "mkpts1_f_train", "loss_sub", "loss_f", "loss_c", "loss"):
            torch.testing.assert_close(normal[1][key], detached[1][key])
        for enabled, (matcher, data, left, right) in ((True, normal), (False, detached)):
            self.assertEqual(data["m_bids"].numel(), 1)
            self.assertGreater(data["loss_sub"].item(), 0)
            for key in ("mkpts0_f_train", "mkpts1_f_train", "loss_sub"):
                self.assertEqual(data[key].requires_grad, enabled)
            self.assertTrue(data["loss_f"].requires_grad)
            self.assertTrue(data["loss_c"].requires_grad)
            before = [p.detach().clone() for p in matcher.parameters()]
            data["loss"].backward()
            for feat in (left, right):
                self.assertGreater(feat.grad.abs().sum().item(), 0)
            torch.optim.AdamW(matcher.parameters(), lr=1e-3).step()
            for old, param in zip(before, matcher.parameters()):
                self.assertEqual(param.grad is not None, enabled)
                self.assertEqual(not torch.equal(old, param), enabled)

    def test_old_configs_train_offsets_and_respect_outer_no_grad(self):
        self.assertFalse(get_cfg_defaults().DGIM.FINE.NO_GRAD_MATCH)
        self.assertTrue(one_window(None)[1]["loss_sub"].requires_grad)
        with torch.no_grad():
            self.assertFalse(one_window(False)[1]["loss_sub"].requires_grad)


class FineMatchResume(unittest.TestCase):
    def test_legacy_resume_defaults_to_normal_and_rejects_mode_change(self):
        from src.lightning.lightning_dgim import PL_DGIM, config_to_dict

        cfg = get_cfg_defaults()
        trainer = SimpleNamespace(training_config=config_to_dict(cfg))
        saved = config_to_dict(cfg)
        del saved["DGIM"]["FINE"]["NO_GRAD_MATCH"]
        checkpoint = {"training_config": saved, "training_runtime": {}}
        PL_DGIM.on_load_checkpoint(trainer, checkpoint)
        self.assertNotIn("NO_GRAD_MATCH", saved["DGIM"]["FINE"])
        trainer.training_config["DGIM"]["FINE"]["NO_GRAD_MATCH"] = True
        with self.assertRaisesRegex(ValueError, "same DGIM"):
            PL_DGIM.on_load_checkpoint(trainer, checkpoint)
        saved["DGIM"]["FINE"]["NO_GRAD_MATCH"] = True
        PL_DGIM.on_load_checkpoint(trainer, checkpoint)
