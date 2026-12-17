"""Independent D13 initialization, gate objectives and paired ablations."""

import unittest

import torch

from src.config.fine_study import D13_STUDIES, fine_teacher_strength
from src.config.paths import load_paths
from src.dgim.utils.fine_geometry import FineGeometry
from src.losses.d13_decision import decision_loss
from tools.run_v22 import load_settings
from tools.run_v30 import REPO
from tools.run_v31 import P20Queue


class DecisionTests(unittest.TestCase):
    def test_true_peak_retention_is_conditional_and_excludes_gt_padding(self):
        p = torch.tensor([.2, .2, .2, .05, .2], requires_grad=True)
        delta = torch.tensor([-1., -1., -1., .2, 0.], requires_grad=True)
        pair = torch.tensor([0, 0, 0, 1, 1])
        good = torch.tensor([True, False, True, True, True])
        valid = torch.tensor([True, True, False, True, True])
        loss, _ = decision_loss('N06', p, delta, valid, good, pair, 2, .1)
        loss.backward()
        self.assertLess(delta.grad[0], 0)
        self.assertEqual(delta.grad[1:].tolist(), [0.] * 4)
        self.assertIsNone(p.grad)

    def test_pairwise_ranking_uses_only_same_pair_same_band_conflicts(self):
        p = torch.tensor([.13, .23, .21, .55, .13], requires_grad=True)
        delta = torch.zeros_like(p, requires_grad=True)
        pair = torch.tensor([0, 0, 1, 0, 0])
        good = torch.tensor([True, False, False, True, True])
        valid = torch.tensor([True, True, True, True, False])
        loss, stats = decision_loss('N07', p, delta, valid, good, pair, 2, .1)
        loss.backward()
        self.assertEqual(stats['gate_conflicts'].item(), .5)
        self.assertLess(delta.grad[0], 0)
        self.assertGreater(delta.grad[1], 0)
        self.assertEqual(delta.grad[2:].tolist(), [0.] * 3)
        self.assertIsNone(p.grad)

    def test_empty_gate_losses(self):
        for mode in ('N06', 'N07'):
            p = torch.empty(0, requires_grad=True)
            loss, _ = decision_loss(mode, p, p, p.bool(), p.bool(), p.long(), 4, .1)
            self.assertEqual(loss.item(), 0.)
            loss.backward()

    def test_shared_initial_state_and_support_settings(self):
        q = P20Queue.__new__(P20Queue)
        q.settings = load_settings(load_paths(), REPO / 'configs/v32_full.yml')
        plan = [a for gpu in ('gpu0', 'gpu1') for group in q.settings[gpu] for a in group]
        self.assertCountEqual(plan, D13_STUDIES)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(66)
            control = FineGeometry({'mode': 'D13'}).state_dict()
            for n in plan:
                arm = q.settings['arms'][n]
                self.assertEqual(arm['parent_epoch'], 20)
                stage = q.stage_config({'name': n}, 'finetune', 8)
                config = stage['DGIM']['FINE_STUDY']
                trainer = stage['TRAINER']
                self.assertEqual((trainer['SEED'], trainer['BATCH_SIZE'], trainer['OPTIMIZER'],
                                  trainer['SAVE_EVERY_N_EPOCHS']), (66, 4, 'adamw', 1))
                self.assertFalse(stage['DGIM']['FINE']['NO_GRAD_MATCH'])
                self.assertEqual([fine_teacher_strength(config, e) for e in range(8)], [.5,1,1,1,1,.5,0,0])
                model = FineGeometry({k.lower(): v for k,v in config.items()})
                for k, v in control.items():
                    torch.testing.assert_close(model.state_dict()[k], v, rtol=0, atol=0)
                self.assertTrue(model.local)
                self.assertEqual(model.count, {'S03': 6, 'S04': 16}.get(n, 10))
                self.assertEqual(config['TEACHER_SCALE'], {'S05': 1., 'S06': 4.}.get(n, 2.))
                self.assertEqual(model.negative_limit, {'S07': 1.6, 'S08': 3.2}.get(n, 2.4))


if __name__ == '__main__':
    unittest.main()
