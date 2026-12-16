"""P20 fine-tuning: geometry-safe ranking, sampling, LR groups, and clean targets."""

import copy
import unittest

import numpy as np
import torch

from src.config.default import get_cfg_defaults
from src.datasets.multi_modality import structural_view
from src.dgim.backbone.coarse_studies import LargeSmallMixer
from src.dgim.utils.coarse_matching import CoarseMatching
from src.losses.coarse_study import _competitors, coarse_study, stratified_windows
from src.optimizers import build_optimizer, build_scheduler


def batch(mode, teacher=True):
    generator = torch.Generator().manual_seed(66)
    source, target = [torch.randn(2, 64, 8, generator=generator, requires_grad=True) for _ in (0, 1)]
    scores = source @ target.transpose(1, 2)
    data = dict(fine_mode=mode, fine_settings=dict(samples=32), fine_strength=float(teacher),
                changed_view=torch.tensor([0, 2]), hw0_c=(8, 8), hw1_c=(8, 8),
                conf_matrix_0_to_1=scores.softmax(2), conf_matrix_1_to_0=scores.softmax(1),
                conf_matrix_gt=torch.eye(64).repeat(2, 1, 1))
    if teacher:
        for view in range(2):
            data[f'teacher_feature{view}'] = torch.eye(64).reshape(64, 8, 8).repeat(2, 1, 1, 1)
            data[f'teacher_mask{view}'] = torch.ones(2, 8, 8, dtype=torch.bool)
    return data, source, target


class CoarseStudyTests(unittest.TestCase):
    def test_mining_respects_union_neighborhood_and_masks(self):
        data, _, _ = batch('M04', False)
        data['conf_matrix_gt'][:, :, 27] = 1
        data['mask1'] = torch.ones(2, 8, 8, dtype=torch.bool)
        data['mask1'][:, 7] = False
        ids, terms, ok, _ = _competitors(data, 0, 16, .3)
        for b in range(2):
            for i, row, mask in zip(ids[b], terms[b], ok[b]):
                self.assertIn(int(row[0]), (int(i), 27))
                for k in row[1:][mask]:
                    self.assertLess(int(k), 56)
                    for gt in (int(i), 27):
                        self.assertGreater(max(abs(gt // 8 - int(k) // 8), abs(gt % 8 - int(k) % 8)), 2)

    def test_teacher_keeps_parent_ranking_and_has_differentiable_support(self):
        for mode in ('M04', 'D15', 'D16'):
            d, a, b = batch(mode, mode != 'M04')
            coarse_study(d, a, b, 1., .3)
            self.assertEqual(d['guide_stats']['conflicts'], 32)
            if mode == 'M04':
                parent = d['study_aux'].detach()
            elif mode == 'D15':
                torch.testing.assert_close(d['study_aux'].detach(), parent, rtol=0, atol=0)
            if mode.startswith('D'):
                self.assertEqual(d['guide_stats']['teacher_support'], 1.)
            loss = d['study_aux'] if mode == 'M04' else d['study_teacher']
            self.assertGreater(loss, 0)
            loss.backward()
            for feat in (a, b):
                self.assertTrue(torch.isfinite(feat.grad).all())
                self.assertGreater(feat.grad.abs().sum(), 0)

    def test_teacher_absent_outside_schedule_and_unsupported_candidates_zero(self):
        for mode in ('D15', 'D16'):
            d, a, b = batch(mode, False)
            coarse_study(d, a, b, 1., .3)
            self.assertNotIn('study_teacher', d)
            self.assertEqual('study_aux' in d, mode == 'D15')
            d, a, b = batch(mode)
            d['teacher_mask1'].fill_(False)
            coarse_study(d, a, b, 1., .3)
            self.assertEqual(d['study_teacher'], 0.)
            d['conf_matrix_gt'].zero_()
            coarse_study(d, a, b, 1., .3)
            self.assertEqual(d['guide_stats']['conflicts'], 0)
            self.assertEqual(d['study_teacher'], 0.)

    def test_stratification_and_without_replacement_redistribution(self):
        f = torch.eye(9).repeat(2, 1, 1)
        r = f.clone()
        f[:, :3] *= 0.4
        r[:, :6] *= 0.1
        b = torch.arange(2).repeat_interleave(9)
        i = torch.arange(9).repeat(2)
        data = {}

        def choose(n, budget):
            return stratified_windows(data, b[:n], i[:n], i[:n], f[b[:n], i[:n], i[:n]],
                                      f, r, .3, budget, torch.Generator().manual_seed(7))

        picked = choose(18, 6)
        self.assertEqual(set((picked // 3).tolist()), set(range(6)))
        torch.testing.assert_close(data['window_inclusion_probability'], torch.full((6,), 1/3))
        torch.testing.assert_close(picked, choose(18, 6))
        sparse = choose(11, 8)
        self.assertEqual(sparse.unique().numel(), 8)
        self.assertEqual((b[sparse] == 1).sum(), 2)
        self.assertEqual(choose(0, 8).numel(), 0)

    def test_full_predicted_graph_is_captured_before_gt_injection(self):
        matcher = CoarseMatching(dict(thr=.3, border_rm=0, train_coarse_percent=.5,
                                      train_pad_num_gt_min=1, dsmax_temperature=.1))
        prob = torch.eye(16)[None]
        for train in (True, False):
            d = dict(fine_mode='D13', hw0_i=(32, 32), hw0_c=(4, 4), hw1_c=(4, 4))
            if train:
                d.update(spv_b_ids=torch.zeros(16, dtype=torch.long),
                         spv_i_ids=torch.arange(16), spv_j_ids=torch.arange(16))
            out = matcher.train(train).get_coarse_match(prob, prob, d)
            self.assertEqual(len(d['full_coarse_ids'][0]), 16)
            self.assertTrue((d['full_coarse_ids'][-1] == 1.).all())
            self.assertEqual(len(out['b_ids']), 8 if train else 16)
            self.assertEqual(out['gt_mask'].sum(), int(train))

    def test_dynamic_groups_scale_survives_warmup_decay_and_resume(self):
        cfg = get_cfg_defaults()
        cfg.DGIM.FINE_STUDY.MODE = 'M11'
        cfg.TRAINER.STAGE = 'finetune'
        cfg.TRAINER.WARMUP_EPOCHS = 1
        cfg.TRAINER.MILESTONES = [2]
        model = LargeSmallMixer(16)
        opt = build_optimizer(model, cfg)
        self.assertEqual(set(opt.param_groups[1]['params']), set(model.weights.parameters()))
        self.assertEqual(set(opt.param_groups[0]['params']), set(model.norm.parameters()))
        sched = build_scheduler(cfg, opt)['scheduler']
        sched.configure_steps_per_epoch(2)
        for step in range(6):
            if step == 3:
                saved = copy.deepcopy((opt.state_dict(), sched.state_dict()))
                opt = build_optimizer(model, cfg)
                sched = build_scheduler(cfg, opt)['scheduler']
                opt.load_state_dict(saved[0])
                sched.load_state_dict(saved[1])
            normal, dynamic = sched.get_last_lr()
            self.assertAlmostEqual(dynamic / normal, .2)
            opt.step()
            sched.step()
        self.assertAlmostEqual(normal, cfg.TRAINER.LR * cfg.TRAINER.MSLR_GAMMA)

    def test_gray_perturbations_preserve_grid_and_padding(self):
        image = torch.linspace(0, 1, 64).reshape(1, 8, 8)
        mask = torch.ones(8, 8, dtype=torch.bool)
        mask[-1] = False
        for kind in (1, 2):
            aug = structural_view(image, mask, kind, np.random.default_rng(66))
            self.assertEqual(aug.shape, image.shape)
            self.assertTrue((aug[:, -1] == 0).all())
            self.assertTrue((aug >= 0).all() & (aug <= 1).all())
            self.assertGreater((aug[:, :-1] - image[:, :-1]).abs().sum(), 0)
            torch.testing.assert_close(aug, structural_view(image, mask, kind, np.random.default_rng(66)))


if __name__ == '__main__':
    unittest.main()
