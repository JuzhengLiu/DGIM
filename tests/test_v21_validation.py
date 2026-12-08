import unittest

import numpy as np
import torch

from tools.score_repvgg_ablation import matching_diagnostics, pair_metrics
from tools.v21_validation import STRESS, fingerprint, paired_changes, summarize_selection, verify_protocol


class SelectionTests(unittest.TestCase):
    def test_protocol_binds_view_transform_and_pairs(self):
        keys = ['one/a.png', 'two/b.png']
        manifest = {'pairs':keys, 'sha256':fingerprint(keys), 'stress':dict(STRESS)}
        manifest['protocol_sha256'] = verify_protocol(manifest)
        self.assertEqual(verify_protocol(manifest), manifest['protocol_sha256'])
        for changes in ({'pairs':keys[::-1]}, {'stress':dict(STRESS, view=0)},
                        {'protocol_sha256':'changed'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify_protocol({**manifest, **changes})

    def test_macro_and_paired_transitions(self):
        def result(total, correct):
            return dict(matches=total, correct_5px=correct, correct_1px=correct,
                        rmse_px=2.0, coarse_gt=10, coarse_hits=5)
        a = {'one/a':result(30,20), 'two/b':result(25,0), 'two/c':result(5,0)}
        b = {'one/a':result(30,19), 'two/b':result(25,20), 'two/c':result(5,1)}
        score = summarize_selection(a)
        self.assertEqual((score['pairs'],score['successes'],score['sr']), (3,1,0.5))
        self.assertAlmostEqual(score['pair_average']['sr'], 1/3)
        swaps = paired_changes(a,b)
        self.assertEqual([swaps[k] for k in ('gained','lost','both_failed','wrong_with_enough','fewer_than20')],
                         [1,1,1,1,1])
        self.assertEqual(swaps['by_reference']['one']['gained'], 1)

    def test_coarse_direction_union_and_masked_border(self):
        # Translation by one coarse cell. The target mask excludes the right column.
        forward = torch.zeros(1,6,6)
        reverse = torch.zeros_like(forward)
        forward[0,0,1] = forward[0,0,2] = 0.6
        reverse[0,3,4] = 0.3
        batch = dict(hw0_c=(2,3), hw1_c=(2,3), hw0_i=(16,24), conf_matrix_0_to_1=forward,
                     conf_matrix_1_to_0=reverse, i_ids=torch.tensor([0]), j_ids=torch.tensor([1]),
                     mask0=torch.ones((1,2,3),dtype=torch.bool),
                     mask1=torch.tensor([[[True,True,False],[True,True,False]]]), retained_windows=1)
        # Exclude a false top-one tie at zero in the other direction.
        reverse[0,1,1] = 0.8
        forward[0,3,1] = 0.9
        transform = np.array([[1,0,8],[0,1,0],[0,0,1]], dtype=float)
        self.assertEqual(matching_diagnostics(batch, transform, 0.3),
                         dict(coarse_gt=2, coarse_top1_truth=2, coarse_above_truth=1,
                              coarse_hits=1, fine_windows=1, retained_windows=1))

    def test_correctness_and_success_threshold_remain_inclusive(self):
        points = np.zeros((20,2))
        pred = points + np.array([3,4])
        stats = {}
        pre, ncm, ok, rmse = pair_metrics(points,pred,np.ones(20),np.eye(3),stats)
        self.assertEqual((pre,ncm,ok,rmse), (1.0,20,1,5.0))
        self.assertEqual(stats['correct_1px'],0)
