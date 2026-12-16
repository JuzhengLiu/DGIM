"""Post-hoc diagnostics must never alter the matcher's decisions."""

import unittest

import numpy as np
import torch

from src.dgim.utils.fine_diagnostics import FINE_COUNTS, fine_diagnostics
from src.dgim.utils.fine_matching import FineMatching


def matcher(mode):
    return FineMatching(dict(fine_window_size=5, backbone=dict(block_dims=[4, 6, 8]),
                             fine=dict(dsmax_temperature=.1, thr=.1), fine_study={'mode': mode})).eval()


def pair(n):
    return dict(hw0_i=(64, 64), hw0_f=(32, 32), hw0_c=(8, 8), hw1_c=(8, 8),
                b_ids=torch.zeros(n, dtype=torch.long), i_ids=torch.full((n,), 27),
                j_ids=torch.full((n,), 27), count_fine_windows=True)


class FineDiagnosticTests(unittest.TestCase):
    def test_old_modes_no_trace_and_empty_v31(self):
        for mode in ('', 'M06'):
            data = pair(0)
            data.update(mkpts0_c=torch.empty(0, 2), mkpts1_c=torch.empty(0, 2))
            f = torch.empty(0, 25, 4)
            matcher(mode)(f, f, data)
            expected = dict.fromkeys(FINE_COUNTS, 0) if mode else {}
            self.assertEqual(fine_diagnostics(data, np.eye(3)), expected)

    def test_counts_before_and_after_offset_with_rejections(self):
        data = pair(6)
        data['j_ids'][0] = 30  # 24 px from the source, larger than any 5x5 overlap
        win = torch.arange(6)
        i, j = torch.full((6,), 12), torch.full((6,), 12)
        i[1], j[1] = 10, 13             # 6 px at the discrete peak
        conf = torch.zeros(6, 25, 25)
        conf[win, i, j] = torch.tensor([.3, .2, .4, .25, .2, .08])
        src = torch.full((6, 2), 24.)
        dst = src.clone()
        dst[:, 0] += torch.tensor([24., 4., 6., 1., 9., 3.])
        data.update(conf_matrix_fine=conf, fine_trace=dict(
            win=win, i=i, j=j, src=src, dst=dst, threshold=.1,
            kept=torch.tensor([True, True, True, False, False, True])))
        diag = fine_diagnostics(data, np.eye(3))
        self.assertEqual(tuple(diag.keys()), FINE_COUNTS)
        self.assertEqual(list(diag.values()), [1, 2, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0])

    def test_m03_counts_real_alternatives_and_keeps_predictions(self):
        data = pair(1)
        model = matcher('M03')
        conf = torch.zeros(1, 25, 25)
        conf[0, 10, 14], conf[0, 12, 12] = .3, .2
        x = torch.zeros(1, 25, 4)
        data['conf_matrix_fine'] = conf
        out = model.get_fine_match(conf, x, x, data)
        diag = fine_diagnostics(data, np.eye(3))
        self.assertEqual(diag['top3_recoverable'], 1)
        self.assertEqual(diag['top3_fixed'], 0)
        self.assertEqual(diag['solvable_wrong'], 1)
        no_trace = pair(1)
        no_trace['count_fine_windows'] = False
        expected = model.get_fine_match(conf, x, x, no_trace)
        torch.testing.assert_close(out, expected)
        self.assertNotIn('fine_trace', no_trace)

    def test_affine_target_lattice_changes_empty_window_count(self):
        data = pair(1)
        data['j_ids'][0] = 29           # 16 px apart, nearest discrete gap 8 px
        coords = torch.arange(25)
        target = torch.stack((coords % 5, coords // 5), 1) + torch.tensor([18., 10.])
        data.update(warped_grid1=target[None], conf_matrix_fine=torch.ones(1, 25, 25),
                    fine_trace=dict(win=torch.tensor([0]), i=torch.tensor([14]), j=torch.tensor([10]),
                                    src=torch.tensor([[28., 24.]]), dst=torch.tensor([[36., 24.]]),
                                    threshold=.1, kept=torch.tensor([True])))
        self.assertEqual(fine_diagnostics(data, np.eye(3))['empty_windows'], 1)
        data['warped_grid1'] = target[None] - torch.tensor([2., 0.])
        self.assertEqual(fine_diagnostics(data, np.eye(3))['empty_windows'], 0)
