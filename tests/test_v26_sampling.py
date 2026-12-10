import unittest

import torch

from src.dgim.utils.coarse_matching import CoarseMatching
from src.utils.reproducibility import pair_order_digest


class PairedWindowTests(unittest.TestCase):
    def test_prediction_subsampling_does_not_shift_the_ground_truth_draw(self):
        model = CoarseMatching(dict(thr=.5, border_rm=0, train_coarse_percent=1.,
                                    train_pad_num_gt_min=8, dsmax_temperature=.1))
        cells = torch.arange(16)
        data = dict(hw0_i=(32,32), hw1_i=(32,32), hw0_c=(4,4), hw1_c=(4,4),
                    spv_b_ids=torch.zeros_like(cells), spv_i_ids=cells, spv_j_ids=cells)

        def draw(n, seed):
            conf = torch.zeros(1, 16, 16)
            conf[0, cells[:n], cells[:n]] = .99
            out = model.get_coarse_match(conf, conf, dict(data, window_sampling_seed=seed))
            return out['i_ids'][out['gt_mask']]

        before = torch.get_rng_state()
        self.assertTrue(torch.equal(draw(8, 66), draw(16, 66)))
        self.assertFalse(torch.equal(draw(16, 66), draw(16, 67)))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_order_digest_includes_last_partial_batch_and_sequence(self):
        indices = torch.tensor([4, 2, 5, 1, 3])
        self.assertEqual(pair_order_digest(indices), pair_order_digest(indices.int()))
        self.assertNotEqual(pair_order_digest(indices), pair_order_digest(indices[:-1]))
        self.assertNotEqual(pair_order_digest(indices), pair_order_digest(indices.flip(0)))


if __name__ == '__main__':
    unittest.main()
