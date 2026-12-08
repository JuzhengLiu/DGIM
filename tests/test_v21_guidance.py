import random
import unittest

import numpy as np
import torch

from src.datasets.multi_modality import paired_sample_rng, single_view_exposure
from src.losses.decision_guidance import (
    _balanced_pick, _mine, _within_group_rank, rank_loss, rescue_loss, set_protection_weights,
)


class PairedAugmentationTests(unittest.TestCase):
    def test_per_pair_rng_returns_external_streams_and_replays(self):
        random.seed(442)
        np.random.seed(362)
        expected = (random.random(), np.random.uniform())
        random.seed(442)
        np.random.seed(362)
        draws = []
        for seed in (1, 2, 1):
            with paired_sample_rng(seed):
                draws.append((random.random(), np.random.uniform()))
        self.assertEqual(draws[0], draws[2])
        self.assertNotEqual(draws[0], draws[1])
        self.assertEqual((random.random(), np.random.uniform()), expected)

    def test_exposure_changes_only_one_student_view_and_preserves_padding(self):
        clean = torch.tensor([[[0., .3, .8]]])
        for seed in range(4):
            data = dict(image0=clean, image1=clean, teacher_feature0=clean)
            single_view_exposure(data, random.Random(seed), 1.0)
            changed = [x for x in (data["image0"], data["image1"]) if not torch.equal(x, clean)]
            self.assertEqual(len(changed), 1)
            self.assertTrue(data["exposure_applied"])
            self.assertEqual(changed[0][0, 0, 0], 0)
            self.assertTrue((changed[0][0,0,1:] < clean[0,0,1:]).all())
            torch.testing.assert_close(data["teacher_feature0"], clean)


def identity_pair(h=7, w=7):
    n = h*w
    i = torch.arange(n)
    mask = torch.ones(1,h,w,dtype=torch.bool)
    descriptors = torch.eye(n).reshape(n,h,w)[None]
    return dict(hw0_c=(h,w), hw1_c=(h,w), spv_b_ids=0*i, spv_i_ids=i, spv_j_ids=i,
                conf_matrix_gt=torch.eye(n)[None], teacher_feature0=descriptors, teacher_feature1=descriptors,
                teacher_mask0=mask, teacher_mask1=mask, mask0=mask, mask1=mask,
                guide_generator=torch.Generator().manual_seed(66), guide_shuffle=False)


class RankVariantTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_protect_and_sham_use_same_quota_without_consuming_mining_rng(self):
        n = 8
        ids = torch.arange(n).repeat_interleave(2)
        data = dict(conf_matrix_gt=torch.eye(2).repeat(n,1,1), spv_b_ids=ids,
                    guide_generator=torch.Generator().manual_seed(99), guide_protect_factor=.25)
        b = torch.arange(2,n).repeat_interleave(2)
        ij = torch.tensor([0,1]).repeat(n-2)
        rng = data["guide_generator"].get_state()
        data["guide_mode"] = "decision_rank_protect"
        set_protection_weights(data,b,ij,ij)
        torch.testing.assert_close(data["rank_pair_weights"],torch.tensor([.25,.25,1,1,1,1,1,1]))
        data["guide_mode"] = "decision_rank_sham"
        set_protection_weights(data,b,ij,ij)
        self.assertEqual((data["rank_pair_weights"] == .25).sum(), 2)
        torch.testing.assert_close(rng,data["guide_generator"].get_state())
        set_protection_weights(data,b[:0],ij[:0],ij[:0])
        torch.testing.assert_close(data["rank_pair_weights"],torch.ones(n))

    def test_protect_factor_multiplies_rank_terms_preserving_original_denominator(self):
        data = identity_pair()
        feat0 = torch.randn(1,49,8,requires_grad=True)
        feat1 = torch.randn_like(feat0,requires_grad=True)
        logits = (feat0 @ feat1.transpose(1,2)).detach()
        data.update(conf_matrix_0_to_1=logits.softmax(2),conf_matrix_1_to_0=logits.softmax(1),
                    guide_mode="decision_rank_protect",rank_pair_weights=torch.tensor([1.]))
        base = rank_loss(data,feat0,feat1,1.0)
        data["guide_generator"].manual_seed(66)
        data["rank_pair_weights"].fill_(.25)
        weighted = rank_loss(data,feat0,feat1,1.0)
        torch.testing.assert_close(weighted, .25*base)
        self.assertAlmostEqual(data["guide_stats"]["downweighted_fraction"].item(),.75)
        weighted.backward()
        self.assertGreater(feat0.grad.abs().sum(),0)

    def test_grid_spreads_anchors_and_selects_first_negatives_before_duplicates(self):
        torch.manual_seed(9)
        data = identity_pair(13,13)
        data["guide_mode"]="decision_rank_grid"
        logits=torch.rand(1,169,169)
        (_,i,j,neg),_,_ = _mine(data,0,logits)
        self.assertEqual(len(i),128)
        self.assertEqual(i.unique().numel(),128)
        self.assertTrue((i==j).all())
        self.assertTrue(((i//13-neg//13).abs().gt(1) | (i%13-neg%13).abs().gt(1)).all())
        tiles=(i//13 * 4//13)*4+(i%13*4//13)
        self.assertEqual(tiles.unique().numel(),16)
        groups = torch.tensor([0,0,1,1,1])
        gen = torch.Generator().manual_seed(4)
        pick = _balanced_pick(groups,2,gen)
        self.assertEqual(len(groups[pick].unique()),2)
        self.assertEqual(len(_within_group_rank(groups[:0],gen)),0)

    def test_rescue_only_teacher_supported_top1_below_threshold_and_gradients_match(self):
        h=w=9
        n = h*w
        data = identity_pair(h,w)
        data["guide_stats"]={}
        f0 = (torch.eye(n)[None] * 3.).requires_grad_()
        f1 = torch.eye(n)[None].requires_grad_()
        logits = f0 @ f1.transpose(1,2)
        data.update(conf_matrix_0_to_1=logits.detach().softmax(2),
                    conf_matrix_1_to_0=logits.detach().softmax(1))
        loss = rescue_loss(data,f0,f1,1.0,.3,1)
        self.assertEqual(data["guide_stats"]["rescue_points"],32)
        self.assertGreaterEqual(data["guide_stats"]["rescue_candidates"],32)
        p = logits.softmax(2)[0,25,25]
        torch.testing.assert_close(loss,(p.new_tensor(.3)/p).log())
        loss.backward()
        self.assertGreater(f0.grad.abs().sum(),0)
        data["teacher_mask0"] = torch.zeros_like(data["teacher_mask0"])
        data["guide_stats"]={}
        loss = rescue_loss(data,f0,f1,1.0,.3,1)
        self.assertEqual(loss.item(),0)
        self.assertEqual(data["guide_stats"]["rescue_points"],0)
        loss.backward()


if __name__ == "__main__":
    unittest.main()
