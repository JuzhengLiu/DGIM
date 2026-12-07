import unittest

import torch

from src.losses.decision_guidance import (
    _mine, _shuffle_within, guide_windows, prepare_positive_guidance, rank_loss,
)
from src.losses.teacher_loss import teacher_weight


def pair():
    rng = torch.Generator().manual_seed(29)
    h, w = 9, 12
    n = h*w
    teacher = torch.randn(1,12,h,w,generator=rng)
    teacher[:, :, 1:3, 2:4] *= 0.1
    i = torch.arange(n)
    mask = torch.ones(1,h,w,dtype=torch.bool)
    mask[:,0] = False
    i = i[mask.flatten()]
    gt = torch.zeros(1,n,n)
    gt[0,i,i] = 1
    xs = [torch.randn(1,n,8,generator=rng,requires_grad=True) for _ in range(2)]
    logits = (xs[0] @ xs[1].transpose(1,2)).detach()
    batch = dict(hw0_c=(h,w),hw1_c=(h,w),spv_b_ids=i*0,spv_i_ids=i,spv_j_ids=i,
                 teacher_feature0=teacher.requires_grad_(), teacher_feature1=teacher,
                 mask0=mask, mask1=mask, teacher_mask0=mask,teacher_mask1=mask,
                 conf_matrix_gt=gt, conf_matrix_0_to_1=logits.softmax(2),
                 conf_matrix_1_to_0=logits.softmax(1),
                 guide_generator=torch.Generator().manual_seed(42),guide_shuffle=False,
                 guide_weight=0.25)
    return batch, xs


class DecisionGuidanceTests(unittest.TestCase):
    def test_delayed_schedule(self):
        self.assertEqual(
            [teacher_weight(e,enabled=True,weight=3,ramp_epochs=3,start_epoch=2,stop_epoch=8)
             for e in range(10)], [0,0,1,2,3,3,2,1,0,0])

    def test_shuffled_content_keeps_group_histogram_and_invalids(self):
        x=torch.arange(160)
        group=x//32
        valid=x%3!=0
        out=_shuffle_within(x,group,valid,torch.Generator().manual_seed(2))
        self.assertTrue((out[~valid]==x[~valid]).all())
        self.assertFalse(torch.equal(x,out))
        for g in group.unique():
            torch.testing.assert_close(x[group==g],out[group==g].sort().values)

    def test_positive_weights_and_missing_teacher_cells(self):
        d,_=pair()
        d["teacher_mask0"] = d["teacher_mask0"].clone()
        d["teacher_mask0"][:,1] = False
        for shuffle in (False,True):
            prepare_positive_guidance(d,"decision_focal",0.25,shuffle,d["guide_generator"])
            w = d["positive_focal_weights"]
            self.assertAlmostEqual(w.mean().item(),1.0,places=5)
            self.assertGreater(w.std().item(),0.)
            self.assertTrue(((w>=.75)&(w<=1.25)).all())
            self.assertTrue((w[(d["spv_i_ids"]//12)==1]==1.).all())
            self.assertFalse(w.requires_grad)

    def test_fine_sampling_budget_and_no_support(self):
        d,_=pair()
        prepare_positive_guidance(d,"decision_windows",.25,False,d["guide_generator"])
        uniform=torch.zeros(80,dtype=torch.long)
        sampled=guide_windows(d,uniform.clone())
        self.assertTrue((d["window_teacher_prob"][sampled[:20]]>0).all())
        torch.testing.assert_close(sampled[20:],uniform[20:])
        self.assertEqual(d["guide_stats"]["window_fraction"].item(),.25)
        d["window_teacher_prob"].zero_()
        torch.testing.assert_close(guide_windows(d,uniform.clone()),uniform)

    def test_sparse_rank_is_differentiable_and_protects_all_gt_neighbors(self):
        for mode, shuffled in (("decision_rank",False),("decision_rank",True),
                               ("decision_rank_student",False)):
            d,x=pair()
            d["guide_mode"], d["guide_shuffle"] = mode, shuffled
            if mode.endswith("student"):
                for name in list(d):
                    if name.startswith("teacher_"):
                        del d[name]
            d["conf_matrix_gt"][0,30,47]=1
            (b,i,_,neg),_,_=_mine(d,0,d["conf_matrix_0_to_1"])
            nearby=torch.nn.functional.max_pool2d(d["conf_matrix_gt"][b,i].reshape(-1,1,9,12),3,1,1).flatten(1)
            self.assertFalse(nearby.gather(1,neg[:,None]).any())
            loss=rank_loss(d,*x,temperature=1.0)
            loss.backward()
            self.assertGreater(loss.item(),0)
            self.assertTrue(all(t.grad.abs().sum()>0 for t in x))
            self.assertGreater(d["guide_stats"]["rank_constraints"].item(),0)
            if "teacher_feature0" in d:
                self.assertIsNone(d["teacher_feature0"].grad)

    def test_empty_geometry_is_neutral(self):
        d,x=pair()
        for k in ("spv_b_ids","spv_i_ids","spv_j_ids"):
            d[k]=d[k][:0]
        prepare_positive_guidance(d,"decision_focal",.25,False,d["guide_generator"])
        self.assertEqual(d["positive_focal_weights"].numel(),0)
        d["guide_mode"]="decision_rank"
        loss=rank_loss(d,*x,temperature=.1)
        self.assertEqual(loss.item(),0)
        loss.backward()


if __name__ == "__main__":
    unittest.main()
