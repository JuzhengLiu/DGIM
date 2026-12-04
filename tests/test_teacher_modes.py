import unittest

import torch
from torch import nn

from src.losses.teacher_loss import TEACHER_MODES, distillation_loss, masked_cosine_feature_loss


def translated_pair():
    rng = torch.Generator().manual_seed(23)
    h, w = 9, 12
    teacher0 = torch.randn(1, 4, h, w, generator=rng)
    teacher1 = torch.roll(teacher0, 2, dims=-1)
    i = torch.arange(h * w)
    i = i[i % w < w - 2]
    j = i + 2
    gt = torch.zeros(1, h * w, h * w)
    gt[0, i, j] = 1
    batch = dict(spv_b_ids=torch.zeros_like(i), spv_i_ids=i, spv_j_ids=j, conf_matrix_gt=gt)
    for view, teacher in enumerate((teacher0, teacher1)):
        batch[f"teacher_feature{view}"] = teacher.requires_grad_()
        mask = torch.ones(1, h, w, dtype=torch.bool)
        mask[:, :1, :] = False
        batch[f"teacher_mask{view}"] = mask
        batch[f"backbone_c{view}"] = torch.randn(1, 3, h, w, generator=rng).requires_grad_()
    return batch


class TeacherModeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)

    def test_original_default_is_exact(self):
        batch = translated_pair()
        projection = nn.Conv2d(3, 4, 1, bias=False)
        expected = 0.5 * sum(masked_cosine_feature_loss(
            projection(batch[f"backbone_c{v}"]), batch[f"teacher_feature{v}"],
            batch[f"teacher_mask{v}"]) for v in (0, 1))
        actual = distillation_loss("pointwise_cosine", projection, batch)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_gradient_only_on_valid_student_cells(self):
        for mode in TEACHER_MODES:
            with self.subTest(mode=mode):
                batch = translated_pair()
                projection = nn.Conv2d(3, 4, 1, bias=False)
                loss = distillation_loss(mode, projection, batch)
                loss.backward()
                self.assertGreater(loss.item(), 0)
                self.assertGreater(projection.weight.grad.abs().sum().item(), 0)
                for v in (0, 1):
                    self.assertIsNone(batch[f"teacher_feature{v}"].grad)
                    grad = batch[f"backbone_c{v}"].grad
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().sum().item(), 0)
                    self.assertEqual(grad[:, :, :1, :].abs().sum().item(), 0)

    def test_empty_support_backpropagates_zero(self):
        for mode in TEACHER_MODES:
            with self.subTest(mode=mode):
                batch = translated_pair()
                batch["teacher_mask0"].zero_()
                batch["teacher_mask1"].zero_()
                loss = distillation_loss(mode, nn.Conv2d(3, 4, 1, bias=False), batch)
                loss.backward()
                self.assertEqual(loss.item(), 0)
                for v in (0, 1):
                    self.assertEqual(batch[f"backbone_c{v}"].grad.abs().sum().item(), 0)

    def test_true_translation_and_wrong_student_geometry(self):
        for mode in ("cross_view_margin", "cross_view_distribution"):
            with self.subTest(mode=mode):
                batch = translated_pair()
                t0 = batch["teacher_feature0"].detach()
                t1 = batch["teacher_feature1"].detach()
                batch.update(backbone_c0=t0, backbone_c1=t1)
                self.assertLess(distillation_loss(mode, nn.Identity(), batch).item(), 1e-6)
                batch["backbone_c1"] = torch.roll(t1, 4, dims=-1)
                self.assertGreater(distillation_loss(mode, nn.Identity(), batch).item(), 0.01)
                for key in ("spv_b_ids", "spv_i_ids", "spv_j_ids"):
                    batch[key] = batch[key][:0]
                self.assertEqual(distillation_loss(mode, nn.Identity(), batch).item(), 0)

    def test_other_valid_correspondences_are_never_negatives(self):
        batch = translated_pair()
        batch["conf_matrix_gt"].fill_(1)
        for mode in ("cross_view_margin", "cross_view_distribution"):
            self.assertEqual(distillation_loss(mode, nn.Identity(), batch).item(), 0)

    def test_uncertain_teacher_contributes_no_cross_view_gradient(self):
        batch = translated_pair()
        for v in (0, 1):
            batch[f"teacher_feature{v}"] = torch.ones_like(batch[f"teacher_feature{v}"])
        for mode in ("cross_view_margin", "cross_view_distribution"):
            self.assertEqual(distillation_loss(mode, nn.Identity(), batch).item(), 0)

    def test_cross_view_anchor_indices_follow_dgim_homography_supervision(self):
        from src.dgim.utils.supervision import spvs_coarse

        batch = translated_pair()
        expected_i, expected_j = batch["spv_i_ids"], batch["spv_j_ids"]
        h, w = batch["teacher_mask0"].shape[-2:]
        image = torch.zeros(1, 1, h * 8, w * 8)
        transform = torch.eye(3)[None]
        transform[:, 0, 2] = 16
        batch.update(image0=image, image1=image, T_0to1=transform, T_1to0=torch.linalg.inv(transform))
        spvs_coarse(batch, {"DGIM": {"RESOLUTION": (8, 2)}})
        torch.testing.assert_close(batch["spv_i_ids"], expected_i)
        torch.testing.assert_close(batch["spv_j_ids"], expected_j)


if __name__ == "__main__":
    unittest.main()
