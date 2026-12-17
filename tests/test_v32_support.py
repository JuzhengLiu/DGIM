"""D13 sparse neighborhoods and robust affine updates."""

import unittest

import torch

from src.dgim.utils.d13_support import make_support, refine_support
from src.dgim.utils.fine_geometry import _neighbors


def graph(edges):
    # Coordinates are expressed relative to the middle cell along one row.
    g, a, b = (torch.tensor([e[j] for e in edges], dtype=torch.long) for j in range(3))
    a, b = a + 144, b + 144
    q = torch.tensor([e[3] for e in edges], dtype=torch.float16)
    conf = torch.zeros((2, 289, 289), dtype=torch.float16)
    conf[g, a, b] = q
    return dict(hw0_c=(17, 17), hw1_c=(17, 17), conf_matrix_0_to_1=conf,
                conf_matrix_1_to_0=conf, full_coarse_ids=(g, a, b, q))


class SupportTests(unittest.TestCase):
    def test_bilateral_deduplication_priority_and_batch_isolation(self):
        data = graph([(0, 1, 1, .1), (0, 2, 7, .9), (0, 6, 2, .8),
                      (0, 0, 3, 1.), (0, 3, 0, 1.), (1, 1, 1, .8)])
        center = torch.tensor([144, 144])
        edges, cues, ids = make_support('N02', data, torch.arange(2), center, center, 5)
        self.assertEqual(ids.tolist(), [[1, 2, 3, 0, 0], [6, 0, 0, 0, 0]])
        self.assertEqual(cues.dtype, torch.float32)
        self.assertEqual(len(edges[0]), 6)

    def test_adaptive_box_expands_only_when_needed(self):
        center = torch.tensor([144])
        for offsets, expected in [([1, 2, 3, 5], [1, 2]), ([1, 3, 5], [1, 3]), ([1, 5], [1, 5])]:
            data = graph([(0, k, k, k / 5) for k in offsets])
            (_, a, _), _, ids = make_support('N03', data, torch.tensor([0]), center, center, 2)
            self.assertEqual(sorted((a[ids[0] - 1] - 144).tolist()), expected)
            original = _neighbors(data, torch.tensor([0]), center, center, 2)
            actual = make_support('N01', data, torch.tensor([0]), center, center, 2)
            torch.testing.assert_close(actual, original)

    def test_empty_support_and_query(self):
        for mode in ('N01', 'N02', 'N03'):
            for n in (0, 2):
                center = torch.zeros(n, dtype=torch.long)
                _, cues, ids = make_support(mode, graph([]), center, center, center, 10)
                self.assertEqual(cues.shape, (0, 3))
                self.assertEqual(ids.shape, (n, 10))
                self.assertFalse(ids.any())

    def test_cauchy_weights_and_gradient(self):
        x = torch.tensor([[[-1., -1.], [-1., 1.], [1., -1.], [1., 1.], [0., 0.]]])
        y = x.clone()
        y[0, -1, 1] = 3.
        logits = torch.zeros(1, 5, requires_grad=True)
        w = logits.softmax(1)
        mask = w > 0
        updated = refine_support('N01', x, y, w, mask)
        self.assertLess(updated[0, -1].item(), .1)
        torch.testing.assert_close(updated.sum(1), torch.ones(1))
        torch.testing.assert_close(refine_support('N01', y, x, w, mask), updated)
        torch.testing.assert_close(refine_support('N01', x, x + 2, w, mask), w)
        torch.testing.assert_close(refine_support('N02', x, y, w, mask), w)
        updated[0, 0].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0.)

    def test_degenerate_support_keeps_original_weights(self):
        x = torch.ones(2, 6, 2, dtype=torch.float16)
        y = torch.arange(24.).view_as(x)
        w = torch.tensor([[.5, .5, 0., 0., 0., 0.], [0.] * 6], requires_grad=True)
        refined = refine_support('N01', x, y, w, w > 0)
        torch.testing.assert_close(refined, w)
        refined.sum().backward()
        self.assertTrue(torch.isfinite(w.grad).all())
