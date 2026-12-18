"""Adaptive two-view support for T1 and unchanged N03 neighborhoods for T2–T4."""

import unittest

import torch

from src.dgim.utils.d13_support import make_support


def graph(edges):
    # Offsets from the middle cell. The two grids have different row strides.
    g, a, b = (torch.tensor([e[j] for e in edges], dtype=torch.long) for j in range(3))
    a, b = a + 161, b + 161
    q = torch.tensor([e[3] for e in edges], dtype=torch.float16)
    conf = torch.zeros((2, 323, 323), dtype=q.dtype)
    conf[g, a, b] = q
    return dict(hw0_c=(17, 19), hw1_c=(19, 17), conf_matrix_0_to_1=conf,
                conf_matrix_1_to_0=conf, full_coarse_ids=(g, a, b, q))


class AdaptiveSupportTests(unittest.TestCase):
    def test_two_views_choose_different_radii_in_each_batch_item(self):
        # Pair 0 needs radii (2, 6), pair 1 needs (6, 2). The weak shared
        # edge must beat the strong one-sided edges in both directions.
        data = graph([(0, 1, 5, .1), (0, 2, 7, .95), (0, 5, 1, .99),
                      (1, 5, 1, .1), (1, 7, 2, .95), (1, 1, 5, .99)])
        center = torch.tensor([161, 161])
        _, _, ids = make_support('T1', data, torch.arange(2), center, center, 2)
        self.assertEqual(ids.tolist(), [[1, 3], [4, 6]])

    def test_middle_radius_limits_both_searches(self):
        data = graph([(0, 19, 3 * 17, .1), (0, 4 * 19, 7 * 17, .95),
                      (0, 7 * 19, 17, .99), (0, 5 * 19, 5 * 17, 1.)])
        center = torch.tensor([161])
        _, _, ids = make_support('T1', data, torch.tensor([0]), center, center, 2)
        self.assertEqual(ids.tolist(), [[1, 3]])

    def test_shared_edges_count_once_and_both_query_endpoints_are_excluded(self):
        data = graph([(0, 0, 1, 1.), (0, 1, 0, 1.), (0, 2, 2, .1),
                      (0, 7, 3, .9), (0, 3, 7, .8), (0, 4, 2, .05)])
        # The final edge loses its mutual check against the third edge.
        center = torch.tensor([161, 161])
        edges, _, ids = make_support('T1', data, torch.arange(2), center, center, 5)
        self.assertEqual(len(edges[0]), 5)
        self.assertEqual(ids.tolist(), [[3, 4, 5, 0, 0], [0] * 5])

    def test_empty_queries_and_empty_matches(self):
        for n in (0, 2):
            center = torch.full((n,), 161, dtype=torch.long)
            _, _, ids = make_support('T1', graph([]), torch.arange(n), center, center, 10)
            self.assertEqual(ids.shape, (n, 10))
            self.assertFalse(ids.any())

    def test_other_candidates_share_n03_support(self):
        data = graph([(0, 1, 5, .1), (0, 2, 7, .95), (0, 5, 1, .99)])
        center = torch.tensor([161])
        args = (data, torch.tensor([0]), center, center, 2)
        expected = make_support('N03', *args)
        for mode in ('T2', 'T3', 'T4'):
            torch.testing.assert_close(make_support(mode, *args), expected)
