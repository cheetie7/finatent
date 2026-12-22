import unittest

import numpy as np
import pandas as pd

from data.commodity.exposure_hierarchical_ranking import build_rankings, lexicographic_rank
from data.commodity.exposure_lightgbm_test_2025 import top_slot_weights


class HierarchicalRankingTests(unittest.TestCase):
    def test_primary_dominates_and_double_ties_average(self):
        a = [2, 1, 2, 2, 1, 3]
        b = [0, 99, 4, 4, -5, -100]
        np.testing.assert_allclose(lexicographic_rank(a, b), [-0.2, -0.6, 0.4, 0.4, -1, 1])

    def test_permutation_invariance(self):
        a = np.array([2, 1, 2, 2, 1, 3])
        b = np.array([0, 99, 4, 4, -5, -100])
        permutation = np.array([5, 3, 0, 4, 1, 2])
        np.testing.assert_array_equal(
            lexicographic_rank(a, b)[permutation],
            lexicographic_rank(a[permutation], b[permutation]),
        )

    def test_cross_group_primary_tie_and_boundary_weights(self):
        frame = pd.DataFrame({
            'prediction_date': pd.Timestamp('2024-01-02'),
            'group': ['a', 'a', 'b', 'b', 'c', 'c', 'd'],
            'M4_score': [2, 2, 2, 2, 1, 1, 3],
            'M1_score': [0, 4, 4, 6, 99, 99, -100],
            'M3_score': [6, 0, 4, 4, 99, 99, -100],
        })
        ranked, audit = build_rankings(frame)
        pd.testing.assert_frame_equal(ranked[frame.columns], frame)
        self.assertTrue(audit.cross_group_tie.iloc[0])
        self.assertEqual(audit.tied_group_pairs.iloc[0], 1)
        self.assertEqual(audit.M6_strict_group_order_violations.iloc[0], 0)
        self.assertEqual(audit.M7_strict_group_order_violations.iloc[0], 0)
        self.assertEqual(ranked.M6_score.iloc[1], ranked.M6_score.iloc[2])
        self.assertLess(ranked.M6_score.iloc[1], ranked.M6_score.iloc[3])
        self.assertGreater(ranked.M7_score.iloc[0], ranked.M7_score.iloc[3])
        self.assertGreater(ranked.M6_score.iloc[0], ranked.M6_score.iloc[4])
        # Four strictly greater entries and three tied candidates for the final slot.
        rank = lexicographic_rank([2, 2, 2, 2, 1, 1, 1], [4, 3, 2, 1, 0, 0, 0])
        np.testing.assert_allclose(top_slot_weights(rank), [1, 1, 1, 1, 1/3, 1/3, 1/3])


if __name__ == '__main__':
    unittest.main()
