import unittest

import numpy as np
import pandas as pd

from data.commodity.exposure_hierarchical_robustness import date_offsets, evaluate_section


class HierarchicalRobustnessTests(unittest.TestCase):
    def test_offsets_follow_market_sessions_and_keep_label_boundary(self):
        sessions = pd.bdate_range('2024-01-01', periods=244).delete([4, 19])
        eligible = sessions[:-60]
        offsets = date_offsets(sessions, eligible)
        self.assertEqual(len(offsets), 60)
        self.assertEqual(set().union(*map(set, offsets.values())), set(eligible))
        for start, dates in offsets.items():
            np.testing.assert_array_equal(sessions.get_indexer(dates), np.arange(start, len(eligible), 60))
        with self.assertRaises(AssertionError):
            date_offsets(sessions, eligible.delete(8))

    def test_removal_reselects_and_recomputes_pool(self):
        n = 24
        frame = pd.DataFrame({
            'stock_id': [f's{i}' for i in range(n)],
            'forward_return_60': np.arange(n, dtype=float),
            'M4_score': np.repeat([0., 1., 2.], 8),
            'M1_score': np.arange(n, dtype=float),
            'M3_score': -np.arange(n, dtype=float),
        })
        rows = evaluate_section(pd.Timestamp('2025-01-02'), frame, 's23', ('s23',))
        result = pd.DataFrame(rows).set_index('model')
        self.assertEqual(result.loc['M6','pool_stocks'], 23)
        self.assertAlmostEqual(result.loc['M6','Pool'], 11)
        self.assertAlmostEqual(result.loc['M6','Top5'], 20)
        self.assertAlmostEqual(result.loc['M6','Top5_excess'], 9)
        self.assertAlmostEqual(result.loc['M7','Top5'], 18)
        self.assertAlmostEqual(result.loc['M4','Top5'], 19)


if __name__ == '__main__':
    unittest.main()
