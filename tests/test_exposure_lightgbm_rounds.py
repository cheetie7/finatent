import json
import unittest

import numpy as np
import pandas as pd

from data.commodity.exposure_lightgbm_experiment import top_mean_with_ties
from data.commodity.exposure_lightgbm_rounds import (OUTPUT, FIXED, ROUNDS, date_metrics, selection, fixed_comparisons)


class FixedPrefixTests(unittest.TestCase):
    def test_vectorized_rank_and_tied_top_k(self):
        returns=np.linspace(-.2,.3,12)
        scores=np.array([np.arange(12),np.arange(12)[::-1],np.repeat([0,1,2],4),np.ones(12)],float)
        rank,unique,top5,top10=date_metrics(scores,returns)
        self.assertAlmostEqual(rank[0],1)
        self.assertAlmostEqual(rank[1],-1)
        self.assertTrue(np.isnan(rank[-1]))
        np.testing.assert_array_equal(unique,[12,12,3,1])
        for i,s in enumerate(scores):
            self.assertAlmostEqual(top5[i],top_mean_with_ties(s,returns,5)[0]-returns.mean())
            self.assertAlmostEqual(top10[i],top_mean_with_ties(s,returns,10)[0]-returns.mean())

    def test_complete_trajectory_and_selection(self):
        audit=json.loads((OUTPUT/'experiment_audit.json').read_text());self.assertFalse(audit['2025_labels_loaded'])
        frame=pd.read_csv(OUTPUT/'round_metrics.csv');self.assertEqual(len(frame),600)
        self.assertTrue(frame.groupby('model').iteration.nunique().eq(ROUNDS).all())
        selected=selection(frame)
        for model,g in frame.groupby('model'):
            a=selected[(selected.model==model)&selected.criterion.str.startswith('A')].iloc[0]
            b=selected[(selected.model==model)&selected.criterion.str.startswith('B')].iloc[0]
            self.assertEqual(a.Validation_rank_MSE,g.Validation_rank_MSE.min())
            self.assertEqual(b.Mean_RankIC,g.Mean_RankIC.max())
        fixed,comparisons,wins=fixed_comparisons(frame)
        self.assertEqual(len(fixed),27);self.assertEqual(set(fixed.iteration),set(FIXED))
        self.assertEqual(len(comparisons),27);self.assertTrue(wins.fixed_iterations.eq(9).all())
        self.assertTrue(frame.valid_rankic_dates.eq(182).all())


if __name__=='__main__':unittest.main()
