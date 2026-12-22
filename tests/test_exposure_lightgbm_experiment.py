import unittest
import numpy as np
import pandas as pd
from data.commodity.exposure_lightgbm_experiment import (FEATURES, MODELS, TARGET,
    model_matrix, prepare_panel, rank_targets, top_mean_with_ties, tie_neutral_quintiles)


class ExposureLightGBMTests(unittest.TestCase):
    def test_rank_target_ties_and_daily_normalization(self):
        frame=pd.DataFrame({'stock_id':['a','b','c','a','d'],'prediction_date':pd.to_datetime(['2024-01-02']*3+['2024-01-03']*2),
                            'forward_return_60':[.1,.1,.3,-.2,.2]})
        np.testing.assert_allclose(rank_targets(frame),[-.5,-.5,1,-1,1])

    def test_top_k_ties(self):
        scores=[4,3,3,3,1];returns=[.5,.1,.2,.3,-.1]
        result,ties,slots=top_mean_with_ties(scores,returns,2)
        self.assertAlmostEqual(result,.35)
        self.assertEqual((ties,slots),(3,1))
        self.assertAlmostEqual(top_mean_with_ties([0]*5,returns,2)[0],np.mean(returns))

    def test_tie_neutral_quintiles(self):
        scores=np.arange(20.);returns=np.arange(20.)*.01
        result=tie_neutral_quintiles(scores,returns)
        for i,group in enumerate(np.array_split(returns,5),1):
            self.assertAlmostEqual(result[f'tie_neutral_Q{i}'],group.mean())
        result=tie_neutral_quintiles(np.ones(20),returns)
        for i in range(1,6):self.assertAlmostEqual(result[f'tie_neutral_Q{i}'],returns.mean())
        self.assertAlmostEqual(result['tie_neutral_Q5_minus_Q1'],0.)

    def test_feature_sets_and_actual_filter(self):
        panel,pair,sessions=prepare_panel()
        self.assertEqual([len(FEATURES[m]) for m in MODELS],[19,24,29])
        self.assertTrue(set(FEATURES['M1'])<set(FEATURES['M2'])<set(FEATURES['M3']))
        self.assertEqual(panel.safe_split.value_counts().to_dict(),{'train':31720,'validation':8871})
        self.assertTrue(panel.prediction_date.lt('2025-01-01').all() and panel.label_end_date.lt('2025-01-01').all())
        self.assertFalse(panel.duplicated(['stock_id','prediction_date']).any())
        for model in MODELS:
            x=model_matrix(panel,model)
            self.assertEqual(x.shape,(40591,len(FEATURES[model])))
            self.assertTrue(np.isnan(x).any())
            self.assertFalse(np.isinf(x).any())
            self.assertFalse(set(FEATURES[model]) & {'stock_id','commodity_id','prediction_date','label_end_date','forward_return_60',TARGET})
        np.testing.assert_allclose(panel.groupby('prediction_date')[TARGET].mean(),0,atol=1e-12)


if __name__=='__main__':unittest.main()
