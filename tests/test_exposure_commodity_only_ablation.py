import hashlib
import json
import unittest

import numpy as np
import pandas as pd

from data.commodity.exposure_commodity_only_ablation import OUTPUT, NEW_FEATURES, MODELS, score_diagnostics
from data.commodity.exposure_factors import MARKET_FACTORS, EXPOSURE_FACTORS
from data.commodity.exposure_lightgbm_failure_diagnostics import rank_decomposition


class CommodityOnlyAblationTests(unittest.TestCase):
    def test_feature_sets_are_commodity_only(self):
        self.assertEqual(NEW_FEATURES['M4'],MARKET_FACTORS)
        self.assertEqual(NEW_FEATURES['M5'],MARKET_FACTORS+EXPOSURE_FACTORS)
        self.assertEqual(len(NEW_FEATURES['M4']),5);self.assertEqual(len(NEW_FEATURES['M5']),10)
        self.assertFalse(set(NEW_FEATURES['M5']) & {'stock_id','commodity_id','prediction_date','stock_mom_20','forward_return_60'})

    def test_tied_top5_uses_all_weighted_stocks(self):
        scores=np.r_[np.ones(9),np.zeros(11)]
        frame=pd.DataFrame({'prediction_date':[pd.Timestamp('2024-01-02')]*20,'forward_return_60':np.linspace(-.1,.1,20)})
        for model in MODELS:frame[f'{model}_score']=scores
        rows=score_diagnostics(frame)
        self.assertTrue(rows.unique_scores.eq(2).all())
        self.assertTrue(rows.top5_cutoff_ties.eq(9).all())
        self.assertTrue(rows.top5_nonzero_stocks.eq(9).all())
        self.assertTrue(rows.top5_cutoff_slots.eq(5).all())

    def test_constant_within_mapping_decomposition(self):
        frame=pd.DataFrame({'prediction_date':[pd.Timestamp('2024-01-02')]*4,'group':['a','a','b','b'],'actual_rank':[-1.,-.3,.3,1.],
                            'M4_rank':[-.6,-.6,.6,.6]})
        result=rank_decomposition(frame,2024,models=('M4',)).iloc[0]
        self.assertAlmostEqual(result.total_RankIC,result.between_RankIC_contribution)
        self.assertEqual(result.within_RankIC_contribution,0)
        self.assertTrue(np.isnan(result.within_group_correlation))

    def test_saved_two_models_and_common_samples(self):
        audit=json.loads((OUTPUT/'experiment_audit.json').read_text());self.assertEqual(audit['new_models_trained'],2)
        self.assertEqual(audit['training_samples'],31720);self.assertEqual(audit['validation_2024_samples'],8871);self.assertEqual(audit['test_2025_samples'],8851)
        models=pd.read_csv(OUTPUT/'model_manifest.csv');self.assertEqual(set(models.model),{'M4','M5'});self.assertTrue(models.num_trees.eq(200).all())
        for r in models.itertuples(index=False):self.assertEqual(hashlib.sha256((OUTPUT/r.model_path).read_bytes()).hexdigest(),r.model_sha256)
        predictions=pd.read_csv(OUTPUT/'sample_predictions.csv');self.assertEqual(len(predictions),17722)
        self.assertFalse(predictions.duplicated(['stock_id','prediction_date']).any())
        self.assertTrue(np.isfinite(predictions[[f'{m}_score' for m in MODELS]]).all().all())
        d=pd.read_csv(OUTPUT/'rank_decomposition_summary.csv').query("model=='M4'")
        self.assertTrue(d.within_RankIC_contribution.eq(0).all());self.assertTrue(d.within_group_correlation.isna().all())


if __name__=='__main__':unittest.main()
