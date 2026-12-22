import json
import unittest

import numpy as np
import pandas as pd

from data.commodity.exposure_lightgbm_test_2025 import OUTPUT, aggregate_attribution, top_slot_weights


class FrozenEvaluationTests(unittest.TestCase):
    def test_fractional_selection_at_ties(self):
        np.testing.assert_allclose(top_slot_weights([5,4,4,4,1],2),[1,1/3,1/3,1/3,0])
        np.testing.assert_allclose(top_slot_weights([1]*10,5),np.repeat(.5,10))

    def test_stock_and_commodity_share_split(self):
        day=pd.Timestamp('2025-01-02')
        attr=pd.DataFrame({'stock_id':['a','b'],'prediction_date':[day,day],'model':['M1','M1'],
                           'commodity_count':[2,1],'top5_effective_slots':[2.,3.],'daily_top5_contribution':[.03,-.01]})
        pairs=pd.DataFrame({'stock_id':['a','a','b'],'prediction_date':[day]*3,'commodity_id':['x','y','y']})
        stock,product=aggregate_attribution(attr,pairs,dates=1)
        result=product.set_index('commodity_id')
        self.assertAlmostEqual(result.loc['x','mean_daily_contribution'],.015)
        self.assertAlmostEqual(result.loc['y','mean_daily_contribution'],.005)
        self.assertAlmostEqual(stock.mean_daily_contribution.sum(),product.mean_daily_contribution.sum())
        self.assertAlmostEqual(product.top5_slot_share.sum(),1)

    def test_saved_evaluation_results(self):
        audit=json.loads((OUTPUT/'experiment_audit.json').read_text())
        self.assertFalse(audit['training_performed']);self.assertEqual(audit['test_stock_date_samples'],8851)
        self.assertEqual(audit['model_count'],3);self.assertEqual(len(audit['nonoverlap_dates']),4)
        metrics=pd.read_csv(OUTPUT/'overall_metrics.csv').query("sampling=='overlapping'").set_index('model')
        stock=pd.read_csv(OUTPUT/'stock_top5_contributions.csv');product=pd.read_csv(OUTPUT/'commodity_top5_contributions.csv')
        for table in (stock,product):
            np.testing.assert_allclose(table.groupby('model').mean_daily_contribution.sum(),metrics.Top5_excess,atol=1e-12)
            np.testing.assert_allclose(table.groupby('model').top5_slot_share.sum(),1,atol=1e-12)
        preds=pd.read_csv(OUTPUT/'sample_predictions.csv',parse_dates=['prediction_date','label_end_date'])
        self.assertFalse(preds.duplicated(['stock_id','prediction_date']).any())
        self.assertTrue(preds.prediction_date.dt.year.eq(2025).all() and preds.label_end_date.dt.year.eq(2025).all())
        self.assertEqual(len(preds),8851)
        self.assertTrue(np.isfinite(preds[['M1_score','M2_score','M3_score']]).all().all())


if __name__=='__main__':unittest.main()
