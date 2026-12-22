import json
import unittest

import numpy as np
import pandas as pd

from data.commodity.exposure_factors import (
    ALL_FACTORS, NEW_FACTORS, OUTPUT, aggregate_pairs, align_market,
    build_labels, continuous_price, native_market, paired_returns,
    rolling_pair_stats, stock_history, verify_labels,
)


class ExposureFormulaTests(unittest.TestCase):
    def test_matching_returns_beta_and_correlation_thresholds(self):
        dates = pd.bdate_range('2022-01-03', periods=140).as_unit('ns')
        rc = np.sin(np.arange(140))*0.03
        rs = 2.5*rc+0.001
        known = dates.to_numpy(dtype='datetime64[ns]').copy()
        beta, corr, counts = rolling_pair_stats(rs,rc,known,dates,120,96)
        self.assertEqual(counts[95],95)
        self.assertTrue(np.isnan(beta[95]))
        self.assertEqual(counts[96],96)
        np.testing.assert_allclose(beta[96:],2.5,atol=1e-12)
        np.testing.assert_allclose(corr[96:],1,atol=1e-12)
        # A return released on the prediction date is inadmissible.
        known[119] = dates[120]
        _,_,counts = rolling_pair_stats(rs,rc,known,dates,120,96)
        self.assertEqual(counts[120],119)
        self.assertEqual(counts[121],120)
        rc[:13]=np.nan
        _,_,counts=rolling_pair_stats(rs,rc,known,dates,60,48)
        self.assertEqual(counts[60],47)
        beta,_,_=rolling_pair_stats(rs,rc,known,dates,60,48)
        self.assertTrue(np.isnan(beta[60]))
        beta,corr,_=rolling_pair_stats(rs,np.ones(140)*.02,known,dates,60,48)
        self.assertTrue(np.isnan(beta).all() and np.isnan(corr).all())

    def test_rollover_chain_and_prior_source_date(self):
        dates = pd.bdate_range('2022-01-03',periods=70).as_unit('ns')
        r = np.r_[np.nan, np.repeat(.01,69)]
        close = np.r_[100.,np.repeat(101.,34),np.repeat(1000.,35)]
        source=pd.DataFrame({'trade_date':dates,'previous_date':pd.Series(dates).shift(1),
                             'return_1d':r,'close':close,'same_contract_previous_close':close/(1+r)})
        native = native_market(source,'futures')
        self.assertAlmostEqual(native.loc[60,'commodity_mom_60'],1.01**60-1)
        self.assertAlmostEqual(native.loc[40,'commodity_mom_5'],1.01**5-1)
        self.assertAlmostEqual(native.loc[60,'commodity_bias_20'],1.01**19/np.mean(1.01**np.arange(20))-1)
        self.assertAlmostEqual(native.loc[60,'commodity_vol_20'],0)
        aligned=align_market(native,dates)
        self.assertEqual(aligned.loc[dates[61],'commodity_source_date'],dates[60])
        self.assertAlmostEqual(aligned.loc[dates[61],'commodity_mom_60'],1.01**60-1)
        index,segment=continuous_price(pd.Series([np.nan,.1,np.nan,.2]))
        np.testing.assert_allclose(index,[1,1.1,1,1.2])
        self.assertNotEqual(segment.iloc[1],segment.iloc[2])

    def test_spot_quote_gaps_and_stock_suspension_create_no_pairs(self):
        dates=pd.bdate_range('2022-01-03',periods=8).as_unit('ns')
        bars=pd.DataFrame({'trade_date':dates,'close':np.arange(100.,108.),'trade_status':[1,1,1,0,1,1,1,1]})
        adjust=pd.DataFrame({'effective_date':[dates[0]],'backward_factor':[1.]})
        stock=stock_history(bars,adjust,dates)
        self.assertTrue(stock.stock_return.iloc[[3,4]].isna().all())
        source_dates=dates.delete(1)
        spot=pd.DataFrame({'trade_date':source_dates,'available_from':source_dates,'raw_price':np.arange(10.,17.)})
        native=native_market(spot,'spot')
        rs,rc,_=paired_returns(stock,native,dates)
        self.assertTrue(np.isnan(rc[1:3]).all()) # no quote on day 1; next quote has wrong interval start
        self.assertTrue(np.isnan(rs[3:5]).all())
        self.assertTrue(np.isfinite(rc[5:]).all())

    def test_multi_commodity_mean_and_counts(self):
        date=pd.Timestamp('2022-01-04')
        panel=pd.DataFrame({'stock_id':['a','b'],'prediction_date':[date,date]})
        pairs=pd.DataFrame({'stock_id':['a','a'],'prediction_date':[date,date],'commodity_id':['x','y'],
                            'mapping_evidence_known_asof':[False,True],'mapping_pit_verified':[False,False]})
        for f in NEW_FACTORS:pairs[f]=[2.,4.]
        pairs[NEW_FACTORS[1]]=[np.nan,4.]
        pairs[NEW_FACTORS[2]]=[np.nan,np.nan]
        merged=aggregate_pairs(panel,pairs)
        self.assertEqual(merged.loc[0,'commodity_count'],2)
        self.assertEqual(merged.loc[0,'commodity_ids'],['x','y'])
        self.assertEqual(merged.loc[0,NEW_FACTORS[0]],3)
        self.assertEqual(merged.loc[0,NEW_FACTORS[1]],4)
        self.assertEqual(merged.loc[0,f'valid_commodity_count_{NEW_FACTORS[1]}'],1)
        self.assertTrue(pd.isna(merged.loc[0,NEW_FACTORS[2]]))
        self.assertEqual(merged.loc[1,'commodity_count'],0)
        self.assertTrue(merged.loc[1,list(NEW_FACTORS)].isna().all())

    def test_rank_ties_full_pool_and_split_boundary(self):
        dates=pd.bdate_range('2023-11-01',periods=90).as_unit('ns')
        histories={}
        for ticker,return_60 in [('a',.1),('b',.1),('c',.3),('d',-.1)]:
            price=np.full(len(dates),100.);price[60:]=100*(1+return_60)
            histories[ticker]=pd.DataFrame({'adjusted_close':price},index=dates)
        panel=pd.DataFrame({'stock_id':['a','b','c','d','a'],'prediction_date':[dates[0]]*4+[dates[-1]]})
        labels=build_labels(panel,histories,dates).set_index(['stock_id','prediction_date'])
        self.assertAlmostEqual(labels.loc[('a',dates[0]),'forward_rank_60'],0)
        self.assertAlmostEqual(labels.loc[('b',dates[0]),'forward_rank_60'],0)
        self.assertAlmostEqual(labels.loc[('c',dates[0]),'forward_rank_60'],1)
        self.assertAlmostEqual(labels.loc[('d',dates[0]),'forward_rank_60'],-1)
        self.assertFalse(labels.loc[('a',dates[0]),'same_split_label'])
        self.assertEqual(labels.loc[('a',dates[0]),'safe_split'],'unavailable')
        self.assertTrue(pd.isna(labels.loc[('a',dates[-1]),'forward_return_60']))


class SavedExposureDatasetTests(unittest.TestCase):
    def test_saved_panel_keys_masks_and_label_alignment(self):
        panel=pd.read_parquet(OUTPUT/'stock_factors.parquet')
        pairs=pd.read_parquet(OUTPUT/'stock_commodity_factors.parquet')
        checks=json.loads((OUTPUT/'quality_checks.json').read_text())
        self.assertEqual(len(ALL_FACTORS),28)
        self.assertEqual(len(panel),checks['stock_date_rows'])
        self.assertEqual(panel.stock_id.nunique(),66)
        self.assertEqual(pairs.stock_id.nunique(),49)
        self.assertEqual(pairs.commodity_id.nunique(),8)
        self.assertFalse(panel.duplicated(['stock_id','prediction_date']).any())
        for f in ALL_FACTORS:
            np.testing.assert_array_equal(panel[f].notna(),panel[f'mask_{f}'])
        self.assertTrue(panel.loc[panel.commodity_count.eq(0),list(NEW_FACTORS)].isna().all().all())
        self.assertTrue(panel.prediction_date.max().strftime('%Y-%m-%d')=='2025-12-31')
        self.assertTrue(panel.loc[panel.forward_return_60.isna(),'forward_rank_60'].isna().all())
        self.assertTrue(pairs.commodity_source_date.lt(pairs.prediction_date).all())
        self.assertTrue(checks['future_perturbation']['all_historical_new_factors_exact'])
        self.assertTrue(checks['manual_all_passed'])
        self.assertEqual(checks['reference_60d_labels_exact'],47411)
        # Independent rank recomputation across the complete stock panel for a real date.
        day=panel.loc[panel.prediction_date.eq('2024-06-03') & panel.forward_return_60.notna()]
        expected=2*(day.forward_return_60.rank(method='average')-1)/(len(day)-1)-1
        np.testing.assert_allclose(day.forward_rank_60,expected,rtol=0,atol=0)


if __name__=='__main__':
    unittest.main()
