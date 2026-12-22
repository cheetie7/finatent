import unittest
import numpy as np
import pandas as pd
from data.commodity.exposure_single_factor_analysis import (
    OUTPUT, bh_fdr, correlation, cross_section, fixed_dates, nw_hac, quintiles,
)


class SingleFactorStatisticsTests(unittest.TestCase):
    def test_rank_ties_and_factor_specific_missingness(self):
        frame=pd.DataFrame({'factor':[1,1,2,3,np.nan], 'forward_return_60':[1,2,2,4,100], 'other':[np.nan]*5})
        row,x,y=cross_section(frame,'factor',minimum=4)
        self.assertEqual(row['valid_stocks'],4)
        self.assertAlmostEqual(row['RankIC'],correlation(pd.Series(x).rank(method='average'),pd.Series(y).rank(method='average')))
        self.assertEqual(cross_section(frame,'factor',minimum=5)[0]['ic_status'],'insufficient_stocks')
        frame['factor']=1
        self.assertTrue(np.isnan(cross_section(frame,'factor',minimum=4)[0]['RankIC']))

    def test_quintiles_never_split_ties(self):
        x=np.repeat(np.arange(5),[4,5,4,4,3]);y=x*.1
        row=quintiles(x,y,20)
        self.assertEqual(row['group_status'],'ok')
        self.assertAlmostEqual(row['Q5_minus_Q1'],.4)
        self.assertEqual(sum(row[f'Q{i}_stocks'] for i in range(1,6)),20)
        self.assertEqual(quintiles(np.repeat([1,2],10),y,20)['group_status'],'fewer_than_five_unique_values')
        self.assertEqual(quintiles(np.r_[np.zeros(16),[1,2,3,4]],y,20)['group_status'],'collapsed_or_empty_quantile_bins')

    def test_hac_actual_calendar_gaps_and_fdr(self):
        sessions=pd.bdate_range('2022-01-03',periods=8).as_unit('ns')
        positions=np.array([0,1,3,4,7]);values=np.array([.3,.1,-.2,.4,.2]);residual=values-values.mean();lag=2
        expected=np.dot(residual,residual)
        for i in range(len(values)):
            for j in range(i):
                distance=positions[i]-positions[j]
                if distance<=lag:expected+=2*(1-distance/(lag+1))*residual[i]*residual[j]
        row=nw_hac(values,sessions[positions],sessions,lag=lag)
        self.assertAlmostEqual(row['NW_SE'],np.sqrt(expected)/len(values))
        self.assertAlmostEqual(row['NW_t'],values.mean()/row['NW_SE'])
        np.testing.assert_allclose(bh_fdr([.01,.04,.03,np.nan]),[.03,.04,.04,np.nan],equal_nan=True)
        self.assertTrue(np.isnan(nw_hac([.1,.2],sessions[:2],sessions,lag=2)['NW_t']))

    def test_nonoverlap_from_market_calendar(self):
        sessions=pd.bdate_range('2021-01-01','2024-12-31').as_unit('ns')
        for period,end in [('Discovery','2023-12-31'),('Validation','2024-12-31')]:
            dates=fixed_dates(sessions,period);positions=sessions.get_indexer(dates)
            self.assertTrue((np.diff(positions)==60).all())
            self.assertTrue((sessions[positions+60]<=end).all())

    def test_saved_analysis_scope(self):
        import json
        d=json.loads((OUTPUT/'analysis_audit.json').read_text());self.assertFalse(d['2025_labels_loaded'])
        self.assertEqual(d['stock_count'],49);self.assertEqual(d['stock_date_samples'],40591)
        a=pd.read_csv(OUTPUT/'factor_ic_summary.csv');self.assertEqual(len(a),112)
        self.assertEqual(set(a.query("sampling=='nonoverlapping' and period=='Discovery'").total_dates),{12})
        self.assertEqual(set(a.query("sampling=='nonoverlapping' and period=='Validation'").total_dates),{4})
        c=pd.read_csv(OUTPUT/'commodity_ic_summary.csv');self.assertTrue(c[c.commodity.isin(['brent','crude_sc','natural_gas'])].Mean_RankIC.isna().all())
        self.assertEqual(len(c),160)


if __name__=='__main__':unittest.main()
