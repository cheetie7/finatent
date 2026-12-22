import json
import unittest
import numpy as np
import pandas as pd
from data.commodity.exposure_lightgbm_failure_diagnostics import (OUTPUT, psi_edges, bin_counts, psi_value, rank_decomposition, MODELS)


class FailureDiagnosticTests(unittest.TestCase):
    def test_fixed_psi_bins_duplicate_points_and_missing(self):
        train=np.array([0,0,0,1,1,2,np.nan],float);edges=psi_edges(train);base=bin_counts(train,edges)
        self.assertTrue(np.diff(edges).min()>0)
        self.assertEqual(base.sum(),len(train));self.assertEqual(base[-1],1)
        self.assertAlmostEqual(psi_value(base,base),0)
        self.assertGreater(psi_value(base,bin_counts(np.array([0,1,np.nan,np.nan,np.nan]),edges)),0)
        const=psi_edges(np.ones(5));counts=bin_counts(np.array([.5,1,2,np.nan]),const)
        np.testing.assert_array_equal(counts,[1,1,1,1])

    def test_exact_between_within_rank_covariance_decomposition(self):
        frame=pd.DataFrame({'prediction_date':[pd.Timestamp('2025-01-03')]*4,'group':['a','a','b','b'],'actual_rank':[0.,1.,2.,3.]})
        for m in MODELS:frame[f'{m}_rank']=[2.,3.,0.,1.]
        result=rank_decomposition(frame,2025)
        np.testing.assert_allclose(result.total_RankIC,-.6)
        np.testing.assert_allclose(result.between_RankIC_contribution,-.8)
        np.testing.assert_allclose(result.within_RankIC_contribution,.2)

    def test_saved_diagnostics_scope_and_recomputed_leave_one_out(self):
        a=json.loads((OUTPUT/'diagnostic_audit.json').read_text());self.assertTrue(a['no_model_training'])
        f=pd.read_csv(OUTPUT/'annual_factor_rankic.csv');self.assertEqual(len(f),29);self.assertTrue(f['2025_valid_dates'].eq(183).all())
        table=pd.read_csv(OUTPUT/'leave_one_out.csv');self.assertEqual(len(table),147)
        self.assertEqual(table.removed_stock.nunique(),49)
        self.assertTrue(table[table.removed_stock.eq('600403.SH')].Top5_excess.lt(0).all())
        c=pd.read_csv(OUTPUT/'rank_decomposition_summary.csv');np.testing.assert_allclose(c.between_RankIC_contribution+c.within_RankIC_contribution,c.total_RankIC,atol=1e-12)


if __name__=='__main__':unittest.main()
