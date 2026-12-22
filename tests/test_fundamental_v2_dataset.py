import unittest
import numpy as np
import pandas as pd
from data.commodity.fundamental_v2_dataset import (
    DEFAULT_ROOT, FundamentalV2Dataset, RAW_FIELDS, build_fundamental_windows, fundamental_values)

class FundamentalV2DatasetTests(unittest.TestCase):
    def test_ratios_match_v1_and_invalid_denominator(self):
        np.testing.assert_allclose(fundamental_values([.1,100,60,20,50,100,40,20,10]),
                                   [.1,.4,.2,.5,2,.5])
        x=fundamental_values([.1,0,60,20,-50,100,40,0,10])
        self.assertTrue(np.isnan(x[1:]).all())

    def test_revision_and_contiguous_slots(self):
        events=pd.DataFrame([
            ["A","2020-03-31","roe",.1,"2020-04-29","2020-04-30","a"],
            ["A","2020-09-30","roe",.2,"2020-10-29","2020-10-30","b"],
            ["A","2020-09-30","roe",np.nan,"2021-02-01","2021-02-02","c"],
            ["A","2020-12-31","roe",np.nan,"2021-03-01","2021-03-02","d"],
        ],columns=["ticker","report_period","field","value","announcement_date","available_from","version_id"])
        for col in ("report_period","announcement_date","available_from"):
            events[col]=pd.to_datetime(events[col])
        anchors=pd.DataFrame({"ticker":["A"]*4,"trade_date":pd.to_datetime(
            ["2021-02-01","2021-02-02","2021-03-01","2021-03-02"])})
        w=build_fundamental_windows(anchors,events)
        self.assertEqual(w["periods"][0].tolist(),[20191231,20200331,20200630,20200930])
        self.assertAlmostEqual(w["raw"][0,-1,0],.2)
        self.assertTrue(np.isnan(w["raw"][1,-1,0]))
        self.assertEqual(w["source_ids"][1,-1,0],2)
        self.assertEqual(w["periods"][-1].tolist(),[20200331,20200630,20200930,20201231])
        self.assertTrue(np.isnan(w["raw"][-1,-1]).all())
        self.assertAlmostEqual(w["raw"][-1,0,0],.1)

    @unittest.skipUnless((DEFAULT_ROOT/"manifest.json").exists(),"V2 dataset is not built")
    def test_real_reader(self):
        dataset=FundamentalV2Dataset(commodity="copper",split="test")
        self.assertGreater(len(dataset),0)
        x=dataset[0]
        self.assertEqual(tuple(x["fundamental_x"].shape),(4,6))
        self.assertEqual(tuple(x["commodity_x"].shape),(60,4))
        self.assertEqual(tuple(x["stock_x"].shape),(60,6))
        self.assertEqual(tuple(x["factor_x"].shape),(12,))
        self.assertTrue((x["fundamental_x"][~x["fundamental_mask"]]==0).all())
        self.assertTrue(x["fundamental_x"].isfinite().all())
        self.assertLessEqual(pd.Timestamp(x["target_end_date"]),pd.Timestamp("2025-12-31"))
