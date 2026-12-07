import unittest

import pandas as pd

from data.pipeline.supplement import market_cap, timed_records
from data.pipeline.supplement_industry import aggregate


class SupplementalDataTests(unittest.TestCase):
    def test_version_update_controls_availability(self):
        dates = pd.DatetimeIndex(["2024-04-29", "2024-04-30", "2024-05-06", "2025-12-31"])
        reports = pd.DataFrame({
            "REPORT_DATE": ["2024-03-31", "2024-03-31", "2024-03-31"],
            "NOTICE_DATE": ["2024-04-28"] * 3,
            "UPDATE_DATE": ["2024-04-30", "2026-01-05", "2024-04-27"],
        })
        result = timed_records(reports, dates)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.iloc[0]["available_from"], pd.Timestamp("2024-05-06"))
        self.assertTrue(pd.isna(result.iloc[1]["available_from"]))

    def test_market_cap_requires_consistent_units(self):
        observations = pd.DataFrame({
            "数据日期": ["2025-01-02", "2025-01-03"],
            "总市值": [1000, 1],
            "总股本": [100, 100],
            "当日收盘价": [10, 10],
        })
        result = market_cap(observations, "000001.SZ")
        self.assertEqual(result["market_cap_cny"].tolist(), [1000])

    def test_industry_growth_uses_comparable_constituents_and_threshold(self):
        cohort = pd.DataFrame({"listed": pd.Timestamp("2020-01-01")}, index=["A", "B"])
        records = pd.DataFrame([
            ["A", "2023-06-30", 100, 20, 30, 10],
            ["B", "2023-06-30", 50, 5, 10, 5],
            ["A", "2024-06-30", 110, 22, 33, 12],
            ["B", "2024-06-30", 55, 6, None, 6],
            ["A", "2024-09-30", 180, 40, 54, 15],
        ], columns=["ticker", "report_period", "revenue", "net_income", "gross_profit", "roe_percent"])
        records["report_period"] = pd.to_datetime(records["report_period"])
        result = aggregate(records, cohort)
        self.assertAlmostEqual(result["industry_revenue_growth"], 0.1)
        self.assertAlmostEqual(result["industry_net_income_growth"], 0.12)
        self.assertAlmostEqual(result["industry_gross_margin"], 40 / 150)
        self.assertAlmostEqual(result["industry_roe"], 0.09)
        self.assertEqual(result["revenue_growth_report_period"], pd.Timestamp("2024-06-30"))
        self.assertEqual(result["gross_margin_report_period"], pd.Timestamp("2023-06-30"))
        self.assertEqual(result["revenue_growth_coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
