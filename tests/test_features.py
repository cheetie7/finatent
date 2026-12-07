import unittest

import numpy as np
import pandas as pd

from data.pipeline.build_features import FEATURES, TS_COLUMNS, apply_scaling, fit_scaling
from data.pipeline.factors import FACTORS, financial_features, stock_features
from data.pipeline.industry_features import INDUSTRY, industry_features, join_industry, membership_for_dates
from data.pipeline.labels import make_labels
from data.pipeline.market_features import MARKET, market_features


class FeatureTests(unittest.TestCase):
    def test_twenty_factor_formulas(self):
        sessions = pd.bdate_range("2022-01-01", periods=130)
        path = np.r_[np.full(120, 100.0), np.full(10, 80.0)]
        stock = pd.DataFrame({
            "close": path, "preclose": np.r_[100, path[:-1]],
            "high": path + 2, "low": path - 2, "volume_shares": np.arange(1, 131),
            "amount_cny": 1e6, "turnover": 0.02, "pe_ttm": 12, "pb_mrq": 1.1,
            "ps_ttm": 2.3, "market_cap_cny": 1e8,
        }, index=sessions)
        # The reference close can differ on an ex-right day.
        stock.loc[sessions[-1], "preclose"] = 40
        actual = stock_features(stock)
        expected_returns = stock["close"] / stock["preclose"] - 1
        for window in (5, 20, 60, 120):
            self.assertAlmostEqual(actual[f"momentum_{window}d"].iloc[-1],
                                   (1 + expected_returns.iloc[-window:]).prod() - 1)
        for window in (20, 60):
            self.assertAlmostEqual(actual[f"volatility_{window}d"].iloc[-1],
                                   expected_returns.iloc[-window:].std())
        self.assertAlmostEqual(actual["max_drawdown_60d"].iloc[-1], 0.2)
        self.assertAlmostEqual(actual["turnover_mean_20d"].iloc[-1], .02)
        self.assertAlmostEqual(actual["volume_ratio_20d"].iloc[-1], 128 / 120.5)
        self.assertAlmostEqual(actual["amihud_20d"].iloc[-1], 1.2 / 20 / 1e6)
        self.assertEqual(actual.iloc[-1][["pe_ttm", "pb", "ps_ttm"]].tolist(), [12, 1.1, 2.3])
        self.assertAlmostEqual(actual["log_market_cap"].iloc[-1], np.log(1e8))
        self.assertAlmostEqual(actual["high_low_range"].iloc[-1], 4 / 80)
        stock.loc[sessions[-1], "pe_ttm"] = -4
        stock.loc[sessions[-2], "volume_shares"] = 0
        self.assertTrue(pd.isna(stock_features(stock)["pe_ttm"].iloc[-1]))
        self.assertEqual(stock_features(stock, negative_pe="keep")["pe_ttm"].iloc[-1], -4)
        self.assertTrue(pd.isna(stock_features(stock)["volume_change"].iloc[-1]))

    def test_pit_quality_and_growth_use_disclosed_comparable_periods(self):
        dates = pd.bdate_range("2024-07-22", "2024-09-02")
        keys = ["report_period", "announcement_date", "available_from"]
        profit = pd.DataFrame([
            ["2024-06-30", "2024-07-23", "2024-07-24", .12, .41],
            ["2024-06-30", "2024-08-01", None, .50, .89],
            ["2024-03-31", "2024-08-01", "2024-08-02", .09, .30],
        ], columns=keys + ["roeAvg", "gpMargin"])
        growth = pd.DataFrame([["2024-06-30", "2024-07-23", "2024-07-24", .17]],
                              columns=keys + ["YOYPNI"])
        statements = pd.DataFrame([
            ["2023-06-30", "2023-08-01", "2023-08-02", "YTD", .07, 100, 20, 13],
            ["2024-06-30", "2024-07-23", "2024-07-24", "single_quarter", .90, 999, 999, 999],
            ["2024-06-30", "2024-08-01", "2024-08-02", "YTD", .11, 130, 25, 40],
            ["2023-06-30", "2024-08-29", "2024-08-30", "YTD", .07, 110, 20, 13],
        ], columns=keys + ["period_basis", "roic", "revenue_ytd_cny",
                          "net_income_parent_ytd_cny", "cfo_ytd_cny"])
        result = financial_features(dates, profit, growth, statements)
        self.assertTrue(result.loc["2024-07-23", ["roe", "gross_margin", "net_income_yoy"]].isna().all())
        self.assertEqual(result.loc["2024-07-24", "net_income_yoy"], .17)
        self.assertEqual(result.loc["2024-08-02"].tolist(), [.12, .11, .41, 1.6, .3, .25])
        self.assertAlmostEqual(result.loc["2024-08-30", "revenue_yoy"], 20 / 110)

    def test_industry_and_market_use_session_offsets(self):
        dates = pd.bdate_range("2024-01-01", periods=80, name="trade_date")
        idx = pd.DataFrame({"trade_date": dates, "index_code": "801080.SI",
                            "close": np.arange(100, 180, dtype=float)}).drop(index=58)
        history = pd.DataFrame({
            "ticker": ["A", "A"], "taxonomy_version": ["SW2014", "SW2021"],
            "valid_from": [dates[0], dates[2]], "valid_to": [dates[2], dates[79]],
            "sw_l1_code": ["801080", "801080"],
        })
        codes = membership_for_dates(["A"], dates, history)["A"]
        self.assertTrue(codes.iloc[:2].isna().all())
        self.assertTrue(pd.isna(codes.iloc[-1]))
        _, industries = industry_features(dates, idx, 1e-12)
        result = join_industry(codes, industries)
        self.assertEqual(tuple(result), INDUSTRY)
        self.assertTrue(pd.isna(result.iloc[78]["industry_return_20d"]))
        self.assertAlmostEqual(result.iloc[77]["industry_return_60d"], 177 / 117 - 1)
        bars = pd.concat([idx.assign(turnover=.02, trade_status=1),
                          idx.assign(turnover=.04, trade_status=1)])
        benchmark = idx.assign(turnover=.05)
        market, meta = market_features(dates, bars, 1e-12, benchmark)
        self.assertEqual(tuple(market), MARKET)
        self.assertAlmostEqual(market.iloc[40]["market_return_20d"], 140 / 120 - 1)
        self.assertAlmostEqual(market.iloc[40]["market_volatility_20d"],
                               (idx["close"] / idx["close"].shift() - 1).iloc[21:41].std())
        self.assertAlmostEqual(market.iloc[40]["market_turnover_20d"], .05)
        self.assertEqual(meta["turnover_policy"], "csi800_index_turnover")
        proxy, _ = market_features(dates, bars, 1e-12)
        self.assertAlmostEqual(proxy.iloc[40]["market_turnover_20d"], .03)
        self.assertTrue(proxy.iloc[65].isna().all())

    def test_forward_label_and_split_boundaries(self):
        dates = pd.bdate_range("2023-01-02", "2025-12-31", name="trade_date")
        stock = pd.DataFrame({"close": 100.0, "trade_status": 1}, index=dates)
        returns = pd.Series(.01, index=dates)
        codes = pd.Series("801080", index=dates, dtype="string")
        industries = pd.DataFrame({"801080": 100 * 1.002 ** np.arange(len(dates))}, index=dates)
        labels, splits = make_labels(stock, returns, codes, industries)
        date = pd.Timestamp("2024-01-10")
        self.assertEqual(labels.loc[date, "target_end_date"], dates[dates.get_loc(date) + 20])
        self.assertAlmostEqual(labels.loc[date, "label"], 1.01 ** 20 - 1.002 ** 20)
        for day in ("2023-12-29", "2024-12-31", "2025-12-31"):
            self.assertTrue(pd.isna(labels.loc[day, "label"]))
            self.assertFalse(splits.loc[day, "eligible"])
        industries.loc[labels.loc[date, "target_end_date"], "801080"] = np.nan
        labels, splits = make_labels(stock, returns, codes, industries)
        self.assertTrue(pd.isna(labels.loc[date, "label"]))
        self.assertEqual(splits.loc[date, "reason"], "missing_industry_price")

    def test_order_and_train_only_scaling(self):
        self.assertEqual((len(TS_COLUMNS), len(FACTORS), len(INDUSTRY), len(MARKET)), (8, 20, 8, 3))
        self.assertEqual(len(set(FEATURES)), 39)
        values = pd.DataFrame({name: [1., 2., 3., 1e100, np.inf] for name in FEATURES})
        values["roe"] = np.nan
        fit = [True, True, True, False, False]
        params = fit_scaling(values, fit, .01, .99)
        result = apply_scaling(values, params)
        self.assertEqual(tuple(result), FEATURES)
        self.assertTrue(result["roe"].isna().all())
        self.assertTrue(result.iloc[-1].isna().all())
        self.assertEqual(result.iloc[2]["pb"], result.iloc[3]["pb"])
        values.loc[3] = -1e100
        self.assertEqual(params, fit_scaling(values, fit, .01, .99))


if __name__ == "__main__":
    unittest.main()
