import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.commodity.dataset import CommodityRankingDataset
from data.commodity.fundamental_dataset import FundamentalV1Dataset, FourBranchCommodityDataset
from data.commodity.fundamental_v1 import FEATURE_COLUMNS, _fit_train_scaler, _ratio, single_quarter_from_ytd


ROOT = Path("data/commodity/fundamental_v1")


class FundamentalV1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT / "fundamental_feature_manifest.json").exists():
            raise unittest.SkipTest("Fundamental V1 data not built")
        cls.reports = pd.read_parquet(ROOT / "fundamental_v1.parquet")
        cls.versions = pd.read_parquet(ROOT / "fundamental_version_audit.parquet")
        cls.manifest = json.loads((ROOT / "fundamental_feature_manifest.json").read_text())

    def test_original_2024_announcement_and_vendor_difference(self):
        row = self.reports.loc[self.reports.ticker.eq("000060.SZ") &
                               self.reports.report_period.eq(pd.Timestamp("2024-12-31"))].iloc[0]
        self.assertEqual(row.roe_ytd_pit_status, "original_pdf_value_verified")
        self.assertEqual(row.roe_ytd_available_from, pd.Timestamp("2025-04-16"))
        self.assertTrue(pd.isna(row.net_margin_parent_ytd_available_from))
        revenue = self.versions.loc[self.versions.ticker.eq("000060.SZ") &
                                    self.versions.report_period.eq(pd.Timestamp("2024-12-31")) &
                                    self.versions.field.eq("revenue")].iloc[0]
        self.assertEqual(revenue.verification_status, "original_value_extracted_vendor_differs")
        self.assertGreater(abs(revenue.original_value - revenue.current_vendor_value), 1e9)
        self.assertTrue(revenue.source_sha256)

    def test_2025_original_quarterly_matches_and_differences(self):
        rows = self.versions.loc[self.versions.report_period.dt.year.eq(2025)]
        self.assertGreater(int(rows.verification_status.eq("original_value_verified").sum()), 0)
        q1 = self.reports.loc[self.reports.ticker.eq("000060.SZ") &
                              self.reports.report_period.eq(pd.Timestamp("2025-03-31"))].iloc[0]
        self.assertEqual(q1.roe_ytd_available_from, pd.Timestamp("2025-05-06"))
        self.assertEqual(q1.roe_ytd_pit_status, "original_pdf_value_verified")
        self.assertTrue(pd.isna(q1.gross_margin_ytd_available_from) or
                        q1.gross_margin_ytd_available_from > pd.Timestamp("2025-12-31"))
        mismatch = rows.loc[rows.ticker.eq("000060.SZ") & rows.report_period.eq(pd.Timestamp("2025-03-31")) &
                            rows.field.eq("revenue")].iloc[0]
        self.assertEqual(mismatch.verification_status, "original_value_extracted_vendor_differs")
        self.assertGreater(abs(mismatch.original_value - mismatch.current_vendor_value), 1e8)
        q3 = self.reports.loc[self.reports.ticker.eq("000060.SZ") &
                              self.reports.report_period.eq(pd.Timestamp("2025-09-30"))].iloc[0]
        self.assertEqual(q3.gross_margin_ytd_available_from, pd.Timestamp("2025-10-30"))
        self.assertEqual(q3.gross_margin_ytd_pit_status, "original_pdf_values_verified")
        self.assertTrue(rows.actual_first_available_date.isna().all())
        self.assertEqual(self.manifest["training_ready"], False)

    def test_ytd_differences_require_both_reports_and_same_basis(self):
        date = "2025-05-01"
        self.assertEqual(single_quarter_from_ytd(10, None, 1, "2025-04-20", None, date), 10)
        for quarter in (2, 3, 4):
            self.assertEqual(single_quarter_from_ytd(20, 7, quarter, "2025-04-20", "2025-04-22", date), 13)
            self.assertTrue(np.isnan(single_quarter_from_ytd(20, 7, quarter, "2025-04-20", "2025-05-02", date)))
            self.assertTrue(np.isnan(single_quarter_from_ytd(20, 7, quarter, "2025-04-20", "2025-04-22", date, False)))

    def test_invalid_denominator_and_period_end_ratios(self):
        self.assertTrue(np.isnan(_ratio(1, 0)[0]))
        self.assertTrue(np.isnan(_ratio(1, -1)[0]))
        source = pd.read_parquet("data/commodity/stock_inputs/balance_sheet.parquet")
        original = source.loc[source.ticker.eq("000060.SZ") & source.report_period.eq(pd.Timestamp("2024-12-31"))].iloc[0]
        row = self.reports.loc[self.reports.ticker.eq("000060.SZ") &
                               self.reports.report_period.eq(pd.Timestamp("2024-12-31"))].iloc[0]
        self.assertAlmostEqual(row.debt_ratio, original.TOTAL_LIABILITIES / original.TOTAL_ASSETS)
        self.assertAlmostEqual(row.cash_ratio, original.MONETARYFUNDS / original.TOTAL_CURRENT_LIAB)

    def test_train_only_scaler(self):
        frame = pd.DataFrame({"report_period": pd.to_datetime(["2023-09-30", "2023-12-31", "2024-03-31"]),
                              "roe_ytd": [0.1, 0.2, 1000.0],
                              "roe_ytd_available_from": pd.to_datetime(["2023-11-01", "2023-12-29", "2024-05-01"])})
        for column in FEATURE_COLUMNS[1:]:
            frame[column] = [1.0, 2.0, 1000.0]
            frame[column + "_available_from"] = frame.roe_ytd_available_from
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder:
            params = _fit_train_scaler(frame, "2020-01-01", "2023-12-31", Path(folder))
        self.assertEqual(params["roe_ytd"]["train_count"], 2)
        self.assertLess(params["roe_ytd"]["upper"], 1)

    def test_tensor_masks_no_future_and_frozen_branches(self):
        base = CommodityRankingDataset(commodity="copper", split="test", factor_version="v2")
        dataset = FundamentalV1Dataset(commodity="copper", split="test")
        self.assertEqual(len(base), len(dataset))
        for index in (0, len(dataset) // 2, len(dataset) - 1):
            old, new = base[index], dataset[index]
            self.assertEqual(new["fundamental_x"].shape, (4, 6))
            self.assertEqual(new["fundamental_quarter_mask"].shape, (4,))
            self.assertEqual(new["fundamental_mask"].shape, (4, 6))
            self.assertEqual(new["features"].shape, (60, 22))
            self.assertTrue(torch.equal(new["factor_x"], old["factor_x"]))
            self.assertTrue(torch.equal(new["stock_x"], old["stock_x"]))
            self.assertTrue(torch.equal(new["commodity_x"], old["commodity_x"]))
            self.assertEqual(new["return_60d"], old["return_60d"])
            self.assertTrue(torch.equal(new["fundamental_x"][~new["fundamental_mask"]],
                                        torch.zeros_like(new["fundamental_x"][~new["fundamental_mask"]])))
            self.assertFalse(torch.isfinite(new["fundamental_raw_x"][~new["fundamental_mask"]]).any())
            used = new["fundamental_available_from"][new["fundamental_quarter_mask"]]
            self.assertTrue((used <= int(new["trade_date"][:10].replace("-", ""))).all())
        batch = next(iter(DataLoader(dataset, batch_size=4)))
        self.assertEqual(batch["fundamental_x"].shape, (4, 4, 6))
        self.assertFalse(batch["fundamental_x"].isnan().any())

    def test_stock_coverage_and_frozen_hashes(self):
        self.assertEqual(self.reports.ticker.nunique(), 66)
        self.assertTrue(self.manifest["frozen_files_unchanged"])
        self.assertEqual(len({row["ticker"] for row in self.manifest["by_stock_split"]}), 49)

    def test_four_branch_train_scaler_is_applied_without_changing_keys(self):
        dataset = FourBranchCommodityDataset(commodity="copper", split="test")
        reference = FundamentalV1Dataset(commodity="copper", split="test")
        self.assertEqual(dataset.samples, reference.samples)
        self.assertEqual(dataset.base.factor_version, "v2")
        sample = dataset[10]
        original = reference[10]
        for branch in ("commodity", "stock"):
            self.assertTrue(torch.equal(sample[branch + "_raw_x"], original[branch + "_x"]))
            self.assertTrue(torch.equal(sample[branch + "_mask"], original[branch + "_mask"]))
            columns = dataset.base.branch_columns[branch]
            indices = [dataset.market_scaler.columns.index(column) for column in columns]
            expected = (original[branch + "_x"].numpy() - dataset.market_scaler.mean[indices]) / dataset.market_scaler.scale[indices]
            expected = np.where(original[branch + "_mask"].numpy(), expected, 0)
            np.testing.assert_allclose(sample[branch + "_x"].numpy(), expected, rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.equal(sample["factor_x"], original["factor_x"]))
        self.assertTrue(torch.equal(sample["fundamental_x"], original["fundamental_x"]))
        self.assertEqual(sample["return_60d"], original["return_60d"])
        with self.assertRaisesRegex(ValueError, "requires Factor V2"):
            FourBranchCommodityDataset(commodity="copper", factor_version="v1")


if __name__ == "__main__":
    unittest.main()
