import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from data.commodity.dataset import CommodityRankingDataset
from data.commodity.factor_v2 import FACTOR_COLUMNS, _factor_for_stock
from data.commodity.factor_v2_preprocessing import FactorV2Preprocessor


class FactorV2Tests(unittest.TestCase):
    def test_momentum_uses_only_past_adjusted_prices(self):
        dates = pd.bdate_range("2020-01-01", periods=260)
        bar = pd.DataFrame({"ticker": "000001.SZ", "trade_date": dates,
                            "close": np.arange(1, 261, dtype=float), "trade_status": 1,
                            "amount_cny": 1e8, "turnover": 0.01})
        val = pd.DataFrame({"trade_date": dates, "pb_mrq": 1.0, "pe_ttm": 10.0,
                            "ps_ttm": 2.0, "pcf_ncf_ttm": 5.0})
        val.loc[1, "pe_ttm"] = 20.0
        adjustment = pd.DataFrame({"effective_date": [dates[0]], "backward_factor": [1.0]})
        result = _factor_for_stock(bar, val, adjustment, dates)
        self.assertTrue(np.isnan(result.pe_ttm.iloc[0]))
        self.assertEqual(result.pe_ttm.iloc[1], 10.0)
        self.assertEqual(result.pe_ttm.iloc[2], 20.0)
        self.assertAlmostEqual(result.momentum_120d.iloc[252], 253 / 133 - 1)
        self.assertAlmostEqual(result.reversal_5d.iloc[252], -(253 / 248 - 1))
        self.assertAlmostEqual(result.momentum_12_1.iloc[252], 233 / 1 - 1)
        self.assertTrue(np.isnan(result.momentum_12_1.iloc[251]))

    def test_missing_and_zero_amount_keep_mask(self):
        dates = pd.bdate_range("2020-01-01", periods=30)
        bar = pd.DataFrame({"ticker": "000001.SZ", "trade_date": dates,
                            "close": np.arange(1, 31, dtype=float), "trade_status": 1,
                            "amount_cny": [0.0] + [1e8] * 29, "turnover": 0.01})
        val = pd.DataFrame({"trade_date": dates, "pb_mrq": -1.0, "pe_ttm": -1.0,
                            "ps_ttm": 2.0, "pcf_ncf_ttm": 0.0})
        adjustment = pd.DataFrame({"effective_date": [dates[0]], "backward_factor": [1.0]})
        result = _factor_for_stock(bar, val, adjustment, dates)
        self.assertTrue(result.pb_mrq.isna().all())
        self.assertTrue(result.pe_ttm.isna().all())
        self.assertTrue(result.pcf_ncf_ttm.isna().all())
        self.assertTrue(np.isnan(result.amihud_20d.iloc[19]))

    def test_scaler_fits_train_and_preserves_mask(self):
        dates = pd.to_datetime(["2023-12-28", "2023-12-29", "2024-01-02"])
        frame = pd.DataFrame({"trade_date": dates, "x": [1.0, 3.0, 10000.0], "y": [np.nan, 2.0, 999.0]})
        scaler = FactorV2Preprocessor.fit(frame, ["x", "y"], "2023-01-01", "2023-12-31")
        self.assertLess(scaler.upper[0], 10)
        value, mask = scaler.transform(frame[["x", "y"]].to_numpy())
        self.assertFalse(mask[0, 1])
        self.assertEqual(value[0, 1], 0)
        self.assertTrue(np.isfinite(value).all())

    def test_real_v1_and_v2_dataset(self):
        root = Path("data/commodity/factor_v2")
        if not (root / "factor_feature_manifest.json").exists():
            self.skipTest("Factor V2 local data not built")
        manifest = json.loads((root / "factor_feature_manifest.json").read_text())
        self.assertEqual(tuple(manifest["factor_columns"]), FACTOR_COLUMNS)
        v1 = CommodityRankingDataset(commodity="copper", split="train")
        v2 = CommodityRankingDataset(commodity="copper", split="train", factor_version="v2")
        self.assertEqual(tuple(v1[0]["factor_x"].shape), (4,))
        self.assertEqual(tuple(v2[0]["factor_x"].shape), (len(FACTOR_COLUMNS),))
        self.assertEqual(tuple(v2[0]["features"].shape), (60, 28))
        batch = next(iter(DataLoader(v2, batch_size=8)))
        self.assertFalse(batch["factor_x"].isnan().any())
        self.assertFalse(batch["factor_x"].isinf().any())
        self.assertEqual(batch["factor_mask"].shape, batch["factor_x"].shape)
        # Optional factor gaps must not remove the corresponding label anchor.
        v2_ids = {(s[0], s[4]) for s in v2.samples}
        self.assertTrue({(s[0], s[4]) for s in v1.samples}.issubset(v2_ids))


if __name__ == "__main__":
    unittest.main()
