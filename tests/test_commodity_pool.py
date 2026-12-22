from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from data.commodity.loader import CommodityLoader


class CommodityPoolTests(unittest.TestCase):
    def test_stock_enters_on_disclosure_date(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame([{"ticker": "000001.SZ", "valid_from": "2025-04-20",
                           "valid_to": "2026-01-01"}]).to_parquet(root / "stock_pool.parquet")
            loader = CommodityLoader(root)
            self.assertTrue(loader.stock_pool(as_of="2025-04-19").empty)
            self.assertEqual(loader.stock_pool(as_of="2025-04-20").ticker.tolist(), ["000001.SZ"])
            self.assertTrue(loader.stock_pool(as_of="2026-01-01").empty)
