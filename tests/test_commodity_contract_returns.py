"""Check that a switch uses the new contract's own prior close."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from data.commodity.reconstruct_contract_returns import SOURCES, reconstruct


class ContractReturnTest(unittest.TestCase):
    def test_switch_return_and_missing_prior_close(self):
        days = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for commodity, (exchange, variety) in SOURCES.items():
                price_dir = root / "prices"
                price_dir.mkdir(exist_ok=True)
                pd.DataFrame({"trade_date": days, "raw_price": [100, 105, 110]}).to_parquet(
                    price_dir / f"{commodity}.parquet")
                folder = root / "raw" / "exchange_contracts" / exchange.lower()
                folder.mkdir(parents=True, exist_ok=True)
                old, new = f"{variety}2005", f"{variety}2009"
                rows = []
                for day, old_close, new_close, old_volume, new_volume in zip(
                    days, [100, 105, 110], [200, 220, 230], [100, 50, 30], [80, 150, 160]
                ):
                    rows.append({"date": day, "symbol": old, "variety": variety,
                                 "close": old_close, "volume": old_volume, "open_interest": 100,
                                 "settle": old_close, "pre_settle": old_close})
                    if not (commodity == "gold" and day == days[0]):
                        rows.append({"date": day, "symbol": new, "variety": variety,
                                     "close": new_close, "volume": new_volume, "open_interest": 100,
                                     "settle": new_close, "pre_settle": new_close})
                if exchange == "DCE":
                    for symbol in (old, new):
                        frame = pd.DataFrame([row for row in rows if row["symbol"] == symbol])
                        frame = frame.drop(columns=["symbol", "variety", "open_interest", "pre_settle"])
                        frame["hold"] = 100
                        frame.to_parquet(folder / f"{symbol}.parquet")
                else:
                    pd.DataFrame(rows).to_parquet(folder / f"{commodity}.parquet")
            result = reconstruct(root, required_calendar=days)
            self.assertEqual(result["status"], "constructed_provisional", result)
            returns = pd.read_parquet(root / "continuous_returns.parquet")
            copper = returns.loc[returns.commodity.eq("copper") & returns.trade_date.eq(days[1])].iloc[0]
            self.assertEqual(copper.symbol, "CU2009")
            self.assertAlmostEqual(copper.return_1d, 0.1)
            gold = returns.loc[returns.commodity.eq("gold") & returns.trade_date.eq(days[1])].iloc[0]
            self.assertTrue(pd.isna(gold.return_1d))
            self.assertEqual(gold.missing_reason, "new_contract_previous_close_missing")
            aligned = pd.read_parquet(root / "commodity_features_rollover_fixed.parquet")
            copper_next = aligned.loc[aligned.commodity.eq("copper") & aligned.trade_date.eq(days[2])].iloc[0]
            self.assertAlmostEqual(copper_next.commodity_return_1d, 0.1)


if __name__ == "__main__":
    unittest.main()
