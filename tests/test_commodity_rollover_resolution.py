"""Regression checks for the audited rollover reconstruction artifacts."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


ROOT = Path("data/commodity")
AUDIT = ROOT / "issue_resolution"


@unittest.skipUnless((AUDIT / "commodity_rollover_issue_resolution.json").exists(), "local rollover audit absent")
class RolloverResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((AUDIT / "commodity_rollover_issue_resolution.json").read_text())
        cls.returns = pd.read_parquet(AUDIT / "continuous_returns.parquet")

    def test_official_coverage_and_provenance(self):
        for commodity, item in self.manifest["coverage"].items():
            self.assertEqual(item["expected_calendar_days"], 1455)
            if commodity == "coking_coal":
                self.assertEqual(item["official_calendar_days"], 0)
                self.assertEqual(item["selected_source"], "sina_single_contract_fallback")
            else:
                self.assertEqual(item["official_calendar_days"], 1455)
                self.assertEqual(item["selected_source"], "official_domain_daily_report")
        selected = pd.read_parquet(AUDIT / "selected_contract_rows.parquet")
        for commodity in ("copper", "crude_sc", "gold", "lead", "zinc"):
            group = selected.loc[selected.commodity.eq(commodity)]
            self.assertTrue(group.source_url.notna().all())
            self.assertTrue(group.source_sha256.notna().all())
        self.assertTrue(selected.loc[selected.commodity.eq("coking_coal"), "source_url"].isna().all())

    def test_adjusted_expiry_comes_from_official_parameters(self):
        dates = pd.read_parquet(AUDIT / "contract_last_trading_dates.parquet")
        for contract, expected in (("SC2002", "2020-01-16"), ("CU2102", "2021-02-05")):
            item = dates.loc[dates.contract.eq(contract)].iloc[0]
            self.assertEqual(item.last_trading_date, pd.Timestamp(expected))
            self.assertEqual(item.official_parameter_expiry, pd.Timestamp(expected))
            self.assertEqual(item.last_trading_date_status, "official_parameter_and_last_report_match")

    def test_same_contract_returns_and_compounding(self):
        rows = self.returns.loc[self.returns.trade_date.between("2020-01-01", "2025-12-31")]
        good = rows.same_contract_previous_close.notna()
        self.assertTrue(np.allclose(rows.loc[good, "return_1d"],
                                    rows.loc[good, "close"] / rows.loc[good, "same_contract_previous_close"] - 1))
        features = pd.read_parquet(AUDIT / "commodity_features_unaligned_audit.parquet")
        for commodity in ("coking_coal", "crude_sc"):
            sequence = features.loc[features.commodity.eq(commodity)].sort_values("trade_date").reset_index(drop=True)
            position = 120
            for window in (20, 60):
                observed = sequence.loc[position, f"commodity_return_{window}d"]
                expected = np.prod(1 + sequence.loc[position - window + 1:position, "return_1d"].to_numpy()) - 1
                self.assertAlmostEqual(observed, expected, places=12)

    def test_five_reverse_events_and_no_prediction_lookahead(self):
        reverse = pd.read_parquet(AUDIT / "five_reverse_switch_review.parquet")
        self.assertEqual(reverse.groupby("commodity").size().to_dict(), {"coking_coal": 3, "crude_sc": 2})
        aligned = pd.read_parquet(AUDIT / "commodity_features_rollover_fixed.parquet")
        self.assertEqual(len(aligned), 6 * 1455)
        self.assertTrue(aligned.source_trade_date.lt(aligned.trade_date).all())
        self.assertEqual(list(aligned.columns[-4:]), ["commodity_return_1d", "commodity_return_20d",
                                                     "commodity_return_60d", "commodity_volatility_20d"])

    def test_previous_day_volume_rule_uses_previous_quotes(self):
        choices = pd.read_parquet(AUDIT / "rule_daily_choices.parquet")
        contracts = pd.read_parquet(AUDIT / "selected_contract_rows.parquet")
        row = choices.loc[choices.selection_rule.eq("B") & choices.commodity.eq("coking_coal") &
                          choices.trade_date.eq(pd.Timestamp("2020-04-02"))].iloc[0]
        today = contracts.loc[contracts.commodity.eq("coking_coal") &
                              contracts.trade_date.eq(row.trade_date) & contracts.close.gt(0) &
                              contracts.volume.gt(0) & contracts.open_interest.ge(0)]
        prior = contracts.loc[contracts.commodity.eq("coking_coal") &
                              contracts.trade_date.eq(row.previous_date), ["symbol", "volume", "open_interest"]]
        candidates = today.merge(prior, on="symbol", suffixes=("", "_prior"))
        winner = candidates.sort_values(["volume_prior", "open_interest_prior", "symbol"],
                                        ascending=[False, False, True]).iloc[0].symbol
        self.assertEqual(row.symbol, winner)

    def test_prior_artifacts_and_labels_unchanged(self):
        for name, expected in self.manifest["old_artifact_sha256"].items():
            digest = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            self.assertEqual(digest, expected, name)


if __name__ == "__main__":
    unittest.main()
