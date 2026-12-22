import json
import unittest
from pathlib import Path

import pandas as pd

from data.commodity.fundamental_availability_audit import _candidate_coverage, _quarter_sequences


class FundamentalAvailabilityAuditTests(unittest.TestCase):
    def test_four_quarters_require_disclosure_before_prediction(self):
        quarters = pd.to_datetime(["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31"])
        frame = pd.DataFrame({"ticker": "000001.SZ", "report_period": quarters,
                              "qid": [2023 * 4 + q for q in range(1, 5)]})
        for prefix in ("f", "c", "i", "b"):
            frame[f"{prefix}.available_from"] = pd.to_datetime(["2023-05-01", "2023-08-01", "2023-11-01", "2024-04-01"])
        labels = pd.DataFrame({"ticker": ["000001.SZ", "000001.SZ"],
                               "commodity": ["gold", "gold"], "split": ["train", "validation"],
                               "trade_date": pd.to_datetime(["2023-12-29", "2024-04-02"])})
        rows, stats = _quarter_sequences(frame, labels, "2025-12-31")
        self.assertEqual(rows.visible_quarters.tolist(), [3, 4])
        self.assertEqual(rows.four_consecutive.tolist(), [False, True])
        self.assertEqual(sum(x["with_four_consecutive"] for x in stats), 1)

    def test_quarterly_flow_requires_previous_quarter(self):
        frame = pd.DataFrame({"ticker": "000001.SZ", "qid": [2020 * 4 + 1, 2020 * 4 + 2],
                              "report_period": pd.to_datetime(["2020-03-31", "2020-06-30"]),
                              "c.cfo_ytd_cny": [1.0, 3.0],
                              "c.available_from": pd.to_datetime(["2020-05-01", "2026-01-01"])})
        result = _candidate_coverage(frame, "2020-01-01", "2025-12-31")["operating_cash_flow"]
        self.assertEqual(result["raw_valid_rows"], 2)
        self.assertEqual(result["pit_valid_rows"], 1)

    def test_real_audit_records_revision_blocker(self):
        path = Path("data/commodity/fundamental_audit/fundamental_feature_manifest.json")
        if not path.exists():
            self.skipTest("Local Fundamental audit has not been run")
        report = json.loads(path.read_text())
        self.assertEqual(report["tables"]["income_statement"]["available_by_report_year"]["2025"], 0)
        self.assertEqual(report["tables"]["business_segments"]["availability_rows"], 0)
        self.assertEqual(report["commodity_exposure"]["mapping_revenue_share_rows"], 0)


if __name__ == "__main__":
    unittest.main()
