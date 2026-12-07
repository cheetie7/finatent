from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.historical.normalize import (
    ANCHOR, base_universe, financial, financial_as_of, industry_intervals,
)
from data.historical.providers import Request
from data.historical.storage import Cache, write_parquet


class FakeProvider:
    name = "fixture"
    version = "1"

    def __init__(self):
        self.calls = []

    def fetch(self, request):
        self.calls.append(request.endpoint)
        return pd.DataFrame({"endpoint": [request.endpoint]})


class HistoricalTests(unittest.TestCase):
    def test_cache_resume_keeps_endpoints_separate(self):
        with TemporaryDirectory() as directory:
            provider = FakeProvider()
            for _ in range(2):
                cache = Cache(Path(directory))
                for endpoint in ("csi300", "csi500"):
                    frame = cache.load(provider, Request("baseline", endpoint, {"date": str(ANCHOR)}))
                    self.assertEqual(frame.iloc[0]["endpoint"], endpoint)
            self.assertEqual(provider.calls, ["csi300", "csi500"])

    def test_fixed_pool_uses_end_of_2025_for_continuity(self):
        snapshots = pd.DataFrame([
            {"ticker": f"{i:06}.SZ", "index_code": "000300" if i < 300 else "000905",
             "snapshot_date": str(ANCHOR), "source_ref": "fixture"} for i in range(800)
        ])
        securities = pd.DataFrame([
            {"code": f"sz.{i:06}", "type": "1", "ipoDate": "2019-01-01",
             "outDate": "", "status": "1"} for i in range(800)
        ])
        securities.loc[:1, "status"] = "0"
        securities.loc[0, "outDate"] = "2025-12-31"
        securities.loc[1, "outDate"] = "2026-01-05"
        securities.loc[2, "ipoDate"] = ""
        _, pool = base_universe(snapshots, securities)
        self.assertEqual(pool.eligible.sum(), 798)
        self.assertTrue(pool.iloc[1].eligible)

    def test_industry_change_uses_dated_codes_and_preserves_missing_mapping(self):
        events = pd.DataFrame({
            "symbol": ["000001"] * 3, "start_date": ["2014-01-01", "2021-07-30", "2024-06-01"],
            "update_time": ["2014-01-01", "2021-07-30", "2024-06-01"],
            "industry_code": ["480101", "480301", "999999"], "source_ref": ["fixture"] * 3,
        })
        dictionary = pd.DataFrame({
            "source_industry_code": ["480101", "480301"], "taxonomy_version": ["SW2014", "SW2021"],
            "sw_l1_code": ["801780", "801780"], "sw_l1_name": ["银行", "银行"],
            "mapping_from": ["2014-01-01", "2021-07-30"], "mapping_to": ["2021-07-30", ""],
            "source_ref": ["fixture", "fixture"],
        })
        result = industry_intervals(events, dictionary)
        self.assertEqual(result.iloc[0]["valid_to"], date(2021, 7, 30))
        self.assertEqual(result.iloc[1]["taxonomy_version"], "SW2021")
        self.assertTrue(pd.isna(result.iloc[2]["sw_l1_code"]))

    def test_publication_and_revision_dates_control_availability(self):
        raw = pd.DataFrame({
            "code": ["sh.600000"] * 3,
            "statDate": ["2020-03-31", "2020-03-31", "2025-12-31"],
            "pubDate": ["2020-04-24", "2020-04-27", "2026-04-01"],
            "netProfit": ["1", "2", "3"],
        })
        calendar = [date(2020, 4, 24), date(2020, 4, 27), date(2020, 4, 28), date(2025, 12, 31)]
        unverified = pd.DataFrame(columns=["version_id", "source_ref"])
        output = financial(raw, "profit", calendar, unverified)
        self.assertTrue(output.available_from.isna().all())
        verified = output[["version_id"]].assign(source_ref="dated filing")
        output = financial(raw, "profit", calendar, verified)
        self.assertTrue(financial_as_of(output, calendar[0]).empty)
        self.assertEqual(financial_as_of(output, calendar[1]).iloc[0].netProfit, 1)
        self.assertEqual(financial_as_of(output, calendar[2]).iloc[0].netProfit, 2)
        self.assertTrue(pd.isna(output.iloc[2].available_from))
        with TemporaryDirectory() as directory:
            target = Path(directory) / "financial.parquet"
            write_parquet(output.assign(available_from=output.available_from.astype("date32[pyarrow]")), target)
            self.assertEqual(pq.read_schema(target).field("available_from").type, pa.date32())


if __name__ == "__main__":
    unittest.main()
