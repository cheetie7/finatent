"""Fixed ten-document pilot. Run from repository root."""
import hashlib
from pathlib import Path

import pandas as pd

from data.commodity.fundamental_h1 import parse_pdf
from data.commodity.fundamental_quarterly_verify import FIELDS

ROOT = Path("data/commodity")
OUT = ROOT / "pilot"
CASES = (("000552.SZ", 2020), ("600188.SH", 2021), ("601899.SH", 2022),
         ("600362.SH", 2023), ("000630.SZ", 2024), ("000060.SZ", 2024),
         ("601857.SH", 2025), ("000878.SZ", 2025), ("000060.SZ", 2025), ("600397.SH", 2025))


def compare(item, cached):
    item["vendor_value"] = cached
    item["parse_status"] = item["status"]
    if pd.isna(cached):
        item["comparison_status"] = "vendor_missing"
        item["issue"] = (item.get("issue", "") + " 供应商原始值为空").strip()
        if item["status"] == "extracted":
            item["status"] = "manual_review_required"
    elif item.get("normalized_value") is not None:
        value = item["normalized_value"]
        item["difference"] = value - cached
        tol = max(abs(value), abs(cached)) * 1e-6 + (1e-4 if item["field"] == "roe" else 1)
        item["comparison_status"] = "matched" if abs(value-cached) <= tol else "value_differs"
        if item["status"] == "extracted":
            item["status"] = item["comparison_status"]
    else:
        item["comparison_status"] = "not_comparable"


def run():
    paths = {}
    for ticker, year in CASES:
        folder = ROOT / "raw/cninfo" / f"quarterly_{year}"
        path = folder / "pdf" / f"{ticker}_{year}Q2.pdf"
        index = pd.read_parquet(folder / f"quarterly_{year}_index.parquet")
        row = index[(index.ticker == ticker) & (index.quarter == 2)].squeeze()
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != row.sha256 or path != Path(row.pdf_path):
            raise ValueError(path)
        paths[ticker, year] = (path, sha)

    rows = []
    for (ticker, year), (path, sha) in paths.items():
        for item in parse_pdf(path, year):
            item.update(ticker=ticker, report_period=f"{year}-06-30", pdf_path=str(path), sha256=sha)
            rows.append(item)

    tables = {}
    for item in rows:
        field = item["field"]
        table, col = FIELDS["cash" if field == "monetary_funds" else field]
        if table not in tables:
            df = pd.read_parquet(ROOT / "stock_inputs" / f"{table}.parquet")
            df.report_period = pd.to_datetime(df.report_period)
            tables[table] = df.set_index(["ticker", "report_period"])
        key = item["ticker"], pd.Timestamp(item["report_period"])
        item["vendor_field"] = f"{table}.{col}"
        compare(item, tables[table].at[key, col])
    frame = pd.DataFrame(rows)
    if len(frame) != 90 or frame.duplicated(["ticker", "report_period", "field"]).any():
        raise ValueError("Unexpected pilot keys")
    for col in ("page", "table_page", "column_count"):
        frame[col] = frame[col].astype("Int64")
    OUT.mkdir(exist_ok=True)
    frame.to_parquet(OUT / "fundamental_h1_pilot_results.parquet", index=False)
    frame.to_csv(OUT / "fundamental_h1_pilot_results.csv", index=False, encoding="utf-8-sig")
    print(frame.status.value_counts())


if __name__ == "__main__":
    run()
