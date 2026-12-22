"""Cache dated annual-report PDFs for the producer pool without inferring business links."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import requests


def collect(root: Path, workers: int) -> dict:
    pool = pd.read_parquet(root / "stock_pool.parquet")
    index = pd.read_parquet(root / "annual_report_index.parquet")
    index = index.loc[index.ticker.isin(pool.ticker) & ~index.is_summary & ~index.is_h_share
                      & index.fiscal_year.between(2019, 2023)]
    index = index.sort_values("announcement_date").drop_duplicates(["ticker", "fiscal_year"], keep="first")
    destination = root / "raw" / "cninfo" / "annual_pdf"
    destination.mkdir(parents=True, exist_ok=True)

    def fetch(row):
        path = destination / f"{row.ticker}_{row.fiscal_year}.pdf"
        if path.exists():
            data = path.read_bytes()
        else:
            response = requests.get(row.pdf_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
            response.raise_for_status()
            data = response.content
            if not data.startswith(b"%PDF-") or len(data) > 80_000_000:
                raise ValueError("Response is not a valid PDF or exceeds 80 MB")
            path.write_bytes(data)
        return {"ticker": row.ticker, "fiscal_year": int(row.fiscal_year),
                "announcement_date": str(row.announcement_date), "url": row.pdf_url,
                "path": str(path), "sha256": sha256(data).hexdigest(), "bytes": len(data),
                "status": "cached_pdf"}

    records = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(fetch, row): row for row in index.itertuples(index=False)}
        for future in as_completed(futures):
            row = futures[future]
            try:
                records.append(future.result())
            except Exception as exc:
                records.append({"ticker": row.ticker, "fiscal_year": int(row.fiscal_year),
                                "announcement_date": str(row.announcement_date), "url": row.pdf_url,
                                "status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
            if len(records) % 20 == 0:
                print(f"annual reports {len(records)}/{len(index)}", flush=True)
    records.sort(key=lambda x: (x["ticker"], x["fiscal_year"]))
    (root / "historical_report_download_status.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))
    return {"requested": len(index), "downloaded": sum(x["status"] == "cached_pdf" for x in records),
            "failed": sum(x["status"] == "failed" for x in records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/commodity"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(collect(args.root, args.workers), ensure_ascii=False))
