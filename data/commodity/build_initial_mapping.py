"""Build a provisional commodity map from the reviewed 2024 producer snapshot.

Historical use of this map is an explicit stability assumption, not PIT evidence.
"""
import json
from pathlib import Path

import pandas as pd
import yaml

from data.historical.storage import write_parquet


PRODUCTS = {
    "gold": "000506.SZ 000603.SZ 000975.SZ 001337.SZ 002155.SZ 300139.SZ 600489.SH 600490.SH 600547.SH 600961.SH 600988.SH 601020.SH 601069.SH 601899.SH",
    "copper": "000060.SZ 000630.SZ 000688.SZ 000737.SZ 000878.SZ 600362.SH 600490.SH 600961.SH 601168.SH 601212.SH 601899.SH 603979.SH 603993.SH",
    "lead": "000060.SZ 000426.SZ 000603.SZ 000688.SZ 000758.SZ 000975.SZ 002114.SZ 600338.SH 600497.SH 600961.SH 601020.SH 601168.SH 601212.SH 603132.SH",
    "zinc": "000060.SZ 000426.SZ 000603.SZ 000688.SZ 000758.SZ 000975.SZ 002114.SZ 600338.SH 600497.SH 600961.SH 601020.SH 601168.SH 601212.SH 603132.SH",
    "coking_coal": "000937.SZ 000983.SZ 600157.SH 600188.SH 600395.SH 600397.SH 600403.SH 600508.SH 600758.SH 600985.SH 600997.SH 601666.SH 601699.SH 601898.SH 601918.SH",
    "crude_sc": "600759.SH 600777.SH 601857.SH",
    "brent": "600759.SH 600777.SH 601857.SH",
    "natural_gas": "000968.SZ 600777.SH 601857.SH",
}


def build(root: Path) -> dict:
    config = yaml.safe_load(Path("config/commodity.yaml").read_text())
    sample_start = pd.Timestamp(config["start"])
    allowed = set(config["commodities"])
    pool = pd.read_parquet(root / "stock_pool.parquet").set_index("ticker")
    rows = []
    for commodity, tickers in PRODUCTS.items():
        if commodity not in allowed:
            raise ValueError(f"Commodity is not configured: {commodity}")
        for ticker in tickers.split():
            if ticker not in pool.index:
                raise ValueError(f"Not in verified producer pool: {ticker}")
            stock = pool.loc[ticker]
            rows.append({"ticker": ticker, "commodity": commodity,
                         "chain_position": "extraction_and_possible_downstream",
                         "relation_type": "provisional_2024_business_backfill",
                         "valid_from": max(sample_start, pd.Timestamp(stock.list_date)).date(),
                         "valid_to": pd.Timestamp(stock.valid_to).date(),
                         "evidence_available_date": stock.evidence_available_date,
                         "evidence_url": stock.evidence_url,
                         "evidence_page": stock.evidence_page,
                         "evidence_sha256": stock.evidence_sha256,
                         "historical_business_assumed_stable": True,
                         "point_in_time_verified": False,
                         "revenue_share": None})
    frame = pd.DataFrame(rows).sort_values(["commodity", "ticker"])
    if frame.duplicated(["ticker", "commodity"]).any():
        raise ValueError("Duplicate provisional link")
    write_parquet(frame, root / "commodity_stock_mapping_initial.parquet")
    return {"links": len(frame), "stocks": int(frame.ticker.nunique()),
            "by_commodity": frame.groupby("commodity").ticker.nunique().to_dict()}


if __name__ == "__main__":
    print(json.dumps(build(Path("data/commodity")), ensure_ascii=False))
