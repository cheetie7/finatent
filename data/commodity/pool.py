"""Build a dated, verified stock pool from reviewed annual-report evidence."""
from pathlib import Path

import pandas as pd

from data.historical.storage import write_parquet
from data.commodity.extraction_audit import REPORT_SHORT_NAMES


MODES = {"resource_producers", "all_verified_business"}


def build_pool(settings: dict, root: Path) -> dict:
    mode = settings["stock_pool_mode"]
    if mode not in MODES:
        raise ValueError(f"Unknown stock pool mode: {mode}")
    review = pd.read_parquet(root / "business_screening_2024.parquet")
    review = review.loc[review.status.eq("reviewed_2024_report")]
    if mode == "resource_producers":
        review = review.loc[review.resource_producer_2024.eq(True)]

    stock = pd.read_parquet(root / "stock_universe.parquet")
    end = (pd.Timestamp(settings["end"]) + pd.Timedelta(days=1)).date()
    rows = []
    for item in review.itertuples(index=False):
        history = stock.loc[stock.ticker.eq(item.ticker)]
        announcement = pd.Timestamp(item.evidence_available_date).date()
        if announcement > pd.Timestamp(settings["end"]).date():
            continue
        current = history.loc[(pd.to_datetime(history.valid_from).dt.date <= announcement) &
                              (pd.to_datetime(history.valid_to).dt.date > announcement)]
        lifecycle = history.iloc[0]
        if pd.notna(lifecycle.delist_date) and lifecycle.delist_date < announcement:
            continue
        rows.append({
            "ticker": item.ticker,
            "name": REPORT_SHORT_NAMES.get(item.ticker, item.name),
            "current_source_name": item.name,
            "list_date": lifecycle.list_date, "delist_date": lifecycle.delist_date,
            "delist_status_verified": lifecycle.delist_status_verified,
            "sw_industry_at_disclosure": current.iloc[0].sw_industry_name if len(current) else None,
            "business_position": item.position_2024,
            "resource_producer": bool(item.resource_producer_2024),
            "valid_from": max(announcement, lifecycle.list_date, pd.Timestamp(settings["start"]).date()),
            "valid_to": min(end, lifecycle.delist_date + pd.Timedelta(days=1)) if pd.notna(lifecycle.delist_date) else end,
            "fiscal_year": int(item.report_year), "evidence_available_date": announcement,
            "evidence_url": item.evidence_url, "evidence_page": item.evidence_page,
            "evidence_sha256": item.evidence_sha256,
        })
    pool = pd.DataFrame(rows).sort_values("ticker").reset_index(drop=True)
    if pool.ticker.duplicated().any():
        raise ValueError("Duplicate tickers in verified pool")
    write_parquet(pool, root / "stock_pool.parquet")
    pool.to_csv(root / "stock_pool.csv", index=False, encoding="utf-8-sig")
    return {"mode": mode, "stocks": len(pool), "first_valid_from": str(pool.valid_from.min()),
            "last_valid_from": str(pool.valid_from.max())}
