"""Auditable, report-year-specific first pass over commodity stock candidates.

Decisions below were reviewed against the report passages and apply only to the
2024 annual report disclosed in 2025. Earlier sample dates need their own review.
"""
from pathlib import Path

import pandas as pd

from data.historical.storage import write_parquet


def _codes(value: str) -> set[str]:
    return set(value.split())


DECISIONS = {
    "extraction": _codes("""
        000506.SZ 000552.SZ 000571.SZ 000603.SZ 000688.SZ 000937.SZ
        000968.SZ 000975.SZ 000983.SZ 001337.SZ 300139.SZ 600121.SH
        600188.SH 600338.SH 600348.SH 600395.SH 600397.SH 600403.SH
        600157.SH 600508.SH 600546.SH 600547.SH 600758.SH 600759.SH 600777.SH
        600925.SH 600971.SH 600985.SH 600988.SH 600997.SH 601001.SH 601020.SH
        601069.SH 601088.SH 601101.SH 601666.SH 601699.SH 601898.SH 601899.SH 601918.SH
        600123.SH
        603132.SH
    """),
    "extraction_and_downstream": _codes("""
        000060.SZ 000426.SZ 000630.SZ 000737.SZ 000758.SZ 000807.SZ
        000878.SZ 000933.SZ 001286.SZ 002114.SZ 002128.SZ 002155.SZ 600362.SH
        600489.SH 600490.SH 600497.SH 601857.SH
        600595.SH 600961.SH 601168.SH 601212.SH 601600.SH 603979.SH
        603993.SH
    """),
    "smelting_or_primary_aluminum": _codes("""
        000612.SZ 000751.SZ 002237.SZ 002532.SZ 600219.SH 600331.SH 600531.SH
    """),
    "processing_or_recycling": _codes("""
        002160.SZ 002171.SZ 002203.SZ 002295.SZ 002379.SZ 002501.SZ
        002540.SZ 002578.SZ 002806.SZ 002824.SZ 002988.SZ 002996.SZ
        003038.SZ 300057.SZ 300328.SZ 300337.SZ 300489.SZ 300697.SZ
        300828.SZ 300986.SZ 301150.SZ 301217.SZ 301500.SZ 600110.SH 600361.SH
        600673.SH 600768.SH 600888.SH 601137.SH 601388.SH 601609.SH
        601677.SH 601702.SH 603115.SH 603271.SH 603527.SH 603876.SH
        603937.SH 605208.SH 688388.SH 688456.SH 920634.BJ 600615.SH
    """),
    "trading_or_service": _codes("603003.SH 603071.SH 600575.SH"),
    "unrelated": _codes("002082.SZ 600807.SH"),
}


def screen_reports(root: Path) -> dict:
    passages = pd.read_parquet(root / "business_report_passages.parquet")
    stocks = pd.read_parquet(root / "stock_universe.parquet").drop_duplicates("ticker")
    reviewed = {ticker: position for position, tickers in DECISIONS.items() for ticker in tickers}
    if sum(map(len, DECISIONS.values())) != len(reviewed):
        raise ValueError("A stock has conflicting screening decisions")
    rows = []
    for row in stocks[["ticker", "name"]].merge(passages, on="ticker", how="left").itertuples(index=False):
        position = reviewed.get(row.ticker) if row.report_year == 2024 and pd.notna(row.passage) else None
        status = "reviewed_2024_report" if position else "needs_review"
        if row.report_year != 2024:
            reason = "latest indexed report is not fiscal 2024"
        elif pd.isna(row.passage):
            reason = "current business passage not extracted"
        else:
            reason = "business description needs manual decision" if not position else None
        rows.append({
            "ticker": row.ticker, "name": row.name, "screening_asof": "2025-12-31",
            "report_year": row.report_year, "evidence_available_date": row.announcement_date,
            "position_2024": position, "resource_producer_2024":
                position in ("extraction", "extraction_and_downstream") if position else None,
            "status": status, "review_reason": reason,
            "evidence_page": row.page_number, "evidence_url": row.pdf_url,
            "evidence_sha256": row.pdf_sha256,
            "business_passage": row.passage,
        })
    result = pd.DataFrame(rows)
    write_parquet(result, root / "business_screening_2024.parquet")
    return {"stocks": len(result), "positions": result.position_2024.fillna("unresolved").value_counts().to_dict()}
