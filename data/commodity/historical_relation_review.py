"""Build an annual-report review queue; keyword hits are never confirmations."""
import json
from pathlib import Path
import re

import pandas as pd

from data.historical.storage import write_parquet


HINTS = {
    "gold": ("金矿", "矿产金", "黄金采选", "黄金矿山"),
    "copper": ("铜矿", "矿产铜", "铜精矿"),
    "lead": ("铅矿", "铅精矿", "矿产铅"),
    "zinc": ("锌矿", "锌精矿", "矿产锌"),
    "bauxite": ("铝土矿",),
    "coking_coal": ("焦煤", "炼焦煤"),
    "crude_oil": ("原油产量", "油田", "石油勘探开发"),
    "natural_gas": ("天然气产量", "可销售天然气", "煤层气"),
}


def build(root: Path) -> dict:
    older = pd.read_parquet(root / "historical_business_passages.parquet")
    current = pd.read_parquet(root / "business_report_passages.parquet")
    pool = set(pd.read_parquet(root / "stock_pool.parquet").ticker)
    rows = []
    for item in older.itertuples(index=False):
        rows.append({"ticker": item.ticker, "report_year": int(item.fiscal_year),
                     "announcement_date": item.announcement_date, "pdf_url": item.url,
                     "pdf_sha256": item.sha256, "page_number": item.page_number,
                     "passage": item.passage, "source_status": item.passage_status})
    for item in current.itertuples(index=False):
        if item.ticker in pool and item.report_year == 2024:
            rows.append({"ticker": item.ticker, "report_year": 2024,
                         "announcement_date": str(item.announcement_date), "pdf_url": item.pdf_url,
                         "pdf_sha256": item.pdf_sha256, "page_number": item.page_number,
                         "passage": item.passage, "source_status": "ok" if pd.notna(item.passage) else "no_business_passage"})
    review = []
    for row in rows:
        passage = re.sub(r"\s+", "", str(row["passage"])) if pd.notna(row["passage"]) else ""
        hints = []
        snippets = {}
        for commodity, terms in HINTS.items():
            match = next((re.search(re.escape(term), passage) for term in terms if re.search(re.escape(term), passage)), None)
            if match:
                hints.append(commodity)
                snippets[commodity] = passage[max(0, match.start() - 40):match.end() + 65]
        review.append({key: row[key] for key in row if key != "passage"} | {
            "candidate_commodities": json.dumps(hints, ensure_ascii=False),
            "candidate_snippets": json.dumps(snippets, ensure_ascii=False),
            "relation_status": "needs_manual_business_confirmation",
            "revenue_share": None,
        })
    frame = pd.DataFrame(review).sort_values(["ticker", "report_year"])
    override_path = root / "historical_manual_evidence_2022_zijin.csv"
    if override_path.exists():
        verified = pd.read_csv(override_path)
        frame["confirmed_commodities"] = "[]"
        for (ticker, year), group in verified.groupby(["ticker", "report_year"]):
            if not group.review_status.eq("confirmed_from_official_report").all():
                raise ValueError(f"Unconfirmed manual evidence: {ticker} {year}")
            mask = frame.ticker.eq(ticker) & frame.report_year.eq(year)
            if mask.sum() != 1:
                raise ValueError(f"Missing annual report record: {ticker} {year}")
            frame.loc[mask, "confirmed_commodities"] = json.dumps(group.commodity.tolist())
            frame.loc[mask, "relation_status"] = "partially_confirmed_from_official_report"
    write_parquet(frame, root / "historical_relation_review.parquet")
    frame.to_csv(root / "historical_relation_review.csv", index=False, encoding="utf-8-sig")
    return {"reports": len(frame), "stocks": int(frame.ticker.nunique()),
            "missing_passages": int(frame.source_status.ne("ok").sum()),
            "confirmed_commodity_links": len(verified) if override_path.exists() else 0}


if __name__ == "__main__":
    print(json.dumps(build(Path("data/commodity")), ensure_ascii=False))
