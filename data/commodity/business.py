"""Collect reported business segments for candidate review.

Segment dates are report periods, not public availability dates. This module never
promotes a segment into a confirmed historical commodity relation by itself.
"""
import json
from pathlib import Path

import pandas as pd

from data.historical.providers import AKShare, Request
from data.historical.storage import Cache, write_parquet


def collect_segments(settings: dict, root: Path) -> dict:
    stocks = pd.read_parquet(root / "stock_universe.parquet")
    cache = Cache(root / "raw")
    ak = AKShare()
    frames = []
    status = {}
    for ticker in sorted(stocks.ticker.unique()):
        code, exchange = ticker.split(".")
        try:
            raw = cache.load(ak, Request("business_segments", "stock_zygc_em", {
                "symbol": exchange + code,
            }))
            required = {"报告日期", "分类类型", "主营构成", "主营收入", "收入比例"}
            if not required.issubset(raw.columns):
                raise ValueError(f"Missing segment fields: {required - set(raw.columns)}")
            frame = raw.rename(columns={"报告日期": "report_date", "分类类型": "category",
                                        "主营构成": "segment_name", "主营收入": "revenue",
                                        "收入比例": "revenue_share"}).copy()
            frame["report_date"] = pd.to_datetime(frame.report_date, errors="coerce").dt.date
            frame = frame.loc[frame.report_date.between(pd.Timestamp(settings["start"]).date(),
                                                         pd.Timestamp(settings["end"]).date())].copy()
            frame["ticker"] = ticker
            frame["source"] = "Eastmoney/stock_zygc_em"
            frame["available_from"] = pd.NaT
            frames.append(frame[["ticker", "report_date", "category", "segment_name", "revenue",
                                 "revenue_share", "source", "available_from"]])
            status[ticker] = {"status": "ok" if len(frame) else "empty", "rows": len(frame),
                              "first_report": str(frame.report_date.min()) if len(frame) else None,
                              "last_report": str(frame.report_date.max()) if len(frame) else None}
        except Exception as exc:
            status[ticker] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    output = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[
        "ticker", "report_date", "category", "segment_name", "revenue", "revenue_share",
        "source", "available_from",
    ])
    write_parquet(output, root / "business_segments.parquet")
    (root / "business_source_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))
    return {"stocks": len(status), "ok": sum(x["status"] == "ok" for x in status.values()),
            "empty": sum(x["status"] == "empty" for x in status.values()),
            "failed": sum(x["status"] == "failed" for x in status.values()),
            "rows": len(output)}


def review_candidates(settings: dict, root: Path) -> dict:
    """Create a dated review queue; keyword hints never confirm a business."""
    stocks = pd.read_parquet(root / "stock_universe.parquet")
    segments = pd.read_parquet(root / "business_segments.parquet")
    reports = pd.read_parquet(root / "annual_report_index.parquet")
    reports = reports.loc[(~reports.is_summary) & (~reports.is_h_share) &
                          pd.to_datetime(reports.announcement_date).le(pd.Timestamp(settings["end"]))]
    reports = reports.sort_values(["ticker", "fiscal_year", "announcement_date"]).drop_duplicates("ticker", keep="last")
    records = []
    for ticker in sorted(stocks.ticker.unique()):
        report = reports.loc[reports.ticker.eq(ticker)]
        if report.empty:
            records.append({"ticker": ticker, "status": "missing_dated_annual_report"})
            continue
        item = report.iloc[0]
        rows = segments.loc[segments.ticker.eq(ticker) &
                            segments.report_date.eq(pd.Timestamp(f"{item.fiscal_year}-12-31").date()) &
                            segments.category.isin(["按行业分类", "按产品分类"])].copy()
        rows = rows.sort_values("revenue_share", ascending=False)
        names = rows.segment_name.dropna().astype(str).tolist()
        all_names = " ".join(names)
        extraction = any(word in all_names for word in ("矿产", "自产煤", "采掘", "开采", "矿山", "煤矿"))
        processing = any(word in all_names for word in ("冶炼", "加工", "锌粉", "铜箔", "电解铝", "铝型材", "焦化"))
        hint = "mixed" if extraction and processing else "extraction" if extraction else "processing" if processing else "unknown"
        verified = settings.get("verified_business", {}).get(ticker)
        records.append({"ticker": ticker, "status": "verified" if verified else "needs_pdf_verification",
                        "report_year": int(item.fiscal_year),
                        "announcement_date": item.announcement_date,
                        "annual_report_url": item.pdf_url,
                        "segment_source": "Eastmoney/stock_zygc_em",
                        "segment_rows": len(rows), "segment_names": json.dumps(names[:12], ensure_ascii=False),
                        "position_hint": hint,
                        "confirmed_position": verified["position"] if verified else None,
                        "confirmation_source": verified["evidence"] if verified else None})
    frame = pd.DataFrame(records)
    write_parquet(frame, root / "business_review.parquet")
    return {"stocks": len(frame), "status": frame.status.value_counts().to_dict(),
            "position_hints": frame.position_hint.value_counts().to_dict()}
