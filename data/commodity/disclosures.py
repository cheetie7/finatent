"""Index dated annual-report disclosures from CNINFO for business review."""
from datetime import datetime, timezone
from pathlib import Path
from time import sleep
import json
import re

import pandas as pd
import requests

from data.historical.storage import write_parquet


ROOT = "https://www.cninfo.com.cn"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": ROOT + "/new/index",
           "X-Requested-With": "XMLHttpRequest"}


REPORT_TITLE = re.compile(r"(20\d{2})\s*年?[\s_]*(?:年度报告|年报报告|年报)")


def collect_annual_index(root: Path, use_cache: bool = False) -> dict:
    stocks = pd.read_parquet(root / "stock_universe.parquet")
    if not use_cache:
        session = requests.Session()
        session.get(ROOT + "/new/index", headers=HEADERS, timeout=20).raise_for_status()
        response = session.get(ROOT + "/new/data/szse_stock.json", headers=HEADERS, timeout=20)
        response.raise_for_status()
        organizations = {row["code"]: row["orgId"] for row in response.json()["stockList"]}
    raw_dir = root / "raw" / "cninfo" / "annual_index"
    raw_dir.mkdir(parents=True, exist_ok=True)
    records, status = [], {}
    for ticker in sorted(stocks.ticker.unique()):
        code, market = ticker.split(".")
        path = raw_dir / f"{ticker}.json"
        try:
            if use_cache:
                data = json.loads(path.read_text())
            else:
                if code not in organizations:
                    status[ticker] = {"status": "missing_org_id"}
                    continue
                payload = {"pageNum": 1, "pageSize": 100, "column": "sse" if market == "SH" else "szse",
                           "tabName": "fulltext", "plate": "", "stock": code + "," + organizations[code],
                           "searchkey": "", "secid": "", "category": "category_ndbg_szsh;",
                           "trade": "", "seDate": "2020-01-01~2026-12-31", "sortName": "time",
                           "sortType": "desc", "isHLtitle": "true"}
                response = session.post(ROOT + "/new/hisAnnouncement/query", data=payload,
                                        headers=HEADERS, timeout=20)
                response.raise_for_status()
                data = response.json()
            if data.get("totalAnnouncement", 0) > 100:
                raise ValueError("Annual-report query exceeds one page")
            if not use_cache:
                path.write_text(json.dumps(data, ensure_ascii=False))
            for item in data.get("announcements") or []:
                title = item.get("announcementTitle", "")
                match = REPORT_TITLE.search(title)
                if not match:
                    continue
                stamp = pd.to_datetime(item["announcementTime"], unit="ms", utc=True).tz_convert("Asia/Shanghai")
                records.append({"ticker": ticker, "fiscal_year": int(match.group(1)),
                                "announcement_date": stamp.date(), "title": title,
                                "is_summary": "摘要" in title, "is_h_share": "H股" in title or "H 股" in title,
                                "pdf_url": "https://static.cninfo.com.cn/" + item["adjunctUrl"],
                                "source": ROOT + "/new/hisAnnouncement/query"})
            status[ticker] = {"status": "ok", "announcements": data.get("totalAnnouncement", 0)}
        except Exception as exc:
            status[ticker] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
        if not use_cache:
            sleep(0.1)
    frame = pd.DataFrame(records)
    write_parquet(frame, root / "annual_report_index.parquet")
    (root / "annual_report_source_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))
    return {"stocks": len(status), "ok": sum(v["status"] == "ok" for v in status.values()),
            "reports": len(frame)}
