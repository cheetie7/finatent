"""Cache original quarterly disclosures without altering normalized finance tables."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

from data.historical.storage import write_parquet


API = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
CATEGORY = "category_yjdbg_szsh;category_bndbg_szsh;category_sjdbg_szsh;"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/new/index",
           "X-Requested-With": "XMLHttpRequest"}


def _quarter(title, year, published=None):
    title = re.sub(r"<[^>]+>", "", title)
    if "摘要" in title or "英文" in title or "H股" in title or "H 股" in title:
        return None
    if re.search(rf"{year}\s*年?.*(?:一季度|第一季度)", title):
        return 1
    if re.search(rf"{year}\s*年?.*(?:半年度|中期报告)", title):
        return 2
    if re.search(rf"{year}\s*年?.*(?:三季度|第三季度)", title):
        return 3
    if published is not None and published.year == year and not re.search(r"20\d{2}", title):
        if published.month in (3, 4, 5) and re.search(r"一季度|第一季度", title):
            return 1
        if published.month in (7, 8, 9) and re.search(r"半年度|半年报|中期报告", title):
            return 2
        if published.month in (10, 11) and re.search(r"三季度|第三季度", title):
            return 3
    return None


def _get(session, method, url, **kwargs):
    error = None
    for attempt in range(3):
        try:
            response = session.request(method, url, headers=HEADERS, timeout=30, **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            error = exc
            time.sleep(min(2 ** attempt, 4))
    raise error


def collect(root=Path("data/commodity"), index_only=False, limit=None, year=2025):
    raw = root / "raw" / "cninfo" / f"quarterly_{year}"
    raw.mkdir(parents=True, exist_ok=True)
    index_dir, pdf_dir = raw / "index", raw / "pdf"
    index_dir.mkdir(exist_ok=True)
    pdf_dir.mkdir(exist_ok=True)
    manifest_path = raw / f"quarterly_{year}_index.parquet"
    previous = pd.read_parquet(manifest_path) if manifest_path.exists() else pd.DataFrame()
    previous_urls = {(row.ticker, int(row.quarter)): row.pdf_url for row in previous.itertuples(index=False)
                     if row.status == "downloaded"}
    pool = pd.read_parquet(root / "stock_pool.parquet")
    tickers = sorted(pool.ticker.unique())[:limit]
    session = requests.Session()
    records, status = [], {}
    for ticker in tickers:
        code, market = ticker.split(".")
        annual = json.loads((root / "raw" / "cninfo" / "annual_index" / f"{ticker}.json").read_text())
        orgids = [item["orgId"] for item in annual.get("announcements") or [] if item.get("orgId")]
        if not orgids:
            status[ticker] = {"status": "missing_org_id"}
            continue
        index_path = index_dir / f"{ticker}.json"
        try:
            if index_path.exists():
                data = json.loads(index_path.read_text())
            else:
                payload = {"pageNum": 1, "pageSize": 100, "column": "sse" if market == "SH" else "szse",
                           "tabName": "fulltext", "stock": f"{code},{orgids[0]}",
                           "category": CATEGORY, "seDate": f"{year}-01-01~{year}-12-31",
                           "sortName": "time", "sortType": "asc", "isHLtitle": "true"}
                data = _get(session, "POST", API, data=payload).json()
                if data.get("hasMore") or int(data.get("totalAnnouncement") or 0) > len(data.get("announcements") or []):
                    raise ValueError("Announcement index exceeds one page")
                index_path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
            chosen = {}
            summary_dates = {pd.to_datetime(item["announcementTime"], unit="ms", utc=True).tz_convert("Asia/Shanghai").date()
                             for item in data.get("announcements") or []
                             if str(year) in item.get("announcementTitle", "") and "半年度报告摘要" in item.get("announcementTitle", "")}
            for item in data.get("announcements") or []:
                item_date = pd.to_datetime(item["announcementTime"], unit="ms", utc=True).tz_convert("Asia/Shanghai").date()
                quarter = _quarter(item.get("announcementTitle", ""), year, item_date)
                if quarter is None and "半年报全文" in item.get("announcementTitle", ""):
                    item_date = pd.to_datetime(item["announcementTime"], unit="ms", utc=True).tz_convert("Asia/Shanghai").date()
                    if item_date in summary_dates:
                        quarter = 2
                if quarter is None or not item.get("adjunctUrl", "").lower().endswith(".pdf"):
                    continue
                date = pd.to_datetime(item["announcementTime"], unit="ms", utc=True).tz_convert("Asia/Shanghai").date()
                title = item.get("announcementTitle", "")
                full_priority = 0 if "全文" in title or ("报告" in title and "正文" not in title) else 1
                key = (quarter, date, full_priority, item.get("announcementId", ""))
                if quarter not in chosen or key < chosen[quarter][0]:
                    chosen[quarter] = (key, item)
            for quarter in (1, 2, 3):
                if quarter not in chosen:
                    records.append({"ticker": ticker, "report_period": str(pd.Period(f'{year}Q{quarter}').end_time.date()),
                                    "quarter": quarter, "status": "missing_announcement"})
                    continue
                (_, date, _, _), item = chosen[quarter]
                url = "https://static.cninfo.com.cn/" + item["adjunctUrl"]
                path = pdf_dir / f"{ticker}_{year}Q{quarter}.pdf"
                pdf_status = "index_only" if index_only else "downloaded"
                sha = None
                if not index_only:
                    if not path.exists() or path.stat().st_size < 1024 or previous_urls.get((ticker, quarter)) != url:
                        body = _get(session, "GET", url).content
                        if not body.startswith(b"%PDF"):
                            raise ValueError(f"Non-PDF response for {ticker} Q{quarter}")
                        path.write_bytes(body)
                    sha = hashlib.sha256(path.read_bytes()).hexdigest()
                records.append({"ticker": ticker, "report_period": str(pd.Period(f"{year}Q{quarter}").end_time.date()),
                                "quarter": quarter, "announcement_date": str(date), "title": item["announcementTitle"],
                                "pdf_url": url, "pdf_path": str(path) if not index_only else None,
                                "sha256": sha, "status": pdf_status})
            status[ticker] = {"status": "ok", "quarters": sorted(chosen)}
        except Exception as exc:
            status[ticker] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
        time.sleep(0.1)
    frame = pd.DataFrame(records)
    write_parquet(frame, manifest_path)
    (raw / "source_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))
    return {"stocks": len(status), "ok": sum(x["status"] == "ok" for x in status.values()),
            "pdfs": int(frame.status.eq("downloaded").sum()) if len(frame) else 0,
            "missing": int(frame.status.eq("missing_announcement").sum()) if len(frame) else 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/commodity"))
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--year", type=int, default=2025)
    args = parser.parse_args()
    print(json.dumps(collect(args.root, args.index_only, args.limit, args.year)))
