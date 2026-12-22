"""Cache exchange daily contract reports and DCE single-contract fallback."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import akshare as ak
from akshare.futures import futures_daily_bar as ak_daily
import pandas as pd
import requests
import yaml

from data.historical.storage import write_parquet


VARIETIES = {"SHFE": {"CU": "copper", "AU": "gold", "PB": "lead", "ZN": "zinc"},
             "INE": {"SC": "crude_sc"}}
SINA_FALLBACK = ("CU", "AU", "PB", "ZN", "SC")


# AKShare's SHFE helper retries a failed request 20 times with five-second
# sleeps; its INE helper has no timeout. Bound both for resumable bulk jobs.
_requests_get = requests.get
_requests_link = ak_daily.requests_link


def _bounded_get(url, **kwargs):
    kwargs["timeout"] = 8
    return _requests_get(url, **kwargs)


def _one_attempt_link(url, encoding="utf-8", method="get", data=None, headers=None):
    if method != "get":
        raise ValueError("Only GET is used for SHFE reports")
    response = _bounded_get(url, headers=headers)
    response.raise_for_status()
    response.encoding = encoding
    return response


def collect(root, market, workers=4):
    cfg = yaml.safe_load(Path("config/commodity.yaml").read_text())
    target = root / "raw" / "exchange_contracts" / market.lower()
    target.mkdir(parents=True, exist_ok=True)
    if market in ("DCE", "SINA"):
        varieties = ("JM",) if market == "DCE" else SINA_FALLBACK
        first_year = int(cfg["fetch_start"][:4])
        last_year = int(cfg["end"][:4]) + 1
        symbols = [f"{variety}{year % 100:02d}{month:02d}" for variety in varieties
                   for year in range(first_year, last_year + 1)
                   for month in range(1, 13)]
        tasks = [(symbol, target / symbol[:2] / f"{symbol}.parquet") if market == "SINA"
                 else (symbol, target / f"{symbol}.parquet") for symbol in symbols]
    else:
        # Exchange sessions may differ from A-share sessions. Query every weekday;
        # the exchange response decides whether that date has a report.
        days = pd.date_range(cfg["fetch_start"], cfg["end"], freq="B")
        tasks = [(day.strftime("%Y%m%d"), target / f"{day:%Y%m%d}.parquet") for day in days]
        calendar = pd.read_parquet(cfg["trading_calendar_path"])
        open_days = set(pd.to_datetime(calendar.loc[calendar.is_open, "trade_date"]).dt.strftime("%Y%m%d"))

    def fetch(key, path):
        if path.exists():
            return {"key": key, "status": "cached", "rows": len(pd.read_parquet(path))}
        for attempt in range(3):
            try:
                if market in ("DCE", "SINA"):
                    frame = ak.futures_zh_daily_sina(symbol=key)
                else:
                    frame = ak.get_futures_daily(start_date=key, end_date=key, market=market)
                    if not frame.empty:
                        frame = frame.loc[frame.variety.astype(str).str.upper().isin(VARIETIES[market])]
                if frame.empty:
                    if market not in ("DCE", "SINA") and key not in open_days:
                        return {"key": key, "status": "closed_or_unavailable", "rows": 0}
                    reason = "empty response on an A-share open day"
                    if attempt < 2:
                        time.sleep(attempt + 1)
                        continue
                    break
                path.parent.mkdir(parents=True, exist_ok=True)
                write_parquet(frame, path)
                return {"key": key, "status": "ok", "rows": len(frame)}
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                if attempt < 2:
                    time.sleep(attempt + 1)
        return {"key": key, "status": "failed", "reason": reason, "rows": 0}

    results = []
    if market in ("SHFE", "INE"):
        ak_daily.requests.get = _bounded_get
        ak_daily.requests_link = _one_attempt_link
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(fetch, key, path): key for key, path in tasks}
            for future in as_completed(futures):
                results.append(future.result())
                if len(results) % 100 == 0:
                    print(market, len(results), "/", len(tasks), flush=True)
    finally:
        if market in ("SHFE", "INE"):
            ak_daily.requests.get = _requests_get
            ak_daily.requests_link = _requests_link
    results.sort(key=lambda x: x["key"])
    (target / "status.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    return {"market": market, "requested": len(tasks),
            "ok_or_cached": sum(r["status"] in ("ok", "cached") for r in results),
            "empty": sum(r["status"] == "empty" for r in results),
            "failed": sum(r["status"] == "failed" for r in results)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", choices=["SHFE", "INE", "DCE", "SINA"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(collect(Path("data/commodity"), args.market, args.workers), ensure_ascii=False))
