"""Cache PIT income and balance statements for the 66 producer stocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

import pandas as pd
import requests
import yaml

from data.historical.providers import Request
from data.historical.storage import Cache, write_parquet
from data.pipeline.supplement import timed_records


SECTIONS = {
    "income_statement": ("lrbDateAjaxNew", "lrbAjaxNew"),
    "balance_sheet": ("zcfzbDateAjaxNew", "zcfzbAjaxNew"),
}


class EastmoneyReportLimited:
    name = "eastmoney"
    version = "report_2018_2025_v1"

    def fetch(self, request):
        from akshare.stock_feature.stock_three_report_em import _stock_balance_sheet_by_report_ctype_em

        symbol, section = request.params["symbol"], request.params["section"]
        company_type = _stock_balance_sheet_by_report_ctype_em(symbol=symbol)
        date_endpoint, data_endpoint = SECTIONS[section]
        base = "https://emweb.securities.eastmoney.com/PC_HSF10/NewFinanceAnalysis/"
        params = {"companyType": company_type, "reportDateType": "0", "code": symbol}
        response = requests.get(base + date_endpoint, params=params, timeout=25)
        response.raise_for_status()
        dates = pd.to_datetime(pd.DataFrame(response.json()["data"])["REPORT_DATE"])
        dates = dates.loc[dates.between(request.params["start"], request.params["end"])]
        values = dates.dt.strftime("%Y-%m-%d").tolist()
        pieces = []
        for offset in range(0, len(values), 5):
            response = requests.get(base + data_endpoint, params={
                **params, "reportType": "1", "dates": ",".join(values[offset:offset + 5])}, timeout=25)
            response.raise_for_status()
            rows = response.json().get("data")
            if rows is None:
                raise ValueError(f"Missing {section} batch for {symbol}")
            pieces.append(pd.DataFrame(rows))
        return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def collect(config_path: str, workers: int) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    root = Path(cfg["data_dir"])
    output = root / "stock_inputs"
    pool = pd.read_parquet(root / "stock_pool.parquet")
    market = pd.read_parquet("data/normalized/pilot_2019_2025/trading_calendar.parquet")
    sessions = pd.DatetimeIndex(pd.to_datetime(market.loc[market.is_open, "trade_date"]).sort_values())
    cache = Cache(root / "raw")
    provider = EastmoneyReportLimited()

    def one(ticker, section):
        code, exchange = ticker.split(".")
        raw = cache.load(provider, Request("producer_extended_finance", "report_limited", {
            "symbol": exchange + code, "section": section,
            "start": "2018-01-01", "end": cfg["end"]}))
        frame = timed_records(raw, sessions)
        frame["ticker"] = ticker
        frame["period_basis"] = "YTD" if section == "income_statement" else "period_end_stock"
        frame["source"] = f"Eastmoney/{section}"
        path = output / section / f"{ticker}.parquet"
        write_parquet(frame, path)
        return {"status": "ok", "rows": len(frame),
                "pit_rows": int(frame.available_from.notna().sum()),
                "fields": list(frame.columns)}

    tasks = [(ticker, section) for ticker in sorted(pool.ticker) for section in SECTIONS]
    status = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(one, ticker, section): (ticker, section) for ticker, section in tasks}
        for future in as_completed(futures):
            ticker, section = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
            status[f"{ticker}/{section}"] = result
            (output / "extended_finance_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))
            if len(status) % 20 == 0:
                print(f"extended finance {len(status)}/{len(tasks)}", flush=True)
    return {"requested": len(tasks), "ok": sum(x["status"] == "ok" for x in status.values()),
            "failed": sum(x["status"] == "failed" for x in status.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/commodity.yaml")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(collect(args.config, args.workers), ensure_ascii=False))
