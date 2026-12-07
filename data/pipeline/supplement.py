"""Download and cache missing phase-2 source fields for the existing pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pandas as pd
import requests

from data.historical.providers import AKShare, Request
from data.historical.storage import Cache, write_parquet


SW_REPORT = "https://www.swsresearch.com/institute-sw/api/index_analysis/index_analysis_report/"
EM_INDICATORS = "stock_financial_analysis_indicator_em"
EM_CASH_FLOW = "stock_cash_flow_sheet_by_report_em"


class SWResearch(AKShare):
    name = "swsresearch"

    def fetch(self, request):
        from akshare.utils.cons import headers

        page = 1
        rows = []
        while True:
            # Match AKShare's SW request path for the site with an incomplete certificate chain.
            response = requests.get(SW_REPORT, params={**request.params, "page": page, "page_size": 200},
                                    headers=headers, verify=False, timeout=25)
            response.raise_for_status()
            data = response.json()["data"]
            batch = data["results"]
            rows.extend(batch)
            if len(rows) >= data["count"]:
                return pd.DataFrame(rows)
            if not batch:
                raise ValueError(f"Incomplete SW report: {request.params}")
            page += 1


def numeric(frame, columns):
    for col in columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
    return frame


def market_cap(raw, ticker):
    frame = raw.rename(columns={"数据日期": "trade_date", "总市值": "market_cap_cny",
                                "总股本": "shares", "当日收盘价": "close"})
    frame = numeric(frame, ["market_cap_cny", "shares", "close"])
    product = frame["close"] * frame["shares"]
    verified = product.gt(0) & ((frame["market_cap_cny"] / product - 1).abs() <= 0.001)
    return frame.loc[verified, ["trade_date", "market_cap_cny"]].assign(
        ticker=ticker, source="eastmoney_stock_value_em",
    )


def timed_records(raw, dates):
    fields = {"REPORT_DATE": "report_period", "NOTICE_DATE": "announcement_date",
              "UPDATE_DATE": "vendor_update_date"}
    frame = raw.rename(columns=fields).copy()
    for col in fields.values():
        frame[col] = pd.to_datetime(frame[col], errors="coerce").dt.normalize()
    valid = (
        frame["report_period"].between("2018-01-01", "2025-12-31")
        & frame["announcement_date"].ge(frame["report_period"])
        & frame["vendor_update_date"].ge(frame["announcement_date"])
    )
    frame = frame.loc[valid].copy()
    positions = dates.searchsorted(frame["vendor_update_date"], side="right")
    frame["available_from"] = dates.append(pd.DatetimeIndex([pd.NaT])).take(positions)
    return frame


def statements(indicators, cashflow, ticker, dates):
    earnings = timed_records(indicators, dates)
    cash = timed_records(cashflow, dates)
    key = ["report_period", "announcement_date", "vendor_update_date", "available_from"]
    fields = {
        "TOTALOPERATEREVE": "revenue_ytd_cny", "PARENTNETPROFIT": "net_income_parent_ytd_cny",
        "ROIC": "roic", "ROEJQ": "roe", "XSMLL": "gross_margin",
    }
    earnings = earnings[key + list(fields)].rename(columns=fields)
    earnings = numeric(earnings, fields.values())
    earnings[["roic", "roe", "gross_margin"]] /= 100
    earnings = earnings.assign(ticker=ticker, period_basis="YTD", source=EM_INDICATORS)
    cash = cash[key + ["NETCASH_OPERATE"]].rename(columns={"NETCASH_OPERATE": "cfo_ytd_cny"})
    cash = numeric(cash, ["cfo_ytd_cny"])
    return earnings, cash.assign(ticker=ticker, period_basis="YTD", source=EM_CASH_FLOW)


def industry_daily(raw):
    frame = raw.rename(columns={"swindexcode": "industry_code", "bargaindate": "trade_date",
                                "pe": "industry_pe", "pb": "industry_pb", "closeindex": "close"})
    fields = ["industry_pe", "industry_pb", "close"]
    frame = numeric(frame[["industry_code", "trade_date", *fields]].copy(), fields)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.tz_localize(None).dt.normalize()
    return frame.assign(source="swsresearch_daily_analysis")


def collect(data):
    source = data / "normalized" / "pilot_2019_2025"
    cache = Cache(data / "raw")
    ak, sw = AKShare(), SWResearch()
    calendar = pd.read_parquet(source / "trading_calendar.parquet")
    dates = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar["is_open"], "trade_date"]).sort_values())
    tickers = pd.read_parquet(source / "pilot_sample.parquet")["ticker"]
    codes = sorted(pd.read_parquet(source / "sw_industry_membership.parquet")["sw_l1_code"].dropna().unique())
    failures = []
    batches = {}

    def fetch(provider, dataset, endpoint, **params):
        return cache.load(provider, Request(dataset, endpoint, params))

    def stock(ticker):
        plain, exchange = ticker.split(".")
        cap = fetch(ak, "stock_market_cap", "stock_value_em", symbol=plain)
        return market_cap(cap, ticker)

    def finance(ticker):
        plain, exchange = ticker.split(".")
        indicators = fetch(ak, "financial_indicators", EM_INDICATORS, symbol=ticker, indicator="按报告期")
        cash = fetch(ak, "financial_cash_amount", EM_CASH_FLOW, symbol=exchange + plain)
        return statements(indicators, cash, ticker, dates)

    def index():
        raw = fetch(ak, "csi800_daily", "stock_zh_index_hist_csindex",
                    symbol="000906", start_date="20190101", end_date="20251231")
        return raw.rename(columns={"日期": "trade_date", "指数代码": "index_code", "收盘": "close"})[
            ["trade_date", "index_code", "close"]
        ].assign(source="csindex_index_perf")

    def industry(code):
        raw = fetch(sw, "sw_daily_indicators", "index_analysis_report", swindexcode=code,
                    index_type="一级行业", start_date="2021-12-13", end_date="2025-12-31", type="DAY")
        return industry_daily(raw)

    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [("csi800_daily_bar", "000906", pool.submit(index))]
        tasks += [("stock_market_cap", t, pool.submit(stock, t)) for t in tickers]
        tasks += [("financial", t, pool.submit(finance, t)) for t in tickers]
        tasks += [("sw_index_daily_indicators", c, pool.submit(industry, c)) for c in codes]
        for dataset, code, future in tasks:
            try:
                result = future.result()
            except (OSError, KeyError, IndexError, ValueError, TypeError) as exc:
                failures.append({"dataset": dataset, "code": code, "error": str(exc)})
                print(f"{dataset} {code}: {exc}", flush=True)
                continue
            if dataset == "financial":
                for name, frame in zip(("financial_statements", "financial_cash_amount"), result):
                    batches.setdefault(name, []).append(frame)
            else:
                batches.setdefault(dataset, []).append(result)

    summary = {}
    for name, pieces in batches.items():
        frame = pd.concat(pieces, ignore_index=True).drop_duplicates()
        if "trade_date" in frame:
            frame["trade_date"] = pd.to_datetime(frame["trade_date"])
            frame = frame.loc[frame["trade_date"].isin(dates)]
            key = [col for col in ("ticker", "index_code", "industry_code", "trade_date") if col in frame]
        else:
            key = ["ticker", "report_period", "announcement_date", "vendor_update_date"]
        if frame.duplicated(key).any():
            raise ValueError(f"{name}: conflicting source versions")
        for col in ("trade_date", "report_period", "announcement_date", "vendor_update_date", "available_from"):
            if col in frame:
                frame[col] = frame[col].astype("date32[pyarrow]")
        write_parquet(frame.sort_values(key), source / f"{name}.parquet")
        summary[name] = {"rows": len(frame), "missing": frame.isna().sum().to_dict()}

    report = {"tables": summary, "failures": failures, "requests": cache.tasks,
              "financial_pit": "later of vendor update and announcement, usable next market session"}
    (source / "supplement_quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"tables": summary, "failures": failures}, ensure_ascii=False, indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1])
    raise SystemExit(collect(parser.parse_args().data_dir))
