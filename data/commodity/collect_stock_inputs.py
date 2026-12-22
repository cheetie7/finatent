"""Download the 66-producer daily bars, adjustment factors and PIT finances."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json

import pandas as pd
import requests
import yaml

from data.historical.normalize import BAR_FIELDS, VALUATION_FIELDS, equity_daily, dates, tickers, numbers
from data.historical.providers import AKShare, BaoStock, Request
from data.historical.storage import Cache, write_parquet
from data.pipeline.supplement import EM_CASH_FLOW, EM_INDICATORS, statements, timed_records


class EastmoneyCashLimited:
    """The same Eastmoney endpoint as AKShare, restricted to needed report dates."""
    name = "eastmoney"
    version = "cash_report_2018_2025_v1"

    def fetch(self, request):
        from akshare.stock_feature.stock_three_report_em import _stock_balance_sheet_by_report_ctype_em

        symbol = request.params["symbol"]
        company_type = _stock_balance_sheet_by_report_ctype_em(symbol=symbol)
        base = "https://emweb.securities.eastmoney.com/PC_HSF10/NewFinanceAnalysis/"
        response = requests.get(base + "xjllbDateAjaxNew", params={
            "companyType": company_type, "reportDateType": "0", "code": symbol}, timeout=20)
        response.raise_for_status()
        dates = pd.to_datetime(pd.DataFrame(response.json()["data"])["REPORT_DATE"])
        dates = dates.loc[dates.between(request.params["start"], request.params["end"])]
        pieces = []
        values = dates.dt.strftime("%Y-%m-%d").tolist()
        for offset in range(0, len(values), 5):
            response = requests.get(base + "xjllbAjaxNew", params={
                "companyType": company_type, "reportDateType": "0", "reportType": "1",
                "dates": ",".join(values[offset:offset + 5]), "code": symbol}, timeout=20)
            response.raise_for_status()
            data = response.json().get("data")
            if data is None:
                raise ValueError(f"Missing cash flow batch for {symbol}")
            pieces.append(pd.DataFrame(data))
        return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def collect(config_path: str, kind: str) -> dict:
    settings = yaml.safe_load(Path(config_path).read_text())
    root = Path(settings["data_dir"])
    output = root / "stock_inputs"
    output.mkdir(parents=True, exist_ok=True)
    pool = pd.read_parquet(root / "stock_pool.parquet")
    tickers_to_fetch = sorted(pool.ticker.unique())
    calendar = pd.read_parquet("data/normalized/pilot_2019_2025/trading_calendar.parquet")
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open, "trade_date"])).sort_values()
    cache = Cache(root / "raw")
    status = {}
    bao = BaoStock() if kind in ("daily", "factors", "all") else None
    ak = AKShare() if kind in ("finance", "all") else None
    cash_provider = EastmoneyCashLimited() if ak is not None else None
    for ticker in tickers_to_fetch if bao is not None else []:
        code, exchange = ticker.split(".")
        symbol = f"{exchange.lower()}.{code}"
        state = status[ticker] = {}
        if bao is not None:
            try:
                if kind != "factors":
                    raw = cache.load(bao, Request("producer_stock_daily", "query_history_k_data_plus", {
                        "code": symbol,
                        "fields": ",".join(["date", "code", *BAR_FIELDS, *VALUATION_FIELDS]),
                        "start_date": settings["fetch_start"], "end_date": settings["end"],
                        "frequency": "d", "adjustflag": "3",
                    }))
                    bar, valuation = equity_daily(raw)
                    if bar.duplicated(["ticker", "trade_date"]).any():
                        raise ValueError("Duplicate stock daily keys")
                    write_parquet(bar, output / "stock_daily_bar" / f"{ticker}.parquet")
                    write_parquet(valuation, output / "stock_daily_valuation" / f"{ticker}.parquet")
                factor_raw = cache.load(bao, Request("producer_adjust_factor", "query_adjust_factor", {
                    "code": symbol, "start_date": "1990-01-01", "end_date": settings["end"],
                }))
                factor = factor_raw.rename(columns={
                    "code": "ticker", "dividOperateDate": "effective_date",
                    "foreAdjustFactor": "forward_factor", "backAdjustFactor": "backward_factor",
                    "adjustFactor": "adjust_factor",
                }).copy()
                if len(factor):
                    factor["ticker"] = tickers(factor.ticker)
                    factor["effective_date"] = dates(factor.effective_date)
                    for col in ("forward_factor", "backward_factor", "adjust_factor"):
                        factor[col] = numbers(factor[col])
                    factor = factor.sort_values("effective_date")
                    if factor.duplicated(["ticker", "effective_date"]).any():
                        raise ValueError("Duplicate adjustment factor dates")
                write_parquet(factor, output / "stock_adjust_factor" / f"{ticker}.parquet")
                state["daily"] = {"status": "ok", "rows": len(bar) if kind != "factors" else None,
                                  "factor_rows": len(factor),
                                  "first": str(bar.trade_date.min()) if kind != "factors" else None,
                                  "last": str(bar.trade_date.max()) if kind != "factors" else None}
            except Exception as exc:
                state["daily"] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
        (output / f"status_{kind}.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))
        print(ticker, json.dumps(state, ensure_ascii=False), flush=True)
    if bao is not None:
        bao.close()
    if ak is not None:
        def finance_job(ticker):
            code, exchange = ticker.split(".")
            indicator = cache.load(ak, Request("producer_financial_indicators", EM_INDICATORS,
                                               {"symbol": ticker, "indicator": "按报告期"}))
            cash = cache.load(cash_provider, Request("producer_financial_cash", "cash_report_limited",
                                                      {"symbol": exchange + code,
                                                       "start": "2018-01-01", "end": settings["end"]}))
            earnings, cashflow = statements(indicator, cash, ticker, sessions)
            capital = timed_records(cash, sessions)[[
                "report_period", "announcement_date", "vendor_update_date", "available_from",
                "CONSTRUCT_LONG_ASSET"]].rename(columns={"CONSTRUCT_LONG_ASSET": "capex_ytd_cny"})
            capital["capex_ytd_cny"] = pd.to_numeric(capital.capex_ytd_cny, errors="coerce")
            cashflow = cashflow.merge(capital, on=["report_period", "announcement_date",
                                                   "vendor_update_date", "available_from"],
                                      how="left", validate="one_to_one")
            for name, frame in (("financial_statements", earnings), ("financial_cash_amount", cashflow)):
                frame = frame.loc[pd.to_datetime(frame.report_period).between("2018-01-01", settings["end"])]
                if frame.duplicated(["ticker", "report_period", "announcement_date", "vendor_update_date"]).any():
                    raise ValueError(f"Conflicting {name} versions")
                write_parquet(frame, output / name / f"{ticker}.parquet")
            return {"status": "ok", "earnings_rows": len(earnings), "cash_rows": len(cashflow),
                    "earnings_pit_rows": int(earnings.available_from.notna().sum())}

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(finance_job, ticker): ticker for ticker in tickers_to_fetch}
            for future in as_completed(futures):
                ticker = futures[future]
                try:
                    state = future.result()
                except Exception as exc:
                    state = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
                status.setdefault(ticker, {})["finance"] = state
                (output / f"status_{kind}.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))
                print(ticker, json.dumps({"finance": state}, ensure_ascii=False), flush=True)
    return {"stocks": len(status), "daily_ok": sum(s.get("daily", {}).get("status") == "ok" for s in status.values()),
            "finance_ok": sum(s.get("finance", {}).get("status") == "ok" for s in status.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/commodity.yaml")
    parser.add_argument("--kind", choices=["daily", "factors", "finance", "all"], default="all")
    args = parser.parse_args()
    print(json.dumps(collect(args.config, args.kind), ensure_ascii=False, indent=2))
