import os
from datetime import date, timedelta

import pandas as pd
import tushare as ts
from langchain_core.tools import tool

from schemas.valuation import MarketValuationData


def _normalize_ticker(ticker: str) -> str:
    ticker = ticker.upper()
    if "." in ticker:
        return ticker
    if ticker.startswith("6"):
        return f"{ticker}.SH"
    if ticker.startswith(("4", "8", "9")):
        return f"{ticker}.BJ"
    return f"{ticker}.SZ"


def _get_pro_client():
    token = os.getenv("TUSHARE_TOKEN")
    return ts.pro_api(token) if token else ts.pro_api()


def _optional_float(value) -> float | None:
    return None if pd.isna(value) else float(value)


@tool
def get_market_valuation_data(
    company_name: str = "",
    ticker: str = "",
) -> MarketValuationData:
    """查询公司当前估值和最近十二个季度的历史市盈率区间。"""

    pro = _get_pro_client()
    ts_code = (
        _normalize_ticker(ticker)
        if ticker
        else pro.stock_basic(name=company_name, fields="ts_code").iloc[0]["ts_code"]
    )
    start_date = (date.today() - timedelta(days=365 * 4)).strftime("%Y%m%d")
    history = pro.daily_basic(
        ts_code=ts_code,
        start_date=start_date,
        fields="ts_code,trade_date,close,pe_ttm,pb",
    ).sort_values("trade_date")
    history["trade_date"] = pd.to_datetime(history["trade_date"])
    latest = history.iloc[-1]
    quarterly_pe = (
        history.dropna(subset=["pe_ttm"])
        .groupby(history["trade_date"].dt.to_period("Q"))
        .tail(1)["pe_ttm"]
        .tail(12)
    )

    return MarketValuationData(
        current_price=_optional_float(latest["close"]),
        pe_ttm=_optional_float(latest["pe_ttm"]),
        pb=_optional_float(latest["pb"]),
        historical_pe_median=_optional_float(quarterly_pe.quantile(0.50)),
        historical_pe_low=_optional_float(quarterly_pe.quantile(0.25)),
        historical_pe_high=_optional_float(quarterly_pe.quantile(0.75)),
    )
