from datetime import datetime

import tushare as ts
from langchain_core.tools import tool

from schemas.research import CompanyProfile


def _normalize_ticker(ticker: str) -> str:
    ticker = ticker.upper()
    if "." in ticker:
        return ticker
    if ticker.startswith("6"):
        return f"{ticker}.SH"
    if ticker.startswith(("4", "8", "9")):
        return f"{ticker}.BJ"
    return f"{ticker}.SZ"


def _parse_date(value: str):
    return datetime.strptime(str(value), "%Y%m%d").date()


@tool
def get_company_profile(
    company_name: str = "",
    ticker: str = "",
) -> CompanyProfile:
    """根据公司名称或股票代码查询中国 A 股公司基本信息。"""

    pro = ts.pro_api()
    fields = "ts_code,name,exchange,industry,list_date"
    basic = (
        pro.stock_basic(ts_code=_normalize_ticker(ticker), fields=fields)
        if ticker
        else pro.stock_basic(name=company_name, fields=fields)
    ).iloc[0]

    ts_code = basic["ts_code"]
    company = pro.stock_company(
        ts_code=ts_code,
        fields="ts_code,main_business",
    ).iloc[0]
    daily = pro.daily_basic(
        ts_code=ts_code,
        fields="ts_code,trade_date,total_mv",
    ).sort_values("trade_date", ascending=False).iloc[0]

    return CompanyProfile(
        company_name=basic["name"],
        ticker=ts_code,
        exchange=basic["exchange"],
        industry=basic["industry"],
        primary_business=company["main_business"],
        market_cap=float(daily["total_mv"]) * 10_000,
        market_cap_currency="CNY",
        market_cap_as_of=_parse_date(daily["trade_date"]),
        listing_date=_parse_date(basic["list_date"]),
    )
