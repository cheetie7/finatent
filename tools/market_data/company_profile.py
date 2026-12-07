import akshare as ak
import pandas as pd
from langchain_core.tools import tool

from schemas.research import CompanyProfile
from tools.stock_lookup import exchange_name, plain_ticker, resolve_ticker


@tool
def get_company_profile(
    company_name: str = "",
    ticker: str = "",
) -> CompanyProfile:
    """根据公司名称或股票代码查询中国 A 股公司基本信息。"""

    ts_code = resolve_ticker(company_name, ticker)
    code = plain_ticker(ts_code)
    company = ak.stock_profile_cninfo(symbol=code).iloc[0]
    valuation = ak.stock_value_em(symbol=code).sort_values("数据日期").iloc[-1]

    return CompanyProfile(
        company_name=company["A股简称"],
        ticker=ts_code,
        exchange=exchange_name(ts_code),
        industry=company["所属行业"],
        primary_business=company["主营业务"],
        market_cap=float(valuation["总市值"]),
        market_cap_currency="CNY",
        market_cap_as_of=pd.to_datetime(valuation["数据日期"]).date(),
        listing_date=pd.to_datetime(company["上市日期"]).date(),
    )
