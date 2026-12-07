import akshare as ak
import pandas as pd
from langchain_core.tools import tool

from schemas.valuation import MarketValuationData
from tools.stock_lookup import plain_ticker, resolve_ticker


def _optional_float(value) -> float | None:
    return None if pd.isna(value) else float(value)


@tool
def get_market_valuation_data(
    company_name: str = "",
    ticker: str = "",
) -> MarketValuationData:
    """查询公司当前估值和最近十二个季度的历史市盈率区间。"""

    ts_code = resolve_ticker(company_name, ticker)
    history = ak.stock_value_em(symbol=plain_ticker(ts_code)).sort_values("数据日期")
    history["数据日期"] = pd.to_datetime(history["数据日期"])
    latest = history.iloc[-1]
    quarterly_pe = (
        history.dropna(subset=["PE(TTM)"])
        .groupby(history["数据日期"].dt.to_period("Q"))
        .tail(1)["PE(TTM)"]
        .tail(12)
    )

    return MarketValuationData(
        current_price=_optional_float(latest["当日收盘价"]),
        pe_ttm=_optional_float(latest["PE(TTM)"]),
        pb=_optional_float(latest["市净率"]),
        historical_pe_median=_optional_float(quarterly_pe.quantile(0.50)),
        historical_pe_low=_optional_float(quarterly_pe.quantile(0.25)),
        historical_pe_high=_optional_float(quarterly_pe.quantile(0.75)),
    )
