import akshare as ak
import pandas as pd
from langchain_core.tools import tool

from schemas.research import IndustryData
from tools.financials import get_company_financials
from tools.stock_lookup import normalize_ticker, plain_ticker, resolve_ticker


def _optional_float(value) -> float | None:
    return None if pd.isna(value) else float(value)


def _constituents(
    industry_code: str,
) -> tuple[list[str], dict[str, float]]:
    members = ak.index_component_sw(symbol=plain_ticker(industry_code))
    members["ticker"] = members["证券代码"].map(
        lambda code: normalize_ticker(str(code).zfill(6))
    )
    constituents = sorted(members["ticker"].unique().tolist())
    weights = dict(
        members.dropna(subset=["最新权重"])[["ticker", "最新权重"]].values
    )
    return constituents, weights


def _resolve_industry(
    company_name: str,
    ticker: str,
    industry_name: str,
) -> tuple[pd.Series, list[str], dict[str, float], str]:
    levels = [
        (ak.sw_index_second_info(), "L2"),
        (ak.sw_index_first_info(), "L1"),
    ]

    if industry_name:
        for industries, level in levels:
            matches = industries[industries["行业名称"] == industry_name]
            if not matches.empty:
                industry = matches.iloc[0]
                constituents, weights = _constituents(industry["行业代码"])
                return industry, constituents, weights, level

    ts_code = resolve_ticker(company_name, ticker)
    for industries, level in levels:
        for _, industry in industries.iterrows():
            constituents, weights = _constituents(industry["行业代码"])
            if ts_code in constituents:
                return industry, constituents, weights, level

    raise ValueError(f"未找到 {ts_code} 对应的申万行业")


def _period_return(history: pd.DataFrame, offset: pd.DateOffset) -> float | None:
    latest = history.iloc[-1]
    previous = history[history["日期"] <= latest["日期"] - offset]
    if previous.empty or previous.iloc[-1]["收盘"] == 0:
        return None
    return float((latest["收盘"] / previous.iloc[-1]["收盘"] - 1) * 100)


def _market_data(industry: pd.Series) -> dict[str, float | None]:
    history = ak.index_hist_sw(
        symbol=plain_ticker(industry["行业代码"]),
        period="day",
    ).sort_values("日期")
    history["日期"] = pd.to_datetime(history["日期"])

    return {
        "pe": _optional_float(industry["TTM(滚动)市盈率"]),
        "pb": _optional_float(industry["市净率"]),
        "return_1m": _period_return(history, pd.DateOffset(months=1)),
        "return_3m": _period_return(history, pd.DateOffset(months=3)),
        "return_1y": _period_return(history, pd.DateOffset(years=1)),
    }


def _growth(current: float | None, previous: float | None) -> float | None:
    if current is None or previous in (None, 0):
        return None
    return (current / previous - 1) * 100


def _aggregate(values: list[tuple[float | None, float | None]]) -> float | None:
    values = [(value, weight) for value, weight in values if value is not None]
    if not values:
        return None
    if all(weight is not None for _, weight in values):
        total_weight = sum(weight for _, weight in values)
        if total_weight:
            return sum(value * weight for value, weight in values) / total_weight
    return sum(value for value, _ in values) / len(values)


def _aggregate_financials(
    constituents: list[str],
    weights: dict[str, float],
) -> dict[str, float | None]:
    metrics = {
        "revenue_growth": [],
        "net_income_growth": [],
        "gross_margin": [],
        "roe": [],
    }
    for ticker in constituents:
        financials = get_company_financials.invoke(
            {"ticker": ticker, "annual_years": 2, "quarterly_periods": 0}
        )
        if not financials.annual:
            continue
        latest = financials.annual[0]
        previous = financials.annual[1] if len(financials.annual) > 1 else None
        weight = weights.get(ticker)
        metrics["revenue_growth"].append(
            (_growth(latest.revenue, previous.revenue if previous else None), weight)
        )
        metrics["net_income_growth"].append(
            (
                _growth(
                    latest.net_income,
                    previous.net_income if previous else None,
                ),
                weight,
            )
        )
        metrics["gross_margin"].append((latest.gross_margin, weight))
        metrics["roe"].append((latest.roe, weight))
    return {name: _aggregate(values) for name, values in metrics.items()}


@tool
def get_industry_data(
    company_name: str = "",
    ticker: str = "",
    industry_name: str = "",
) -> IndustryData:
    """查询申万行业信息、行情、估值和聚合财务指标。"""

    industry, constituents, weights, level = _resolve_industry(
        company_name,
        ticker,
        industry_name,
    )
    market = _market_data(industry)
    financials = _aggregate_financials(constituents, weights)

    return IndustryData(
        industry_name=industry["行业名称"],
        industry_code=industry["行业代码"],
        industry_level=level,
        constituent_count=len(constituents),
        constituents=constituents,
        total_market_cap=None,
        pe=market["pe"],
        pb=market["pb"],
        return_1m=market["return_1m"],
        return_3m=market["return_3m"],
        return_1y=market["return_1y"],
        revenue_growth=financials["revenue_growth"],
        net_income_growth=financials["net_income_growth"],
        gross_margin=financials["gross_margin"],
        roe=financials["roe"],
    )
