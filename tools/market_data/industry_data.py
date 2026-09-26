import os
from datetime import date, timedelta

import pandas as pd
import tushare as ts
from langchain_core.tools import tool

from schemas.research import IndustryData
from tools.financials import get_company_financials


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


def _classification(pro, index_code: str) -> pd.DataFrame:
    return pro.index_classify(
        index_code=index_code,
        src="SW2021",
    )


def _industry_from_stock(pro, ts_code: str) -> pd.Series:
    member = pro.index_member_all(ts_code=ts_code, is_new="Y").iloc[0]
    if pd.notna(member["l2_code"]):
        level_two = _classification(pro, member["l2_code"])
        if not level_two.empty and str(level_two.iloc[0]["is_pub"]) == "1":
            return level_two.iloc[0]
    return _classification(pro, member["l1_code"]).iloc[0]


def _industry_from_name(pro, industry_name: str) -> pd.Series:
    level_two = pro.index_classify(level="L2", src="SW2021")
    matches = level_two[level_two["industry_name"] == industry_name]
    if not matches.empty and str(matches.iloc[0]["is_pub"]) == "1":
        return matches.iloc[0]

    level_one = pro.index_classify(level="L1", src="SW2021")
    if not matches.empty:
        parent_code = matches.iloc[0]["parent_code"]
        return level_one[level_one["industry_code"] == parent_code].iloc[0]
    return level_one[level_one["industry_name"] == industry_name].iloc[0]


def _resolve_industry(
    pro,
    company_name: str,
    ticker: str,
    industry_name: str,
) -> pd.Series:
    if ticker or company_name:
        stock = (
            pro.stock_basic(
                ts_code=_normalize_ticker(ticker),
                fields="ts_code",
            )
            if ticker
            else pro.stock_basic(name=company_name, fields="ts_code")
        ).iloc[0]
        return _industry_from_stock(pro, stock["ts_code"])
    return _industry_from_name(pro, industry_name)


def _get_constituents(pro, industry: pd.Series) -> list[str]:
    level_field = "l2_code" if industry["level"] == "L2" else "l1_code"
    members = pro.index_member_all(
        **{level_field: industry["index_code"], "is_new": "Y"}
    )
    return sorted(members["ts_code"].dropna().unique().tolist())


def _optional_float(value) -> float | None:
    return None if pd.isna(value) else float(value)


def _period_return(history: pd.DataFrame, offset: pd.DateOffset) -> float | None:
    latest = history.iloc[-1]
    previous = history[history["trade_date"] <= latest["trade_date"] - offset]
    if previous.empty or previous.iloc[-1]["close"] == 0:
        return None
    return float((latest["close"] / previous.iloc[-1]["close"] - 1) * 100)


def _market_data(pro, industry_code: str):
    start_date = (date.today() - timedelta(days=400)).strftime("%Y%m%d")
    history = pro.sw_daily(
        ts_code=industry_code,
        start_date=start_date,
        fields="ts_code,trade_date,close,pe,pb,total_mv",
    ).sort_values("trade_date")
    if history.empty:
        return {
            "trade_date": None,
            "total_market_cap": None,
            "pe": None,
            "pb": None,
            "return_1m": None,
            "return_3m": None,
            "return_1y": None,
        }
    history["trade_date"] = pd.to_datetime(history["trade_date"])
    latest = history.iloc[-1]
    return {
        "trade_date": latest["trade_date"].strftime("%Y%m%d"),
        "total_market_cap": (
            None
            if pd.isna(latest["total_mv"])
            else float(latest["total_mv"]) * 10_000
        ),
        "pe": _optional_float(latest["pe"]),
        "pb": _optional_float(latest["pb"]),
        "return_1m": _period_return(history, pd.DateOffset(months=1)),
        "return_3m": _period_return(history, pd.DateOffset(months=3)),
        "return_1y": _period_return(history, pd.DateOffset(years=1)),
    }


def _market_cap_weights(
    pro,
    constituents: list[str],
    trade_date: str | None,
) -> dict[str, float]:
    if trade_date is None:
        return {}
    daily = pro.daily_basic(
        trade_date=trade_date,
        fields="ts_code,total_mv",
    )
    daily = daily[daily["ts_code"].isin(constituents)].dropna(subset=["total_mv"])
    return dict(zip(daily["ts_code"], daily["total_mv"] * 10_000))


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
            (
                _growth(
                    latest.revenue,
                    previous.revenue if previous else None,
                ),
                weight,
            )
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

    pro = _get_pro_client()
    industry = _resolve_industry(pro, company_name, ticker, industry_name)
    constituents = _get_constituents(pro, industry)
    market = _market_data(pro, industry["index_code"])
    weights = _market_cap_weights(pro, constituents, market["trade_date"])
    financials = _aggregate_financials(constituents, weights)
    total_market_cap = market["total_market_cap"] or sum(weights.values()) or None

    return IndustryData(
        industry_name=industry["industry_name"],
        industry_code=industry["index_code"],
        industry_level=industry["level"],
        constituent_count=len(constituents),
        constituents=constituents,
        total_market_cap=total_market_cap,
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
