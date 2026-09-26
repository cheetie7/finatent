import os
from datetime import datetime

import pandas as pd
import tushare as ts
from langchain_core.tools import tool

from schemas.financial import CompanyFinancials, FinancialPeriod


def _normalize_ticker(ticker: str) -> str:
    ticker = ticker.upper()
    if "." in ticker:
        return ticker
    if ticker.startswith("6"):
        return f"{ticker}.SH"
    if ticker.startswith(("4", "8", "9")):
        return f"{ticker}.BJ"
    return f"{ticker}.SZ"


def _deduplicate(frame: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    return (
        frame.assign(
            _updated=frame["update_flag"].astype(str).eq("1").astype(int)
        )
        .sort_values(["_updated", "ann_date"], ascending=False)
        .drop_duplicates(["ts_code", "end_date"])
        [["ts_code", "end_date", *value_columns]]
    )


def _optional_float(value) -> float | None:
    return None if pd.isna(value) else float(value)


def _report_type(end_date: str) -> str:
    return {
        "0331": "Q1",
        "0630": "Q2",
        "0930": "Q3",
        "1231": "Q4",
    }[end_date[-4:]]


def _to_period(row: pd.Series, report_type: str) -> FinancialPeriod:
    return FinancialPeriod(
        period=datetime.strptime(row["end_date"], "%Y%m%d").date(),
        report_type=report_type,
        revenue=_optional_float(row.get("revenue")),
        net_income=_optional_float(row.get("net_income")),
        gross_margin=_optional_float(row.get("gross_margin")),
        roe=_optional_float(row.get("roe")),
        roic=_optional_float(row.get("roic")),
        cfo=_optional_float(row.get("cfo")),
        fcff=_optional_float(row.get("fcff")),
        fcfe=_optional_float(row.get("fcfe")),
        total_liabilities=_optional_float(row.get("total_liabilities")),
        interest_bearing_debt=_optional_float(row.get("interest_bearing_debt")),
        net_debt=_optional_float(row.get("net_debt")),
        eps=_optional_float(row.get("eps")),
    )


def _get_pro_client():
    token = os.getenv("TUSHARE_TOKEN")
    return ts.pro_api(token) if token else ts.pro_api()


@tool
def get_company_financials(
    company_name: str = "",
    ticker: str = "",
    annual_years: int = 5,
    quarterly_periods: int = 8,
) -> CompanyFinancials:
    """查询中国 A 股公司近年年度和季度财务数据。"""

    pro = _get_pro_client()
    basic = (
        pro.stock_basic(
            ts_code=_normalize_ticker(ticker),
            fields="ts_code,name",
        )
        if ticker
        else pro.stock_basic(name=company_name, fields="ts_code,name")
    ).iloc[0]
    ts_code = basic["ts_code"]

    income = _deduplicate(
        pro.income(
            ts_code=ts_code,
            fields=(
                "ts_code,ann_date,end_date,revenue,n_income_attr_p,update_flag"
            ),
        ),
        ["revenue", "n_income_attr_p"],
    ).rename(columns={"n_income_attr_p": "net_income"})
    cashflow = _deduplicate(
        pro.cashflow(
            ts_code=ts_code,
            fields="ts_code,ann_date,end_date,n_cashflow_act,update_flag",
        ),
        ["n_cashflow_act"],
    ).rename(columns={"n_cashflow_act": "cfo"})
    balance = _deduplicate(
        pro.balancesheet(
            ts_code=ts_code,
            fields="ts_code,ann_date,end_date,total_liab,update_flag",
        ),
        ["total_liab"],
    ).rename(columns={"total_liab": "total_liabilities"})
    indicators = _deduplicate(
        pro.fina_indicator(
            ts_code=ts_code,
            fields=(
                "ts_code,ann_date,end_date,grossprofit_margin,roe_waa,roe,"
                "roic,fcff,fcfe,interestdebt,netdebt,eps,update_flag"
            ),
        ),
        [
            "grossprofit_margin",
            "roe_waa",
            "roe",
            "roic",
            "fcff",
            "fcfe",
            "interestdebt",
            "netdebt",
            "eps",
        ],
    )
    indicators["roe"] = indicators["roe_waa"].fillna(indicators["roe"])
    indicators = indicators.rename(
        columns={
            "grossprofit_margin": "gross_margin",
            "interestdebt": "interest_bearing_debt",
            "netdebt": "net_debt",
        }
    ).drop(columns="roe_waa")

    financials = (
        income.merge(cashflow, on=["ts_code", "end_date"], how="outer")
        .merge(balance, on=["ts_code", "end_date"], how="outer")
        .merge(indicators, on=["ts_code", "end_date"], how="outer")
        .sort_values("end_date", ascending=False)
    )

    annual_rows = financials[financials["end_date"].str.endswith("1231")].head(
        annual_years
    )
    quarterly_rows = financials.head(quarterly_periods)

    return CompanyFinancials(
        company_name=basic["name"],
        ticker=ts_code,
        annual=[_to_period(row, "annual") for _, row in annual_rows.iterrows()],
        quarterly=[
            _to_period(row, _report_type(row["end_date"]))
            for _, row in quarterly_rows.iterrows()
        ],
    )
