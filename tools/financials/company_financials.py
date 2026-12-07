import akshare as ak
import pandas as pd
from langchain_core.tools import tool

from schemas.financial import CompanyFinancials, FinancialPeriod
from tools.stock_lookup import prefixed_ticker, resolve_ticker


def _optional_float(value) -> float | None:
    return None if pd.isna(value) else float(value)


def _report_type(period: pd.Timestamp) -> str:
    return {3: "Q1", 6: "Q2", 9: "Q3", 12: "Q4"}[period.month]


def _by_period(frame: pd.DataFrame) -> dict[pd.Timestamp, pd.Series]:
    frame = frame.copy()
    frame["REPORT_DATE"] = pd.to_datetime(frame["REPORT_DATE"])
    frame = frame.sort_values("REPORT_DATE", ascending=False).drop_duplicates(
        "REPORT_DATE"
    )
    return {row["REPORT_DATE"]: row for _, row in frame.iterrows()}


def _to_period(
    row: pd.Series,
    balance: pd.Series,
    cashflow: pd.Series,
    report_type: str,
) -> FinancialPeriod:
    return FinancialPeriod(
        period=row["REPORT_DATE"].date(),
        report_type=report_type,
        revenue=_optional_float(row.get("TOTALOPERATEREVE")),
        net_income=_optional_float(row.get("PARENTNETPROFIT")),
        gross_margin=_optional_float(row.get("XSMLL")),
        roe=_optional_float(row.get("ROEJQ")),
        roic=_optional_float(row.get("ROIC")),
        cfo=_optional_float(cashflow.get("NETCASH_OPERATE")),
        fcff=None,
        fcfe=None,
        total_liabilities=_optional_float(balance.get("TOTAL_LIABILITIES")),
        interest_bearing_debt=None,
        net_debt=None,
        eps=_optional_float(row.get("EPSJB")),
    )


@tool
def get_company_financials(
    company_name: str = "",
    ticker: str = "",
    annual_years: int = 5,
    quarterly_periods: int = 8,
) -> CompanyFinancials:
    """查询中国 A 股公司近年年度和季度财务数据。"""

    ts_code = resolve_ticker(company_name, ticker)
    symbol = prefixed_ticker(ts_code)
    indicators = ak.stock_financial_analysis_indicator_em(
        symbol=ts_code,
        indicator="按报告期",
    )
    indicators["REPORT_DATE"] = pd.to_datetime(indicators["REPORT_DATE"])
    indicators = indicators.sort_values("REPORT_DATE", ascending=False).drop_duplicates(
        "REPORT_DATE"
    )
    balances = _by_period(ak.stock_balance_sheet_by_report_em(symbol=symbol))
    cashflows = _by_period(ak.stock_cash_flow_sheet_by_report_em(symbol=symbol))

    annual_rows = indicators[indicators["REPORT_DATE"].dt.month == 12].head(
        annual_years
    )
    quarterly_rows = indicators.head(quarterly_periods)

    def build(row: pd.Series, report_type: str) -> FinancialPeriod:
        period = row["REPORT_DATE"]
        return _to_period(
            row,
            balances.get(period, pd.Series(dtype=object)),
            cashflows.get(period, pd.Series(dtype=object)),
            report_type,
        )

    return CompanyFinancials(
        company_name=indicators.iloc[0]["SECURITY_NAME_ABBR"],
        ticker=ts_code,
        annual=[build(row, "annual") for _, row in annual_rows.iterrows()],
        quarterly=[
            build(row, _report_type(row["REPORT_DATE"]))
            for _, row in quarterly_rows.iterrows()
        ],
    )
