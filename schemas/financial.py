from datetime import date

from pydantic import BaseModel


class FinancialPeriod(BaseModel):
    """单个报告期的财务数据。"""

    period: date  # 报告期
    report_type: str  # 报告类型
    revenue: float | None  # 营业收入
    net_income: float | None  # 归母净利润
    gross_margin: float | None  # 毛利率
    roe: float | None  # 净资产收益率
    roic: float | None  # 投入资本回报率
    cfo: float | None  # 经营活动现金流量净额
    fcff: float | None  # 企业自由现金流量
    fcfe: float | None  # 股权自由现金流量
    total_liabilities: float | None  # 总负债
    interest_bearing_debt: float | None  # 带息债务
    net_debt: float | None  # 净债务
    eps: float | None  # 每股收益


class CompanyFinancials(BaseModel):
    """公司年度和季度财务数据。"""

    company_name: str  # 公司名称
    ticker: str  # 股票代码
    annual: list[FinancialPeriod]  # 年度财务数据
    quarterly: list[FinancialPeriod]  # 季度财务数据
