from datetime import date
from typing import Literal

from pydantic import BaseModel


class AnalysisContext(BaseModel):
    """本次分析使用的统一上下文。"""

    analysis_date: date  # 分析日期
    forecast_horizon: Literal["1 year"] = "1 year"  # 预测期限
    data_cutoff_date: date  # 数据截止日期


class CompanyProfile(BaseModel):
    """公司基础信息。"""

    company_name: str  # 公司名称
    ticker: str  # 股票代码
    exchange: str  # 交易所
    industry: str  # 所属行业
    primary_business: str  # 主营业务
    market_cap: float  # 市值
    market_cap_currency: str = "CNY"  # 市值币种
    market_cap_as_of: date  # 市值对应日期
    listing_date: date  # 上市时间


class IndustryData(BaseModel):
    """申万行业基础数据。"""

    industry_name: str  # 行业名称
    industry_code: str  # 行业指数代码
    industry_level: str  # 行业层级
    constituent_count: int  # 成分股数量
    constituents: list[str]  # 成分股代码
    total_market_cap: float | None  # 行业总市值
    pe: float | None  # 行业市盈率
    pb: float | None  # 行业市净率
    return_1m: float | None  # 近一个月收益率
    return_3m: float | None  # 近三个月收益率
    return_1y: float | None  # 近一年收益率
    revenue_growth: float | None  # 营业收入增长率
    net_income_growth: float | None  # 归母净利润增长率
    gross_margin: float | None  # 毛利率
    roe: float | None  # 净资产收益率


class IndustryAnalysis(BaseModel):
    """公司所属行业的整体分析。"""

    industry_name: str  # 行业名称
    stage_or_cycle: str  # 行业阶段或周期
    market_size_and_growth: str  # 市场规模与增速
    core_demand_drivers: list[str]  # 核心需求驱动因素
    supply: str  # 供给情况
    competitive_landscape: str  # 竞争格局
    key_risks: list[str]  # 行业主要风险
    overall_assessment: str  # 行业总体判断


class CompanyFundamentalAnalysis(BaseModel):
    """公司基本面与财务表现分析。"""

    business_model: str  # 商业模式
    business_segments: list[str]  # 主营业务拆分
    revenue_and_profit_growth: str  # 营收与利润增长
    gross_margin_roe_roic: str  # 毛利率、ROE 与 ROIC
    cash_flow: str  # 现金流
    debt: str  # 负债情况
    market_share: str  # 市场份额
    core_competencies: list[str]  # 核心竞争力
    financial_risks_and_anomalies: list[str]  # 财务风险与异常
    future_growth_drivers: list[str]  # 未来增长驱动因素
    fundamental_summary: str  # 公司基本面总结


class InvestmentRecommendation(BaseModel):
    """基于研究结论形成的投资建议。"""

    core_investment_thesis: list[str]  # 核心投资逻辑
    current_valuation_assessment: str  # 当前估值判断
    future_catalysts: list[str]  # 未来催化剂
    key_risks: list[str]  # 核心风险
    bull_case: str  # 乐观情景判断
    base_case: str  # 基准情景判断
    bear_case: str  # 悲观情景判断
    investment_conclusion: str  # 投资结论
    conclusion_basis: list[str]  # 结论依据
