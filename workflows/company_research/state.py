from typing import NotRequired, TypedDict

from schemas.financial import CompanyFinancials
from schemas.research import (
    AnalysisContext,
    CompanyFundamentalAnalysis,
    CompanyProfile,
    IndustryAnalysis,
    IndustryData,
    InvestmentRecommendation,
)
from schemas.valuation import MarketValuationData, ValuationAnalysis


class WorkflowError(TypedDict):
    """工作流错误信息。"""

    step: str  # 出错步骤
    error_type: str  # 错误类型
    message: str  # 错误信息


class CompanyResearchState(TypedDict):
    """公司研究工作流状态。"""

    company: str  # 用户输入的公司名称或股票代码
    current_step: NotRequired[str]  # 当前步骤
    status: NotRequired[str]  # 工作流状态
    errors: NotRequired[list[WorkflowError]]  # 错误列表
    analysis_context: NotRequired[AnalysisContext]  # 本次分析的统一上下文
    company_profile: NotRequired[CompanyProfile]  # 公司基础信息
    industry_data: NotRequired[IndustryData]  # 行业原始数据
    industry_analysis: NotRequired[IndustryAnalysis]  # 行业分析结果
    company_financials: NotRequired[CompanyFinancials]  # 公司财务数据
    company_fundamental_analysis: NotRequired[CompanyFundamentalAnalysis]  # 公司基本面分析结果
    market_valuation_data: NotRequired[MarketValuationData]  # 市场估值数据
    valuation_analysis: NotRequired[ValuationAnalysis]  # 情景估值分析
    investment_recommendation: NotRequired[InvestmentRecommendation]  # 投资建议
