from typing import NotRequired, TypedDict

from schemas.research import (
    AnalysisContext,
    CompanyFundamentalAnalysis,
    CompanyProfile,
    IndustryAnalysis,
    InvestmentRecommendation,
)


class CompanyResearchState(TypedDict):
    """公司研究工作流状态。"""

    company: str  # 用户输入的公司名称或股票代码
    analysis_context: NotRequired[AnalysisContext]  # 本次分析的统一上下文
    company_profile: NotRequired[CompanyProfile]  # 公司基础信息
    industry_analysis: NotRequired[IndustryAnalysis]  # 行业分析结果
    company_fundamental_analysis: NotRequired[CompanyFundamentalAnalysis]  # 公司基本面分析结果
    investment_recommendation: NotRequired[InvestmentRecommendation]  # 投资建议
