from collections.abc import Callable

from schemas.research import CompanyFundamentalAnalysis
from workflows.company_research.state import CompanyResearchState


def create_analyze_company_fundamentals_node(
    llm,
    company_financials_tool,
    fundamental_analysis_tool,
) -> Callable[[CompanyResearchState], dict]:
    """创建公司基本面分析节点。"""

    structured_llm = llm.with_structured_output(CompanyFundamentalAnalysis)

    def analyze_company_fundamentals(
        state: CompanyResearchState,
    ) -> dict:
        profile = state["company_profile"]
        company_data = company_financials_tool.invoke({"ticker": profile.ticker})
        analysis_data = fundamental_analysis_tool.invoke(company_data)
        analysis = structured_llm.invoke(
            f"""根据前序研究结果和公司数据分析公司基本面。
分析上下文：{state["analysis_context"]}
公司信息：{profile}
行业分析：{state["industry_analysis"]}
公司数据：{company_data}
分析结果：{analysis_data}"""
        )
        return {
            "company_financials": company_data,
            "company_fundamental_analysis": analysis,
        }

    return analyze_company_fundamentals
