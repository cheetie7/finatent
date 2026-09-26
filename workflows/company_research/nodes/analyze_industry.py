from collections.abc import Callable

from schemas.research import IndustryAnalysis
from workflows.company_research.state import CompanyResearchState


def create_analyze_industry_node(
    llm,
    industry_data_tool,
) -> Callable[[CompanyResearchState], dict[str, IndustryAnalysis]]:
    """创建行业分析节点。"""

    structured_llm = llm.with_structured_output(IndustryAnalysis)

    def analyze_industry(
        state: CompanyResearchState,
    ) -> dict[str, IndustryAnalysis]:
        profile = state["company_profile"]
        industry_data = industry_data_tool.invoke(
            {
                "company_name": profile.company_name,
                "ticker": profile.ticker,
                "industry_name": profile.industry,
            }
        )
        analysis = structured_llm.invoke(
            f"""根据分析上下文、公司信息和查询结果分析公司所属行业。
分析上下文：{state["analysis_context"]}
公司信息：{profile}
行业查询结果：{industry_data}"""
        )
        return {"industry_analysis": analysis}

    return analyze_industry
