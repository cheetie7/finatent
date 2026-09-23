from collections.abc import Callable

from schemas.research import InvestmentRecommendation
from workflows.company_research.state import CompanyResearchState


def create_generate_investment_recommendation_node(
    llm,
    recommendation_analysis_tool,
) -> Callable[[CompanyResearchState], dict[str, InvestmentRecommendation]]:
    """创建投资建议生成节点。"""

    structured_llm = llm.with_structured_output(InvestmentRecommendation)

    def generate_investment_recommendation(
        state: CompanyResearchState,
    ) -> dict[str, InvestmentRecommendation]:
        research_data = {
            "analysis_context": state["analysis_context"],
            "company_profile": state["company_profile"],
            "industry_analysis": state["industry_analysis"],
            "company_fundamental_analysis": state["company_fundamental_analysis"],
        }
        analysis_data = recommendation_analysis_tool.invoke(research_data)
        recommendation = structured_llm.invoke(
            f"""根据全部研究结果生成投资建议。
研究结果：{research_data}
分析工具结果：{analysis_data}"""
        )
        return {"investment_recommendation": recommendation}

    return generate_investment_recommendation
