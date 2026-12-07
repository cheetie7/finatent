from collections.abc import Callable

from schemas.research import InvestmentRecommendation
from workflows.company_research.state import CompanyResearchState


def create_generate_investment_recommendation_node(
    llm,
    market_valuation_tool,
    valuation_analysis_tool,
) -> Callable[[CompanyResearchState], dict]:
    """创建投资建议生成节点。"""

    structured_llm = llm.with_structured_output(
        InvestmentRecommendation,
        method="function_calling",
    )

    def generate_investment_recommendation(
        state: CompanyResearchState,
    ) -> dict:
        market_data = market_valuation_tool.invoke(
            {"ticker": state["company_profile"].ticker}
        )
        valuation = valuation_analysis_tool.invoke(
            {
                "industry_data": state["industry_data"],
                "company_financials": state["company_financials"],
                "market_valuation_data": market_data,
            }
        )
        research_data = {
            "analysis_context": state["analysis_context"],
            "company_profile": state["company_profile"],
            "industry_analysis": state["industry_analysis"],
            "company_fundamental_analysis": state["company_fundamental_analysis"],
            "valuation_analysis": valuation,
        }
        recommendation = structured_llm.invoke(
            f"""根据全部研究结果生成投资建议。
研究结果：{research_data}"""
        )
        return {
            "market_valuation_data": market_data,
            "valuation_analysis": valuation,
            "investment_recommendation": recommendation,
        }

    return generate_investment_recommendation
