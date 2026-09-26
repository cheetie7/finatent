from langgraph.graph import END, START, StateGraph

from tools.calculator import create_valuation_analysis_tool
from tools.financials import get_company_financials
from tools.market_data import (
    get_company_profile,
    get_industry_data,
    get_market_valuation_data,
)
from workflows.company_research.nodes.analyze_company_fundamentals import (
    create_analyze_company_fundamentals_node,
)
from workflows.company_research.nodes.analyze_industry import (
    create_analyze_industry_node,
)
from workflows.company_research.nodes.build_company_profile import (
    create_build_company_profile_node,
)
from workflows.company_research.nodes.generate_investment_recommendation import (
    create_generate_investment_recommendation_node,
)
from workflows.company_research.nodes.initialize_context import (
    create_initialize_context_node,
)
from workflows.company_research.state import CompanyResearchState


def build_company_research_graph(
    llm,
    fundamental_analysis_tool,
):
    """构建公司研究工作流。"""

    graph = StateGraph(CompanyResearchState)
    graph.add_node("InitializeContext", create_initialize_context_node(llm))
    graph.add_node(
        "BuildCompanyProfile",
        create_build_company_profile_node(get_company_profile),
    )
    graph.add_node(
        "AnalyzeIndustry",
        create_analyze_industry_node(llm, get_industry_data),
    )
    graph.add_node(
        "AnalyzeCompanyFundamentals",
        create_analyze_company_fundamentals_node(
            llm,
            get_company_financials,
            fundamental_analysis_tool,
        ),
    )
    graph.add_node(
        "GenerateInvestmentRecommendation",
        create_generate_investment_recommendation_node(
            llm,
            get_market_valuation_data,
            create_valuation_analysis_tool(llm),
        ),
    )

    graph.add_edge(START, "InitializeContext")
    graph.add_edge("InitializeContext", "BuildCompanyProfile")
    graph.add_edge("BuildCompanyProfile", "AnalyzeIndustry")
    graph.add_edge("AnalyzeIndustry", "AnalyzeCompanyFundamentals")
    graph.add_edge(
        "AnalyzeCompanyFundamentals",
        "GenerateInvestmentRecommendation",
    )
    graph.add_edge("GenerateInvestmentRecommendation", END)

    return graph.compile()
