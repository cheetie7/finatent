from collections.abc import Callable

from schemas.research import CompanyProfile
from workflows.company_research.state import CompanyResearchState


def create_build_company_profile_node(
    llm,
    company_lookup_tool,
) -> Callable[[CompanyResearchState], dict[str, CompanyProfile]]:
    """创建公司基础信息节点。"""

    structured_llm = llm.with_structured_output(CompanyProfile)

    def build_company_profile(
        state: CompanyResearchState,
    ) -> dict[str, CompanyProfile]:
        company_data = company_lookup_tool.invoke(state["company"])
        profile = structured_llm.invoke(
            f"""根据查询结果构建中国 A 股公司基础信息。
用户输入的公司：{state["company"]}
查询结果：{company_data}"""
        )
        return {"company_profile": profile}

    return build_company_profile
