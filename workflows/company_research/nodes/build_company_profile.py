from collections.abc import Callable

from schemas.research import CompanyProfile
from workflows.company_research.state import CompanyResearchState


def create_build_company_profile_node(
    company_profile_tool,
) -> Callable[[CompanyResearchState], dict[str, CompanyProfile]]:
    """创建公司基础信息节点。"""

    def build_company_profile(
        state: CompanyResearchState,
    ) -> dict[str, CompanyProfile]:
        company = state["company"]
        lookup = (
            {"ticker": company}
            if company.split(".")[0].isdigit()
            else {"company_name": company}
        )
        return {"company_profile": company_profile_tool.invoke(lookup)}

    return build_company_profile
