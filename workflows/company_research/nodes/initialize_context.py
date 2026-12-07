from collections.abc import Callable
from datetime import date

from schemas.research import AnalysisContext
from workflows.company_research.state import CompanyResearchState


def create_initialize_context_node(
    llm,
) -> Callable[[CompanyResearchState], dict[str, AnalysisContext]]:
    """创建初始化分析上下文节点。"""

    structured_llm = llm.with_structured_output(
        AnalysisContext,
        method="function_calling",
    )

    def initialize_context(
        state: CompanyResearchState,
    ) -> dict[str, AnalysisContext]:
        context = structured_llm.invoke(
            f"""为中国 A 股公司研究初始化分析上下文。
用户输入的公司：{state["company"]}
当前日期：{date.today().isoformat()}
预测期限固定为 1 year，请生成分析日期和数据截止日期。"""
        )
        return {"analysis_context": context}

    return initialize_context
