from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from workflows.company_research.state import CompanyResearchState


_LABELS = {
    "analysis_date": "分析日期", "forecast_horizon": "预测期限",
    "data_cutoff_date": "数据截止日期", "company_name": "公司名称",
    "ticker": "股票代码", "exchange": "交易所", "industry": "所属行业",
    "primary_business": "主营业务", "market_cap": "市值（元）",
    "market_cap_currency": "市值币种", "market_cap_as_of": "市值对应日期",
    "listing_date": "上市日期", "industry_name": "行业名称",
    "industry_code": "行业指数代码", "industry_level": "行业层级",
    "constituent_count": "成分股数量", "constituents": "成分股代码",
    "total_market_cap": "行业总市值（元）", "pe": "行业市盈率",
    "pb": "市净率", "return_1m": "近一个月收益率（%）",
    "return_3m": "近三个月收益率（%）", "return_1y": "近一年收益率（%）",
    "revenue_growth": "营收增长率", "net_income_growth": "净利润增长率（%）",
    "gross_margin": "毛利率（%）", "roe": "ROE（%）",
    "stage_or_cycle": "行业阶段 / 周期", "market_size_and_growth": "市场规模与增速",
    "core_demand_drivers": "核心需求驱动因素", "supply": "供给情况",
    "competitive_landscape": "竞争格局", "overall_assessment": "行业总体判断",
    "business_model": "商业模式", "business_segments": "主营业务拆分",
    "revenue_and_profit_growth": "营收 / 利润增长",
    "gross_margin_roe_roic": "毛利率 / ROE / ROIC", "cash_flow": "现金流",
    "debt": "负债情况", "market_share": "市场份额",
    "core_competencies": "核心竞争力", "financial_risks_and_anomalies": "财务风险 / 异常",
    "future_growth_drivers": "未来增长驱动因素", "fundamental_summary": "公司基本面总结",
    "current_price": "当前股价（元）", "pe_ttm": "当前滚动市盈率",
    "historical_pe_median": "历史市盈率中位数",
    "historical_pe_low": "历史市盈率25分位数",
    "historical_pe_high": "历史市盈率75分位数",
    "bear": "Bear 悲观情景", "base": "Base 基准情景", "bull": "Bull 乐观情景",
    "expected_net_margin": "预期净利率", "target_pe": "目标市盈率",
    "future_revenue": "预测营业收入（元）", "future_net_income": "预测归母净利润（元）",
    "future_eps": "预测每股收益（元）", "target_price": "目标价格（元）",
    "upside_downside": "相对当前价格的涨跌空间",
    "earnings_rationale": "盈利预测依据", "pe_rationale": "目标市盈率依据",
    "valuation_summary": "估值总结", "key_assumptions": "核心假设",
    "core_investment_thesis": "核心投资逻辑",
    "current_valuation_assessment": "当前估值判断", "future_catalysts": "未来催化剂",
    "key_risks": "核心风险", "bull_case": "乐观情景判断",
    "base_case": "基准情景判断", "bear_case": "悲观情景判断",
    "investment_conclusion": "投资结论", "conclusion_basis": "结论依据",
    "annual": "年度财务数据", "quarterly": "季度财务数据",
    "period": "报告期", "report_type": "报告类型", "revenue": "营业收入（元）",
    "net_income": "归母净利润（元）", "roic": "ROIC（%）",
    "cfo": "经营现金流净额（元）", "fcff": "企业自由现金流（元）",
    "fcfe": "股权自由现金流（元）", "total_liabilities": "总负债（元）",
    "interest_bearing_debt": "带息债务（元）", "net_debt": "净债务（元）",
    "eps": "每股收益（元）",
}


def _value(value, field: str, model: BaseModel) -> str:
    if value is None:
        return "暂无数据"
    if isinstance(value, float):
        if field in {"expected_net_margin", "upside_downside"} or (
            field == "revenue_growth" and type(model).__name__ == "ValuationScenario"
        ):
            return f"{value:.2%}"
        return f"{value:,.2f}"
    return str(value)


def _render(model: BaseModel | None, level: int = 3) -> str:
    if model is None:
        return ""

    sections = []
    for field in type(model).model_fields:
        value = getattr(model, field)
        label = _LABELS[field]
        if field == "revenue_growth" and type(model).__name__ == "IndustryData":
            label += "（%）"
        if isinstance(value, BaseModel):
            content = _render(value, level + 1)
        elif isinstance(value, list):
            content = "\n\n".join(
                f"{'#' * (level + 1)} {item.period}\n\n{_render(item, level + 2)}"
                if isinstance(item, BaseModel) else f"- {item}"
                for item in value
            ) or "暂无数据"
        else:
            content = _value(value, field, model)
        sections.append(f"{'#' * level} {label}\n\n{content}")
    return "\n\n".join(sections)


def save_research_report(state: CompanyResearchState) -> Path:
    """将完整研究结果保存为 Markdown 文档。"""

    profile = state["company_profile"]
    sections = [("analysis_context", "分析上下文"), ("company_profile", "公司基础信息"),
                ("industry_analysis", "行业分析"),
                ("company_fundamental_analysis", "公司基本面分析"),
                ("market_valuation_data", "市场估值数据"),
                ("valuation_analysis", "情景估值分析"),
                ("investment_recommendation", "投资建议"),
                ("industry_data", "附录：行业原始数据"),
                ("company_financials", "附录：公司财务数据")]
    content = f"# {profile.company_name}（{profile.ticker}）研究报告\n\n"
    content += "\n\n".join(
        f"## {title}\n\n{_render(state[field])}" for field, title in sections
    )
    directory = Path(__file__).resolve().parents[2] / "reports"
    directory.mkdir(exist_ok=True)
    path = directory / f"{profile.ticker}_{datetime.now():%Y%m%d_%H%M%S_%f}.md"
    with path.open("x", encoding="utf-8") as report:
        report.write(content + "\n")
    return path
