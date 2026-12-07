from langchain_core.tools import tool
from pydantic import BaseModel

from schemas.financial import CompanyFinancials
from schemas.research import IndustryData
from schemas.valuation import (
    MarketValuationData,
    ValuationAnalysis,
    ValuationScenario,
)


class _ScenarioAssumptions(BaseModel):
    revenue_growth: float
    expected_net_margin: float
    target_pe: float


class _ValuationAssumptions(BaseModel):
    bear: _ScenarioAssumptions
    base: _ScenarioAssumptions
    bull: _ScenarioAssumptions
    earnings_rationale: str
    pe_rationale: str
    key_assumptions: list[str]


def _calculate_scenario(
    assumptions: _ScenarioAssumptions,
    current_revenue: float,
    current_net_income: float,
    current_eps: float,
    current_price: float,
) -> ValuationScenario:
    future_revenue = current_revenue * (1 + assumptions.revenue_growth)
    future_net_income = future_revenue * assumptions.expected_net_margin
    future_eps = current_eps * future_net_income / current_net_income
    target_price = future_eps * assumptions.target_pe
    return ValuationScenario(
        revenue_growth=assumptions.revenue_growth,
        expected_net_margin=assumptions.expected_net_margin,
        target_pe=assumptions.target_pe,
        future_revenue=future_revenue,
        future_net_income=future_net_income,
        future_eps=future_eps,
        target_price=target_price,
        upside_downside=target_price / current_price - 1,
    )


def _require_valuation_inputs(
    industry_data: IndustryData,
    company_financials: CompanyFinancials,
    market_data: MarketValuationData,
):
    if not company_financials.annual:
        raise ValueError("缺少年度财务数据，无法进行估值")
    latest = company_financials.annual[0]
    required = {
        "营业收入": latest.revenue,
        "归母净利润": latest.net_income,
        "每股收益": latest.eps,
        "当前股价": market_data.current_price,
        "当前市盈率": market_data.pe_ttm,
        "历史市盈率25分位数": market_data.historical_pe_low,
        "历史市盈率中位数": market_data.historical_pe_median,
        "历史市盈率75分位数": market_data.historical_pe_high,
        "行业市盈率": industry_data.pe,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f"缺少关键估值数据：{', '.join(missing)}")
    if latest.net_income == 0 or market_data.current_price == 0:
        raise ValueError("归母净利润或当前股价为零，无法进行估值")


def create_valuation_analysis_tool(llm):
    """创建简单情景估值工具。"""

    forecast_llm = llm.with_structured_output(
        _ValuationAssumptions,
        method="function_calling",
    )

    @tool
    def analyze_valuation(
        industry_data: IndustryData,
        company_financials: CompanyFinancials,
        market_valuation_data: MarketValuationData,
    ) -> ValuationAnalysis:
        """根据行业、财务和市场数据生成三情景估值。"""

        _require_valuation_inputs(
            industry_data,
            company_financials,
            market_valuation_data,
        )
        latest = company_financials.annual[0]
        assumptions = forecast_llm.invoke(
            f"""预测公司 Bear、Base、Bull 三种估值情景。
所有情景假设均为未来一年的预测。
营收增长率和预期净利率必须使用小数形式，例如 0.1 表示 10%。
只预测 revenue_growth、expected_net_margin 和 target_pe，不要计算目标价格。
target_pe 需参考当前 PE、历史 PE 区间、行业 PE、公司增长、ROE、ROIC、毛利率趋势和行业周期。
行业数据：{industry_data}
公司年度财务数据：{company_financials.annual}
市场估值数据：{market_valuation_data}"""
        )
        scenario_inputs = (
            latest.revenue,
            latest.net_income,
            latest.eps,
            market_valuation_data.current_price,
        )
        bear = _calculate_scenario(assumptions.bear, *scenario_inputs)
        base = _calculate_scenario(assumptions.base, *scenario_inputs)
        bull = _calculate_scenario(assumptions.bull, *scenario_inputs)
        summary = (
            f"Bear/Base/Bull 目标价分别为 {bear.target_price:.2f}、"
            f"{base.target_price:.2f}、{bull.target_price:.2f} 元，对应涨跌空间分别为 "
            f"{bear.upside_downside:.1%}、{base.upside_downside:.1%}、"
            f"{bull.upside_downside:.1%}。"
        )
        return ValuationAnalysis(
            forecast_horizon="1 year",
            bear=bear,
            base=base,
            bull=bull,
            earnings_rationale=assumptions.earnings_rationale,
            pe_rationale=assumptions.pe_rationale,
            valuation_summary=summary,
            key_assumptions=assumptions.key_assumptions,
        )

    return analyze_valuation
