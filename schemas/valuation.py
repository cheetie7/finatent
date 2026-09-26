from pydantic import BaseModel


class MarketValuationData(BaseModel):
    """公司当前及历史市场估值数据。"""

    current_price: float | None  # 当前股价
    pe_ttm: float | None  # 当前滚动市盈率
    pb: float | None  # 当前市净率
    historical_pe_median: float | None  # 历史市盈率中位数
    historical_pe_low: float | None  # 历史市盈率25分位数
    historical_pe_high: float | None  # 历史市盈率75分位数


class ValuationScenario(BaseModel):
    """单个估值情景。"""

    revenue_growth: float  # 营收增长率，小数形式
    expected_net_margin: float  # 预期净利率，小数形式
    target_pe: float  # 目标市盈率
    future_revenue: float  # 预测营业收入
    future_net_income: float  # 预测归母净利润
    future_eps: float  # 预测每股收益
    target_price: float  # 目标价格
    upside_downside: float  # 相对当前价格的涨跌空间


class ValuationAnalysis(BaseModel):
    """公司情景估值分析。"""

    forecast_horizon: str  # 预测期限
    bear: ValuationScenario  # 悲观情景
    base: ValuationScenario  # 基准情景
    bull: ValuationScenario  # 乐观情景
    earnings_rationale: str  # 盈利预测依据
    pe_rationale: str  # 目标市盈率依据
    valuation_summary: str  # 估值总结
    key_assumptions: list[str]  # 核心假设
