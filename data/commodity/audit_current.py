"""Read-only audit of the current commodity files, including the provisional Stage 2 output."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data.commodity.feasibility_audit import price_audit


TABLES = ("commodity_universe", "stock_pool", "commodity_stock_mapping",
          "commodity_stock_mapping_initial", "stock_inputs/stock_daily_bar",
          "stock_inputs/stock_daily_valuation", "stock_inputs/stock_adjust_factor",
          "stock_inputs/financial_statements", "stock_inputs/financial_cash_amount",
          "stock_inputs/income_statement", "stock_inputs/balance_sheet",
          "business_segments")


def audit(config="config/commodity_audit.yaml"):
    settings = yaml.safe_load(Path(config).read_text())
    commodity = yaml.safe_load(Path(settings["commodity_config"]).read_text())
    root = Path(commodity["data_dir"])
    destination = root / "audit_current"
    destination.mkdir(exist_ok=True)
    inventory = []
    for name in TABLES:
        path = root / f"{name}.parquet"
        frame = pd.read_parquet(path)
        date_col = next((c for c in ("trade_date", "report_period", "report_date", "valid_from") if c in frame), None)
        dates = pd.to_datetime(frame[date_col], errors="coerce") if date_col else None
        key = (["ticker", "trade_date"] if {"ticker", "trade_date"} <= set(frame) else
               ["ticker", "report_period"] if {"ticker", "report_period"} <= set(frame) else [])
        inventory.append({"file": str(path), "rows": len(frame),
                          "fields": {c: str(t) for c, t in frame.dtypes.items()},
                          "nulls": frame.isna().sum().astype(int).to_dict(),
                          "first": str(dates.min().date()) if dates is not None and dates.notna().any() else None,
                          "last": str(dates.max().date()) if dates is not None and dates.notna().any() else None,
                          "stocks": int(frame.ticker.nunique()) if "ticker" in frame else None,
                          "commodities": int(frame.commodity.nunique()) if "commodity" in frame else None,
                          "key": key, "duplicate_keys": int(frame.duplicated(key).sum()) if key else None})
    universe = pd.read_parquet(root / "commodity_universe.parquet")
    prices = []
    for item in universe.itertuples(index=False):
        path = root / "prices" / f"{item.commodity}.parquet"
        x = pd.read_parquet(path)
        date = pd.to_datetime(x.trade_date)
        value = pd.to_numeric(x.raw_price, errors="coerce")
        prices.append({"commodity": item.commodity, "file": str(path), "rows": len(x),
                       "first": str(date.min().date()), "last": str(date.max().date()),
                       "null_price": int(value.isna().sum()), "nonpositive": int(value.le(0).sum()),
                       "duplicate_dates": int(date.duplicated().sum()),
                       "source": item.source, "code": item.code, "currency": item.currency,
                       "unit": item.unit, "roll": item.roll})
    mapping = pd.read_parquet(root / "commodity_stock_mapping_initial.parquet")
    candidates = pd.read_parquet(root / "commodity_stock_mapping.parquet")
    features = pd.read_parquet(root / "stage2_initial/features.parquet")
    labels = pd.read_parquet(root / "stage2_initial/labels.parquet")
    manifest = json.loads((root / "stage2_initial/manifest.json").read_text())
    joined = labels.merge(features, on=["ticker", "commodity", "trade_date"], validate="one_to_one")
    essential = manifest["feature_order"][:8]
    joined["essential_available"] = np.isfinite(joined[essential].to_numpy(dtype=float)).all(axis=1)
    quality = json.loads((root / "stock_inputs/quality.json").read_text())
    field_counts = quality["financial_field_observations"]
    feasibility = {
        "commodity_price_returns_volatility_ma_drawdown": "calculable_from_raw_price; futures_roll_unadjusted",
        "commodity_volume_open_interest": "raw_domestic_futures_only; not_in_standard_price_table",
        "futures_term_structure": "unavailable_no_multi_expiry_quotes",
        "roe_gross_margin_roic": "direct_financial_statements_with_available_from",
        "roa_net_margin": "calculable_from_income_and_balance_with_pit_join",
        "revenue_net_income_yoy": "calculable_from_comparable_ytd_quarters_with_pit_join",
        "debt_current_ratios": "calculable_from_balance_sheet_with_pit_join",
        "cfo_free_cash_flow": "calculable_from_ytd_cash_and_capex_with_pit_join",
        "inventory_asset_turnover": "calculable_from_balance_sheet_and_ytd_income; requires_average_balances",
        "operating_cost_cost_to_revenue": "calculable_from_income_statement_with_pit_join",
        "commodity_revenue_share": "unavailable_no_pit_versioned_product_revenue_series",
        "commodity_production_sales_unit_cost": "unavailable_no_structured_pit_commodity_operations",
        "stock_price_volume_turnover_valuation": "available_daily_for_66_producers",
        "historical_market_cap": "unavailable_for_complete_49_stock_pool",
    }
    calendar = pd.read_parquet(commodity["trading_calendar_path"])
    price_windows, _ = price_audit(root, universe, calendar,
                                   {**commodity, **settings})
    by_commodity = {}
    for name, group in joined.groupby("commodity"):
        daily = group.loc[group.essential_available].groupby("trade_date").ticker.nunique()
        by_commodity[name] = {"mapped_stocks": int(mapping.loc[mapping.commodity.eq(name), "ticker"].nunique()),
                              "label_rows": len(group), "anchors_with_essential_features": int(group.essential_available.sum()),
                              "active_stocks": int(group.ticker.nunique()),
                              "dates": int(daily.size), "annual_rows": group.groupby(group.trade_date.dt.year).size().to_dict(),
                              "stock_count_per_date": daily.describe().to_dict(),
                              "top1_date_rate": float(daily.ge(1).mean()),
                              "top3_date_rate": float(daily.ge(3).mean()),
                              "top5_date_rate": float(daily.ge(5).mean()),
                              "split_rows": group.split.value_counts().to_dict()}
    report = {"inventory": inventory, "prices": prices, "mapping": {
        "provisional_links": len(mapping), "stocks": int(mapping.ticker.nunique()),
        "historical_assumption": True, "point_in_time_verified": False,
        "multi_commodity_stocks": int(mapping.groupby("ticker").commodity.nunique().gt(1).sum()),
        "candidate_by_commodity": candidates.groupby("commodity").ticker.nunique().to_dict(),
        "confirmed_in_original_candidate_table": int(candidates.business_confirmed.sum())},
        "source_status": json.loads((root / "source_status.json").read_text()),
        "stage2_existing_files": {"features": len(features), "labels": len(labels),
                                   "feature_names": manifest["feature_order"]},
        "by_commodity": by_commodity,
        "price_window_coverage": price_windows,
        "stock_window_coverage": quality["stock_window_candidate_label_coverage"],
        "disclosed_quarter_coverage": quality["disclosed_quarter_candidate_label_coverage"],
        "financial_field_observations": quality["financial_field_observations"],
        "feature_feasibility": feasibility,
        "label_distribution": {"min": float(labels.return_60d.min()),
                                "median": float(labels.return_60d.median()),
                                "max": float(labels.return_60d.max()),
                                "missing": int(labels.return_60d.isna().sum())},
        "limitations": ["2024 business backfilled to 2020: historical relation is not PIT verified",
                        "Futures main-continuous roll is not adjusted",
                        "Commodity release timestamps are unknown; Stage 2 uses prior market session",
                        "No raw term structure; standardized commodity tables contain price only",
                        "No verified annual production, sales or unit cost table",
                        "No complete historical market-cap field for the 49-company pool"]}
    (destination / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    lines = ["# 当前商品数据审计", "", "本报告只读取已有文件，不生成特征或标签。",
             f"原始及元数据表 {len(inventory)} 张；商品价格 {len(prices)} 种；初版映射 {len(mapping)} 条、{mapping.ticker.nunique()} 家。",
             f"现存 Stage 2 文件：特征 {len(features)} 行，标签 {len(labels)} 行。", "",
             "| 商品 | 关联股票 | 标签行 | 必需特征齐全锚点 | Top-1 | Top-3 | Top-5 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, item in by_commodity.items():
        lines.append(f"| {name} | {item['mapped_stocks']} | {item['label_rows']} | {item['anchors_with_essential_features']} | {item['top1_date_rate']:.1%} | {item['top3_date_rate']:.1%} | {item['top5_date_rate']:.1%} |")
    lines += ["", "## 历史窗口", "", "商品价格窗口的观察数与 A 股预测日覆盖见 JSON 的 price_window_coverage。",
              "| 股票窗口 | 2025 候选标签起点 | 保留率 |", "| --- | ---: | ---: |"]
    for window, item in quality["stock_window_candidate_label_coverage"].items():
        lines.append(f"| {window} | {item['candidate_label_anchors']} | {item['retention_of_60d_candidate_labels']:.1%} |")
    lines += ["", "| 已披露季度数 | 2025 候选标签起点 | 保留率 |", "| --- | ---: | ---: |"]
    for window, item in quality["disclosed_quarter_candidate_label_coverage"].items():
        lines.append(f"| {window} | {item['candidate_label_anchors']} | {item['retention_of_60d_candidate_labels']:.1%} |")
    lines += ["", "## 可构造性判断", "",
              "- 商品价格、1/5/20/60/120 日收益、历史波动率、均线偏离和回撤：有价格字段可计算；主力换月跳变未处理。",
              "- 商品成交量、持仓量：国内期货原始缓存有部分字段，标准价格表没有；Brent 与天然气现货也没有期货量仓。",
              "- 期限结构：缺不同到期合约的同期价格，不可构造。",
              "- ROE、毛利率直接可用；净利率、负债率、流动比率、自由现金流可由现有报表计算。季度流量表是累计值，需差分求单季。",
              "- 主营商品收入占比、产销量和单位生产成本：没有带可靠公告版本的结构化逐商品序列，不能稳定构造。",
              "- 旧试点的总市值和申万行业指数特征在本股票池缺对应完整原始表，不能原样复用。估值倍数、成交、换手和基础时序因子可以复用。",
              "- 原有量化因子中的 ROE、ROIC、毛利率、营收同比与公司基本面输入重复，建模时只保留一份。",
              "", "## 标签质量", "",
              f"现存标签 {len(labels)} 行，收益最小 {labels.return_60d.min():.4f}、中位 {labels.return_60d.median():.4f}、最大 {labels.return_60d.max():.4f}；完整分布和分割计数见 JSON。",
              "2025 年末及各分割末尾不足 60 个市场交易日的起点未进入标签。",
              "初版映射在历史年份存在明确的前瞻风险，故联合样本数只用于可行性，不是无偏回测样本。"]
    lines += ["", "## 关键限制", ""] + [f"- {issue}" for issue in report["limitations"]]
    lines += ["", "## 初步输入建议", "",
              "以商品与股票各 60 个市场交易日作为初版窗口，财务输入取最近 4 个已披露季度；采用价格收益、波动、成交、换手、估值、ROE、ROIC、毛利率及资产负债率。",
              "这只是基于本地可用字段的可行性建议，正式训练前仍需在联合有效样本矩阵中核验每种窗口组合，且缩放参数只能在训练集拟合。", ""]
    (destination / "audit.md").write_text("\n".join(lines) + "\n")
    return {"tables": len(inventory), "commodities": len(prices), "labels": len(labels), "report": str(destination)}


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
