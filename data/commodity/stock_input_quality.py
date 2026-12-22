"""Consolidate downloaded producer inputs and audit 60-session label feasibility."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data.historical.storage import write_parquet


TABLES = ("stock_daily_bar", "stock_daily_valuation", "stock_adjust_factor",
          "financial_statements", "financial_cash_amount", "income_statement", "balance_sheet")


def audit(config_path: str) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    root = Path(cfg["data_dir"])
    source = root / "stock_inputs"
    pool = pd.read_parquet(root / "stock_pool.parquet")
    market = pd.read_parquet("data/normalized/pilot_2019_2025/trading_calendar.parquet")
    sessions = pd.DatetimeIndex(pd.to_datetime(market.loc[market.is_open, "trade_date"]).sort_values())
    sessions = sessions[(sessions >= pd.Timestamp(cfg["start"])) & (sessions <= pd.Timestamp(cfg["end"]))]
    tables = {}
    for name in TABLES:
        files = sorted((source / name).glob("*.parquet"))
        if not files:
            continue
        frame = pd.concat((pd.read_parquet(path) for path in files), ignore_index=True)
        write_parquet(frame, source / f"{name}.parquet")
        tables[name] = {"files": len(files), "stocks": int(frame.ticker.nunique()), "rows": len(frame),
                        "missing": {col: int(n) for col, n in frame.isna().sum().items()}}
    bars = pd.read_parquet(source / "stock_daily_bar.parquet")
    factors = pd.read_parquet(source / "stock_adjust_factor.parquet")
    statements = pd.read_parquet(source / "financial_statements.parquet") if (source / "financial_statements.parquet").exists() else None
    statement_fields = {}
    for name, columns in {
        "income_statement": ("TOTAL_OPERATE_INCOME", "OPERATE_COST", "TOTAL_OPERATE_COST", "PARENT_NETPROFIT"),
        "balance_sheet": ("TOTAL_ASSETS", "TOTAL_LIABILITIES", "CURRENT_ASSET_BALANCE",
                          "CURRENT_LIAB_BALANCE", "INVENTORY"),
        "financial_cash_amount": ("cfo_ytd_cny", "capex_ytd_cny"),
    }.items():
        path = source / f"{name}.parquet"
        if path.exists():
            table = pd.read_parquet(path)
            statement_fields[name] = {field: int(table[field].notna().sum()) if field in table else None
                                      for field in columns}
    out = []
    quarter_label_counts = {str(k): 0 for k in (1, 2, 4, 8)}
    quarter_stock_sets = {str(k): set() for k in (1, 2, 4, 8)}
    stock_window_counts = {str(k): 0 for k in (20, 60, 120)}
    stock_window_sets = {str(k): set() for k in (20, 60, 120)}
    for stock in pool.itertuples(index=False):
        bar = bars.loc[bars.ticker.eq(stock.ticker)].copy()
        bar.trade_date = pd.to_datetime(bar.trade_date)
        bar = bar.set_index("trade_date").reindex(sessions)
        fac = factors.loc[factors.ticker.eq(stock.ticker), ["effective_date", "backward_factor"]].copy()
        fac.effective_date = pd.to_datetime(fac.effective_date)
        fac = fac.sort_values("effective_date").set_index("effective_date")
        factor = fac.backward_factor.reindex(sessions, method="ffill")
        close = pd.to_numeric(bar.close, errors="coerce")
        adjusted = close * factor
        raw_return = close.div(pd.to_numeric(bar.preclose, errors="coerce")) - 1
        adjusted_return = adjusted.div(adjusted.shift()) - 1
        return_difference = (adjusted_return - raw_return).abs().replace([np.inf, -np.inf], np.nan)
        valid_price = adjusted.gt(0) & np.isfinite(adjusted)
        endpoint = bar.trade_status.eq(1).fillna(False)
        target = adjusted.shift(-60).div(adjusted) - 1
        possible = pd.Series(sessions >= pd.Timestamp(stock.valid_from), index=sessions)
        possible &= sessions < pd.Timestamp(stock.valid_to)
        end_session = pd.Series(sessions, index=sessions).shift(-60)
        within = end_session.notna() & end_session.lt(pd.Timestamp(stock.valid_to))
        eligible = possible & within & valid_price & valid_price.shift(-60, fill_value=False)
        eligible &= endpoint & endpoint.shift(-60, fill_value=False)
        valid = target.loc[eligible].replace([np.inf, -np.inf], np.nan).dropna()
        for window in (20, 60, 120):
            history = (bar.close.notna() & endpoint).rolling(window).sum().eq(window)
            count = int((eligible & history).sum())
            stock_window_counts[str(window)] += count
            if count:
                stock_window_sets[str(window)].add(stock.ticker)
        if statements is not None:
            finance_rows = statements.loc[statements.ticker.eq(stock.ticker) &
                                          statements.available_from.notna() &
                                          statements.revenue_ytd_cny.notna() &
                                          statements.net_income_parent_ytd_cny.notna()].copy()
            finance_rows = finance_rows.sort_values("available_from").drop_duplicates("report_period", keep="first")
            available = pd.to_datetime(finance_rows.available_from).to_numpy(dtype="datetime64[ns]")
            history_count = np.searchsorted(np.sort(available), sessions.to_numpy(dtype="datetime64[ns]"), side="right")
            for count in (1, 2, 4, 8):
                n = int((eligible & (history_count >= count)).sum())
                quarter_label_counts[str(count)] += n
                if n:
                    quarter_stock_sets[str(count)].add(stock.ticker)
        out.append({"ticker": stock.ticker, "bar_rows": int(bar.close.notna().sum()),
                    "first_bar": str(bar.close.dropna().index.min().date()) if bar.close.notna().any() else None,
                    "last_bar": str(bar.close.dropna().index.max().date()) if bar.close.notna().any() else None,
                    "missing_market_sessions_after_listing": int((possible & bar.close.isna()).sum()),
                    "suspended_rows": int(bar.trade_status.eq(0).sum()),
                    "factor_events": len(fac), "missing_factor_on_bar_dates": int((bar.close.notna() & factor.isna()).sum()),
                    "max_adjusted_return_vs_preclose_difference": float(return_difference.max()) if return_difference.notna().any() else None,
                    "candidate_60d_labels": len(valid),
                    "first_candidate_label": str(valid.index.min().date()) if len(valid) else None,
                    "last_candidate_label": str(valid.index.max().date()) if len(valid) else None,
                    "min_candidate_return": float(valid.min()) if len(valid) else None,
                    "median_candidate_return": float(valid.median()) if len(valid) else None,
                    "max_candidate_return": float(valid.max()) if len(valid) else None})
    quality = pd.DataFrame(out)
    quality.to_csv(source / "stock_label_feasibility.csv", index=False, encoding="utf-8-sig")
    finance = {"stocks": int(statements.ticker.nunique()) if statements is not None else 0,
               "rows": len(statements) if statements is not None else 0,
               "pit_rows": int(statements.available_from.notna().sum()) if statements is not None else 0,
               "period_basis": statements.period_basis.value_counts().to_dict() if statements is not None else {}}
    report = {"tables": tables, "finance": finance, "financial_field_observations": statement_fields,
              "disclosed_quarter_candidate_label_coverage": {
                  key: {"candidate_label_anchors": value, "stocks": len(quarter_stock_sets[key]),
                        "retention_of_60d_candidate_labels": value / int(quality.candidate_60d_labels.sum())
                        if int(quality.candidate_60d_labels.sum()) else None}
                  for key, value in quarter_label_counts.items()},
              "stock_window_candidate_label_coverage": {
                  key: {"candidate_label_anchors": value, "stocks": len(stock_window_sets[key]),
                        "retention_of_60d_candidate_labels": value / int(quality.candidate_60d_labels.sum())
                        if int(quality.candidate_60d_labels.sum()) else None}
                  for key, value in stock_window_counts.items()},
              "label_feasibility": {
        "candidate_only_not_formal_labels": True, "stock_count": int(quality.ticker.nunique()),
        "candidate_60d_labels": int(quality.candidate_60d_labels.sum()),
        "stocks_with_candidate_labels": int(quality.candidate_60d_labels.gt(0).sum()),
        "missing_factor_on_bar_dates": int(quality.missing_factor_on_bar_dates.sum()),
        "max_adjusted_return_vs_preclose_difference": float(quality.max_adjusted_return_vs_preclose_difference.max()),
        "stock_details_csv": str(source / "stock_label_feasibility.csv")}}
    (source / "quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    first_labels = quality.first_candidate_label.dropna()
    last_labels = quality.last_candidate_label.dropna()
    lines = ["# 开采企业补数检查", "", "本报告由本地原始下载表重新计算；收益仅为可行性审计候选值，未生成训练标签。", "",
             "## 已下载数据", "", "| 表 | 股票数 | 行数 |", "| --- | ---: | ---: |"]
    lines += [f"| {name} | {item['stocks']} | {item['rows']} |" for name, item in tables.items()]
    lines += ["", "## 60 个市场交易日收益候选", "",
              f"已核实 2024 年开采业务的股票：{len(quality)} 家；候选起点：{int(quality.candidate_60d_labels.sum())} 条；"
              f"起点日期：{first_labels.min() if len(first_labels) else '无'} 至 {last_labels.max() if len(last_labels) else '无'}。",
              f"有日线但缺少当日适用复权因子的记录：{int(quality.missing_factor_on_bar_dates.sum())}。", "",
              "| 股票历史窗口 | 候选起点 | 保留率 |", "| --- | ---: | ---: |"]
    lines += [f"| {window} 日 | {item['candidate_label_anchors']} | {item['retention_of_60d_candidate_labels']:.1%} |"
              for window, item in report["stock_window_candidate_label_coverage"].items()]
    lines += ["", "财报指标表采用公告日和供应商更新日中较晚者作为最早可用时点；"
              f"共 {finance['rows']} 条，其中 {finance['pit_rows']} 条在研究区间内可按该规则使用。",
              "上述收益候选只落在经 2024 年报确认后的 2025 年，不能代表 2020—2024 年已完成历史股票池。",
              "逐商品历史主营业务关联仍须核对年报；关键词提示不算已确认映射。",
              "动力煤 2020—2025 年完整可靠的日频现货价格仍未取得。", ""]
    (source / "quality.md").write_text("\n".join(lines))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/commodity.yaml")
    args = parser.parse_args()
    result = audit(args.config)
    print(json.dumps({"tables": {k: {"stocks": v["stocks"], "rows": v["rows"]} for k, v in result["tables"].items()},
                      "finance": result["finance"], "label_feasibility": result["label_feasibility"]}, ensure_ascii=False, indent=2))
