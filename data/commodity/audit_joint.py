"""Read-only joint-window and 60-session label audit on existing commodity data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


COMMODITY_WINDOWS = (20, 60, 120, 240)
STOCK_WINDOWS = (20, 60, 120)
QUARTERS = (1, 2, 4, 8)


def audit(config="config/commodity.yaml"):
    cfg = yaml.safe_load(Path(config).read_text())
    root = Path(cfg["data_dir"])
    output = root / "audit_current"
    output.mkdir(exist_ok=True)
    market = pd.read_parquet(cfg["trading_calendar_path"])
    sessions = pd.DatetimeIndex(pd.to_datetime(market.loc[market.is_open, "trade_date"]).sort_values().unique())
    sessions = sessions[(sessions >= pd.Timestamp(cfg["fetch_start"])) & (sessions <= pd.Timestamp(cfg["end"]))]
    links = pd.read_parquet(root / "commodity_stock_mapping_initial.parquet")
    bars = pd.read_parquet(root / "stock_inputs/stock_daily_bar.parquet")
    finance = pd.read_parquet(root / "stock_inputs/financial_statements.parquet")
    label = pd.read_parquet(root / "stage2_initial/labels.parquet")
    feature = pd.read_parquet(root / "stage2_initial/features.parquet")
    key = ["ticker", "commodity", "trade_date"]
    anchors = feature[key].merge(label[key + ["return_60d", "split", "target_end_date"]],
                                 on=key, how="left", validate="one_to_one")
    anchors.trade_date = pd.to_datetime(anchors.trade_date)
    result = []
    baseline_rows = []
    stock_states = {}
    for ticker in links.ticker.unique():
        bar = bars.loc[bars.ticker.eq(ticker)].copy()
        bar.trade_date = pd.to_datetime(bar.trade_date)
        bar = bar.set_index("trade_date").reindex(sessions)
        active = bar.trade_status.eq(1) & pd.to_numeric(bar.close, errors="coerce").gt(0)
        stock_states[ticker] = {w: active.rolling(w, min_periods=w).sum().eq(w).to_numpy()
                                for w in STOCK_WINDOWS}
        stock_states[ticker]["active"] = active.to_numpy()
        statements = finance.loc[finance.ticker.eq(ticker) & finance.available_from.notna() &
                                 finance.revenue_ytd_cny.notna() &
                                 finance.net_income_parent_ytd_cny.notna()].copy()
        statements.available_from = pd.to_datetime(statements.available_from)
        statements = statements.sort_values("available_from").drop_duplicates("report_period", keep="first")
        dates = np.sort(statements.available_from.to_numpy(dtype="datetime64[ns]"))
        stock_states[ticker]["quarters"] = np.searchsorted(dates, sessions.to_numpy(dtype="datetime64[ns]"), side="right")
    commodity_states = {}
    for commodity in links.commodity.unique():
        price = pd.read_parquet(root / "prices" / f"{commodity}.parquet")
        price.trade_date = pd.to_datetime(price.trade_date)
        price.available_from = pd.to_datetime(price.available_from)
        price = price.loc[pd.to_numeric(price.raw_price, errors="coerce").gt(0)]
        # Publication hour is unknown; an observation enters only on the next A-share session.
        availability = np.maximum(price.trade_date.to_numpy(dtype="datetime64[ns]"),
                                  price.available_from.to_numpy(dtype="datetime64[ns]"))
        prior = sessions.to_series().shift(1).to_numpy(dtype="datetime64[ns]")
        counts = np.searchsorted(np.sort(availability), prior, side="right")
        counts[pd.isna(prior)] = 0
        commodity_states[commodity] = counts
    positions = sessions.get_indexer(anchors.trade_date)
    if (positions < 0).any():
        raise ValueError("Feature anchor outside trading calendar")
    anchors["position"] = positions
    anchors["has_label"] = anchors.return_60d.notna()
    session_split = np.full(len(sessions), "outside", dtype=object)
    for name, (start, end) in cfg["stage2_splits"].items():
        session_split[(sessions >= pd.Timestamp(start)) & (sessions <= pd.Timestamp(end))] = name
    reasons = {"missing_future_market_session": 0, "cross_split_boundary": 0,
               "missing_or_suspended_endpoint": 0, "other": 0}
    for row in anchors.loc[~anchors.has_label, ["ticker", "position"]].itertuples(index=False):
        end = row.position + 60
        if end >= len(sessions):
            reasons["missing_future_market_session"] += 1
        elif session_split[row.position] != session_split[end]:
            reasons["cross_split_boundary"] += 1
        elif not stock_states[row.ticker]["active"][row.position] or not stock_states[row.ticker]["active"][end]:
            reasons["missing_or_suspended_endpoint"] += 1
        else:
            reasons["other"] += 1
    for (ticker, commodity), group in anchors.groupby(["ticker", "commodity"]):
        pos = group.position.to_numpy()
        label_ok = group.has_label.to_numpy()
        qcount = stock_states[ticker]["quarters"][pos]
        ccount = commodity_states[commodity][pos]
        for cw in COMMODITY_WINDOWS:
            c_ok = ccount >= cw
            for sw in STOCK_WINDOWS:
                s_ok = stock_states[ticker][sw][pos]
                for fq in QUARTERS:
                    eligible = label_ok & c_ok & s_ok & (qcount >= fq)
                    selected = group.loc[eligible]
                    if (cw, sw, fq) == (60, 60, 4):
                        baseline_rows.append(selected[["ticker", "commodity", "trade_date", "split"]])
                    result.append({"ticker": ticker, "commodity": commodity,
                                   "commodity_window": cw, "stock_window": sw, "financial_quarters": fq,
                                   "candidate_anchors": len(group), "label_anchors": int(label_ok.sum()),
                                   "joint_samples": int(eligible.sum()),
                                   "dates": int(selected.trade_date.nunique()),
                                   "train": int(selected.split.eq("train").sum()),
                                   "validation": int(selected.split.eq("validation").sum()),
                                   "test": int(selected.split.eq("test").sum())})
    matrix = pd.DataFrame(result)
    matrix.to_csv(output / "joint_windows_by_stock.csv", index=False)
    summary = matrix.groupby(["commodity", "commodity_window", "stock_window", "financial_quarters"],
                             as_index=False).agg(stocks=("joint_samples", lambda x: int(x.gt(0).sum())),
                                                 samples=("joint_samples", "sum"),
                                                 train=("train", "sum"),
                                                 validation=("validation", "sum"),
                                                 test=("test", "sum"))
    summary.to_csv(output / "joint_windows_summary.csv", index=False)
    label_quality = anchors.groupby(["ticker", "commodity"]).agg(
        mapped_anchors=("trade_date", "size"), valid_labels=("has_label", "sum")).reset_index()
    endpoints = label.groupby(["ticker", "commodity"]).agg(
        first_label=("trade_date", "min"), last_label=("trade_date", "max"),
        minimum_return=("return_60d", "min"), median_return=("return_60d", "median"),
        maximum_return=("return_60d", "max"),
        extreme_abs_return_over_100pct=("return_60d", lambda x: int(x.abs().gt(1).sum()))).reset_index()
    label_quality = label_quality.merge(endpoints, on=["ticker", "commodity"], how="left")
    label_quality["missing_label_anchors"] = label_quality.mapped_anchors - label_quality.valid_labels
    label_quality.to_csv(output / "label_coverage_by_stock.csv", index=False)
    baseline = pd.concat(baseline_rows, ignore_index=True)
    rows = []
    for commodity, group in baseline.groupby("commodity"):
        daily = group.groupby("trade_date").ticker.nunique()
        rows.append({"commodity": commodity, "stocks": int(group.ticker.nunique()),
                     "prediction_dates": int(daily.size), "samples": len(group),
                     "annual_samples": group.groupby(group.trade_date.dt.year).size().to_dict(),
                     "stocks_per_date_min": int(daily.min()),
                     "stocks_per_date_median": float(daily.median()),
                     "stocks_per_date_max": int(daily.max()),
                     "top1_rate": float(daily.ge(1).mean()),
                     "top3_rate": float(daily.ge(3).mean()),
                     "top5_rate": float(daily.ge(5).mean())})
    report = {"candidate_anchors": len(anchors), "valid_labels": int(anchors.has_label.sum()),
              "missing_label_anchors": int((~anchors.has_label).sum()),
              "missing_label_reasons": reasons,
              "label_min": float(label.return_60d.min()), "label_median": float(label.return_60d.median()),
              "label_max": float(label.return_60d.max()),
              "joint_combinations": len(summary),
              "baseline_60_60_4_daily": rows,
              "baseline_60_60_4": summary.loc[summary.commodity_window.eq(60) &
                                               summary.stock_window.eq(60) &
                                               summary.financial_quarters.eq(4)].to_dict("records")}
    (output / "joint_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    lines = ["# 联合样本与标签质量", "",
             "只读取现存特征锚点、原始价格、股票日线、财报和标签；不生成训练数据。",
             f"映射锚点 {len(anchors)}，有效标签 {int(anchors.has_label.sum())}，缺失标签 {int((~anchors.has_label).sum())}。",
             "", "## 标签损失原因", ""]
    lines += [f"- {reason}: {count}" for reason, count in reasons.items()]
    lines += ["", "## 60 日商品、60 日股票、4 季财报窗口", "",
              "| 商品 | 股票 | 日期 | 联合样本 | Top-3 日期比例 | Top-5 日期比例 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for item in rows:
        lines.append(f"| {item['commodity']} | {item['stocks']} | {item['prediction_dates']} | {item['samples']} | {item['top3_rate']:.1%} | {item['top5_rate']:.1%} |")
    lines += ["", "完整的 384 种窗口组合在 joint_windows_summary.csv，逐股组合在 joint_windows_by_stock.csv；逐股标签起止、极值及缺失在 label_coverage_by_stock.csv。",
              "财报季度计数采用最早可用日期且要求营收与归母净利润非空；未要求季度连续。",
              "初版 2024 年业务向前沿用假设尚未通过历史 PIT 核实，故这些数字只证明数据可构造性。", ""]
    (output / "joint.md").write_text("\n".join(lines))
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
