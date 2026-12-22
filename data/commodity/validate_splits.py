"""Verify calendar horizon and temporal boundaries of commodity labels."""
import json
from pathlib import Path

import pandas as pd
import yaml


def validate(config="config/commodity.yaml"):
    cfg = yaml.safe_load(Path(config).read_text())
    root = Path(cfg["data_dir"]) / "stage2_initial"
    manifest = json.loads((root / "manifest.json").read_text())
    labels = pd.read_parquet(root / "labels.parquet")
    boundary = pd.read_parquet(root / "label_boundary_audit.parquet")
    if not labels.label_end_date.equals(labels.target_end_date):
        raise ValueError("label_end_date differs from target_end_date")
    market = pd.read_parquet(cfg["trading_calendar_path"])
    sessions = pd.DatetimeIndex(pd.to_datetime(market.loc[market.is_open, "trade_date"]).sort_values().unique())
    dates = sessions.get_indexer(pd.to_datetime(labels.trade_date))
    ends = sessions.get_indexer(pd.to_datetime(labels.target_end_date))
    if (dates < 0).any() or not ((ends - dates) == 60).all():
        raise ValueError("A label does not end on the 60th A-share market session")
    if len(labels) != sum(row["valid_samples"] for row in manifest["split_audit"]):
        raise ValueError("Split audit count differs from labels")
    if len(boundary) != manifest["feature_rows"]:
        raise ValueError("Boundary audit does not cover every feature anchor")
    limits = {}
    for split, (start, end) in cfg["stage2_splits"].items():
        group = labels.loc[labels.split.eq(split)]
        if not (group.trade_date.between(start, end).all() and
                group.target_end_date.between(start, end).all()):
            raise ValueError(f"Cross-boundary label in {split}")
        deadline = sessions[sessions <= pd.Timestamp(end)][-1]
        last_anchor = sessions[sessions.get_loc(deadline) - 60]
        if group.trade_date.gt(last_anchor).any():
            raise ValueError(f"Label after final valid anchor in {split}")
        limits[split] = {"boundary": end, "last_valid_prediction_date": str(last_anchor.date()),
                         "actual_last_prediction_date": str(group.trade_date.max().date()),
                         "labels": len(group)}
    result = {"passed": True, "horizon_market_sessions": 60, "splits": limits,
              "by_commodity_and_split": manifest["split_audit"]}
    (root / "split_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    lines = ["# 商品级时间划分检查", "", "| 数据集 | 区间终点 | 最晚可预测日 | 实际最晚预测日 | 标签数 |",
             "| --- | --- | --- | --- | ---: |"]
    for split, item in limits.items():
        lines.append(f"| {split} | {item['boundary']} | {item['last_valid_prediction_date']} | {item['actual_last_prediction_date']} | {item['labels']} |")
    lines += ["", "| 商品 | 数据集 | 有效日期 | 有效股票 | 有效样本 | 缺失标签 | 跨界剔除 | 年度样本 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in sorted(manifest["split_audit"], key=lambda r: (r["commodity"], r["split"])):
        years = ", ".join(f"{year}: {count}" for year, count in row["annual_samples"].items())
        lines.append(f"| {row['commodity']} | {row['split']} | {row['valid_prediction_dates']} | {row['valid_stocks']} | {row['valid_samples']} | {row['missing_label_count']} | {row['cross_boundary_count']} | {years} |")
    lines += ["", "缺失标签与跨界剔除按各自条件计数，个别锚点可能同时满足两者；有效样本只计一次。", ""]
    (root / "split_validation.md").write_text("\n".join(lines))
    return result


if __name__ == "__main__":
    result = validate()
    print(json.dumps({"passed": result["passed"], "splits": result["splits"]}, ensure_ascii=False, indent=2))
