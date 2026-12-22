"""Read-only attribution of Fundamental V1 missingness by stock, quarter and feature."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


COMPONENTS = {
    "roe_ytd": ("roe",),
    "gross_margin_ytd": ("revenue", "operating_cost"),
    "net_margin_parent_ytd": ("parent_net_profit", "revenue"),
    "debt_ratio": ("total_liabilities", "total_assets"),
    "current_ratio": ("current_assets", "current_liabilities"),
    "cash_ratio": ("cash", "current_liabilities"),
}
REASONS = ("原始财报未找到", "财报存在但字段未提取", "PIT日期或原始版本未核实",
           "原件与缓存不一致", "计算比率缺少组成字段")


def _annual_index(root):
    frame = pd.read_parquet(root / "annual_report_index.parquet")
    frame = frame.loc[~frame.is_summary & ~frame.is_h_share].sort_values("announcement_date")
    return {(row.ticker, pd.Timestamp(year=int(row.fiscal_year), month=12, day=31)):
            {"indexed": True, "local_pdf": False, "announcement_date": pd.Timestamp(row.announcement_date),
             "pdf_url": row.pdf_url} for row in frame.drop_duplicates(["ticker", "fiscal_year"]).itertuples(index=False)}


def _report_index(root):
    index = _annual_index(root)
    for year in range(2020, 2026):
        path = root / "raw" / "cninfo" / f"quarterly_{year}" / f"quarterly_{year}_index.parquet"
        frame = pd.read_parquet(path)
        for row in frame.itertuples(index=False):
            index[(row.ticker, pd.Timestamp(row.report_period))] = {
                "indexed": row.status == "downloaded",
                "local_pdf": row.status == "downloaded" and pd.notna(row.pdf_path) and Path(row.pdf_path).exists(),
                "announcement_date": pd.Timestamp(row.announcement_date) if pd.notna(row.announcement_date) else pd.NaT,
                "pdf_url": row.pdf_url if pd.notna(row.pdf_url) else None,
            }
    return index


def audit(config_path="config/commodity.yaml", output=None):
    cfg = yaml.safe_load(Path(config_path).read_text())
    root = Path(cfg["data_dir"])
    out = Path(output) if output else root / "fundamental_missingness_audit.md"
    version = pd.read_parquet(root / "fundamental_v1" / "fundamental_version_audit.parquet")
    mask = pd.read_parquet(root / "fundamental_v1" / "fundamental_mask.parquet")
    reports = _report_index(root)
    listing = pd.read_parquet(root / "stock_universe.parquet").groupby("ticker").list_date.min()
    stocks = sorted(pd.read_parquet(root / "stock_pool.parquet").ticker.unique())
    versions = {(row.ticker, pd.Timestamp(row.report_period), row.field): row for row in version.itertuples(index=False)}
    masks = {(row.ticker, pd.Timestamp(row.report_period), row.feature): row for row in mask.itertuples(index=False)}
    periods = pd.period_range("2020Q1", "2025Q4", freq="Q").to_timestamp(how="end").normalize()
    study_end = pd.Timestamp(cfg["end"])
    records = []
    for ticker in stocks:
        list_date = pd.Timestamp(listing[ticker])
        for period in periods:
            source = reports.get((ticker, period), {"indexed": False, "local_pdf": False,
                                                   "announcement_date": pd.NaT, "pdf_url": None})
            before_listing = period < list_date
            for feature, fields in COMPONENTS.items():
                items = {field: versions.get((ticker, period, field)) for field in fields}
                entry = masks.get((ticker, period, feature))
                raw_missing = [field for field, item in items.items()
                               if item is None or not np.isfinite(pd.to_numeric(item.current_vendor_value, errors="coerce"))]
                unavailable_components = [field for field, item in items.items() if item is None or
                                          not np.isfinite(pd.to_numeric(item.current_vendor_value, errors="coerce")) or
                                          not ((item.verification_status == "original_value_verified" and
                                                pd.notna(item.announcement_date_original) and
                                                pd.Timestamp(item.announcement_date_original) < study_end) or
                                               (pd.notna(item.available_from) and
                                                pd.Timestamp(item.available_from) <= study_end))]
                not_extracted = [field for field, item in items.items()
                                 if item is None or not np.isfinite(pd.to_numeric(item.original_value, errors="coerce"))]
                differs = [field for field, item in items.items()
                           if item is not None and item.verification_status == "original_value_extracted_vendor_differs"]
                pit_unverified = [field for field, item in items.items()
                                  if item is not None and item.verification_status != "original_value_verified"]
                available = pd.Timestamp(entry.available_from) if entry is not None and pd.notna(entry.available_from) else pd.NaT
                valid = bool(entry.numeric_valid) if entry is not None else False
                usable = bool(entry.available_in_study) if entry is not None else False
                flags = []
                if not before_listing:
                    if not source["indexed"]:
                        flags.append(REASONS[0])
                    elif not_extracted or not source["local_pdf"]:
                        flags.append(REASONS[1])
                    if differs:
                        flags.append(REASONS[3])
                    if len(fields) > 1 and unavailable_components:
                        flags.append(REASONS[4])
                    if (pit_unverified or pd.isna(available) or available > study_end or
                            (pd.notna(source["announcement_date"]) and source["announcement_date"] > study_end)):
                        flags.append(REASONS[2])
                status = ("上市前不适用" if before_listing else
                          "研究期内可用且原件核实" if usable and not flags else
                          "研究期内可用但原件未完全核实" if usable else "研究期内不可用")
                records.append({"ticker": ticker, "report_period": period, "feature": feature,
                                "report_indexed": bool(source["indexed"]), "local_pdf": bool(source["local_pdf"]),
                                "announcement_date": source["announcement_date"],
                                "feature_value_present": valid, "available_in_study": usable,
                                "available_from": available, "status": status,
                                "flags": flags, "raw_missing": raw_missing,
                                "unavailable_components": unavailable_components,
                                "not_extracted": not_extracted, "differs": differs,
                                "pit_unverified": pit_unverified,
                                "mask_reason": entry.missing_reason if entry is not None else "no_normalized_report_row",
                                "pdf_url": source["pdf_url"]})
    frame = pd.DataFrame(records)
    if len(frame) != len(stocks) * len(periods) * len(COMPONENTS):
        raise ValueError("Audit grid is incomplete")
    _render(frame, out, root, study_end)
    return {"rows": len(frame), "stocks": len(stocks), "output": str(out),
            "flag_counts": {reason: int(frame["flags"].map(lambda flags: reason in flags).sum()) for reason in REASONS}}


def _render(frame, output, root, study_end):
    active = frame.loc[frame.status.ne("上市前不适用")]
    counts = {reason: int(active["flags"].map(lambda flags: reason in flags).sum()) for reason in REASONS}
    not_found = active.loc[active["flags"].map(lambda flags: REASONS[0] in flags)]
    missing_reports = not_found[["ticker", "report_period"]].drop_duplicates()
    lines = ["# Fundamental V1 逐股票、逐报告期、逐字段缺失原因审计", "",
             f"研究报告期：2020Q1—2025Q4；股票 {frame.ticker.nunique()} 只；网格 {len(frame)} 行（66 股票 × 24 报告期 × 6 特征）。",
             "读取 `fundamental_version_audit.parquet`、`fundamental_mask.parquet`、原公告索引与股票上市日期；只生成此 Markdown，不修改任何原始或特征数据。",
             "原因可以重叠；以下计数不能相加。`原始财报未找到` 表示现有官方公告索引未找到，不能证明公司从未发布。上市前报告期单列，不计入缺失原因。",
             f"索引未找到的 {counts[REASONS[0]]} 个特征格对应 {len(missing_reports)} 个股票×报告期；原始缓存数值真正缺失的组成字段格数为 {int(active.raw_missing.map(bool).sum())}。",
             "", "## 汇总", "", "| 项目 | 行数 |", "|---|---:|",
             f"| 上市前不适用 | {int(frame.status.eq('上市前不适用').sum())} |",
             f"| 研究期内可用且原件核实 | {int(frame.status.eq('研究期内可用且原件核实').sum())} |",
             f"| 研究期内可用但原件未完全核实 | {int(frame.status.eq('研究期内可用但原件未完全核实').sum())} |",
             f"| 研究期内不可用 | {int(frame.status.eq('研究期内不可用').sum())} |"]
    for reason in REASONS:
        lines.append(f"| {reason} | {counts[reason]} |")
    lines += ["", "## 每只股票的原因计数", "", "| 股票 | 有效报告期特征格 | 原报未找到 | 存在未提取 | PIT未核实 | 原件与缓存不同 | 比率缺组成字段 | 研究期不可用 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ticker, group in active.groupby("ticker"):
        values = [int(group["flags"].map(lambda flags: reason in flags).sum()) for reason in REASONS]
        lines.append(f"| {ticker} | {len(group)} | {values[0]} | {values[1]} | {values[2]} | {values[3]} | {values[4]} | {int(group.status.eq('研究期内不可用').sum())} |")
    lines += ["", "## 每个报告期和特征的原因计数", "", "| 报告期 | 特征 | 有效股票 | 原报未找到 | 未提取 | PIT未核实 | 原件不同 | 比率缺组成字段 | 不可用 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (period, feature), group in active.groupby(["report_period", "feature"]):
        values = [int(group["flags"].map(lambda flags: reason in flags).sum()) for reason in REASONS]
        lines.append(f"| {period.date()} | {feature} | {len(group)} | {values[0]} | {values[1]} | {values[2]} | {values[3]} | {values[4]} | {int(group.status.eq('研究期内不可用').sum())} |")
    lines += ["", "## 逐股票 × 报告期 × 特征明细", "",
              "字段组成：ROE=`roe`；毛利率=`revenue,operating_cost`；归母净利率=`parent_net_profit,revenue`；负债率=`total_liabilities,total_assets`；流动比率=`current_assets,current_liabilities`；现金比率=`cash,current_liabilities`。",
              f"研究期截止 {study_end.date()}。2025 年年报虽然已在公告索引中，但于 2026 年发布，故不属于研究期内可用信息。",
              "`PIT未核实` 包括原公告字段未匹配、可用日无法确定或晚于研究期；供应商 UPDATE_DATE 不能代替首次公开日。`比率缺少组成字段` 指原值缺失或组成字段在研究期内不可用，两者在明细中分别列出；无效分母另见 V1 mask 原因。",
              "", "| 股票 | 报告期 | 特征 | 原件索引/本地PDF | 公告日 | 特征值/期内可用 | available_from | 原因 | 缺原值字段 | 当时不可用组成字段 | 未提取字段 | 值不一致字段 | PIT未核实字段 | mask原因 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in frame.itertuples(index=False):
        source = ("有/有" if row.report_indexed and row.local_pdf else "有/无" if row.report_indexed else "无/无")
        values = "有/是" if row.feature_value_present and row.available_in_study else "有/否" if row.feature_value_present else "无/否"
        columns = [row.ticker, str(row.report_period.date()), row.feature, source,
                   str(row.announcement_date.date()) if pd.notna(row.announcement_date) else "—", values,
                   str(row.available_from.date()) if pd.notna(row.available_from) else "—",
                   "、".join(row.flags) if row.flags else ("上市前" if row.status == "上市前不适用" else "无"),
                   ",".join(row.raw_missing) or "—", ",".join(row.unavailable_components) or "—",
                   ",".join(row.not_extracted) or "—",
                   ",".join(row.differs) or "—", ",".join(row.pit_unverified) or "—",
                   str(row.mask_reason) if pd.notna(row.mask_reason) else "—"]
        lines.append("| " + " | ".join(columns) + " |")
    lines += ["", "逐字段原件 URL、PDF SHA256、页码、原始数值和缓存数值见 `fundamental_v1/fundamental_version_audit.parquet`。", ""]
    output.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/commodity.yaml")
    parser.add_argument("--output")
    args = parser.parse_args()
    print(audit(args.config, args.output))
