"""Build a version-aware, conservative first quarterly Fundamental branch."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data.commodity.fundamental_versions import version_audit
from data.historical.storage import write_parquet


FEATURES = {
    "roe_ytd": "financial_statements.roe (ROEJQ; weighted-average ROE as labelled in checked annual reports)",
    "gross_margin_ytd": "(income_statement.OPERATE_INCOME - OPERATE_COST) / OPERATE_INCOME",
    "net_margin_parent_ytd": "income_statement.PARENT_NETPROFIT / OPERATE_INCOME",
    "debt_ratio": "balance_sheet.TOTAL_LIABILITIES / TOTAL_ASSETS",
    "current_ratio": "balance_sheet.TOTAL_CURRENT_ASSETS / TOTAL_CURRENT_LIAB",
    "cash_ratio": "balance_sheet.MONETARYFUNDS / TOTAL_CURRENT_LIAB",
}
FEATURE_COLUMNS = tuple(FEATURES)


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _next_market_session(calendar, date):
    if pd.isna(date):
        return pd.NaT
    position = calendar.searchsorted(pd.Timestamp(date), side="right")
    return calendar[position] if position < len(calendar) else pd.NaT


def _numeric(value):
    return pd.to_numeric(value, errors="coerce")


def _max_date(*dates):
    if any(pd.isna(value) for value in dates):
        return pd.NaT
    return max(pd.Timestamp(value) for value in dates)


def _ratio(numerator, denominator, positive_numerator=False):
    numerator, denominator = _numeric(numerator), _numeric(denominator)
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        return np.nan, "missing_raw_field"
    if denominator <= 0 or (positive_numerator and numerator < 0):
        return np.nan, "invalid_denominator_or_numerator"
    value = numerator / denominator
    return (float(value), None) if np.isfinite(value) else (np.nan, "nonfinite_ratio")


def _version_index(audit):
    return {(row.ticker, pd.Timestamp(row.report_period), row.field): row
            for row in audit.itertuples(index=False)}


def _build_reports(root, audit, calendar, study_end):
    names = {"f": "financial_statements", "i": "income_statement", "b": "balance_sheet"}
    tables = {}
    for prefix, name in names.items():
        frame = pd.read_parquet(root / "stock_inputs" / f"{name}.parquet")
        frame.report_period = pd.to_datetime(frame.report_period)
        tables[prefix] = frame.set_index(["ticker", "report_period"])
    version = _version_index(audit)
    keys = sorted(set().union(*(set(table.index) for table in tables.values())))
    rows, masks = [], []
    for ticker, period in keys:
        records = {prefix: table.loc[(ticker, period)] if (ticker, period) in table.index else None
                   for prefix, table in tables.items()}
        announcements = [row.announcement_date for row in records.values() if row is not None]
        row = {"ticker": ticker, "report_period": period, "quarter_id": period.year * 4 + period.quarter,
               "announcement_date": max(pd.to_datetime(announcements)) if announcements else pd.NaT,
               "period_basis": "YTD ratios; balance sheet period-end stocks"}

        def vendor(field):
            item = version.get((ticker, period, field))
            if item is None:
                return np.nan, pd.NaT, None
            available = pd.Timestamp(item.available_from) if pd.notna(item.available_from) else pd.NaT
            if item.verification_status == "original_value_verified" and pd.notna(item.announcement_date_original):
                available = _next_market_session(calendar, item.announcement_date_original)
            return _numeric(item.current_vendor_value), available, item

        def verified(*items):
            return all(item is not None and item.verification_status == "original_value_verified" and
                       pd.notna(item.announcement_date_original) for item in items)

        roe, roe_date, roe_version = vendor("roe")
        roe_status = "original_pdf_value_verified" if verified(roe_version) else "vendor_update_gate_original_unverified"
        rev, rev_date, rev_version = vendor("revenue")
        cost, cost_date, cost_version = vendor("operating_cost")
        profit, profit_date, profit_version = vendor("parent_net_profit")
        liabilities, liabilities_date, liabilities_version = vendor("total_liabilities")
        assets, assets_date, assets_version = vendor("total_assets")
        current_assets, current_assets_date, current_assets_version = vendor("current_assets")
        current_liab, current_liab_date, current_liab_version = vendor("current_liabilities")
        cash, cash_date, cash_version = vendor("cash")

        values = {}
        values["roe_ytd"] = (float(roe) if np.isfinite(roe) else np.nan, roe_date, roe_status,
                             None if np.isfinite(roe) else "missing_raw_field")
        gross, gross_reason = _ratio(rev - cost, rev)
        values["gross_margin_ytd"] = (gross, _max_date(rev_date, cost_date),
                                       "original_pdf_values_verified" if verified(rev_version, cost_version)
                                       else "vendor_update_gate_original_unverified", gross_reason)
        net, net_reason = _ratio(profit, rev)
        net_date = _max_date(profit_date, rev_date)
        net_status = "original_pdf_values_verified" if verified(rev_version, profit_version) else "vendor_update_gate_original_unverified"
        values["net_margin_parent_ytd"] = (net, net_date, net_status, net_reason)
        debt, debt_reason = _ratio(liabilities, assets, positive_numerator=True)
        values["debt_ratio"] = (debt, _max_date(liabilities_date, assets_date),
                                "original_pdf_values_verified" if verified(liabilities_version, assets_version)
                                else "vendor_update_gate_original_unverified", debt_reason)
        current, current_reason = _ratio(current_assets, current_liab, positive_numerator=True)
        values["current_ratio"] = (current, _max_date(current_assets_date, current_liab_date),
                                   "original_pdf_values_verified" if verified(current_assets_version, current_liab_version)
                                   else "vendor_update_gate_original_unverified", current_reason)
        cash_ratio, cash_reason = _ratio(cash, current_liab, positive_numerator=True)
        values["cash_ratio"] = (cash_ratio, _max_date(cash_date, current_liab_date),
                                "original_pdf_values_verified" if verified(cash_version, current_liab_version)
                                else "vendor_update_gate_original_unverified", cash_reason)
        for name, (value, available, status, reason) in values.items():
            row[name] = value
            row[name + "_available_from"] = available
            row[name + "_pit_status"] = status if np.isfinite(value) else "missing"
            masks.append({"ticker": ticker, "report_period": period, "feature": name,
                          "raw_value": value, "available_from": available,
                          "numeric_valid": bool(np.isfinite(value)),
                          "available_in_study": bool(np.isfinite(value) and pd.notna(available) and available <= study_end),
                          "pit_status": status if np.isfinite(value) else "missing",
                          "missing_reason": reason if reason else ("source_updated_after_study" if pd.isna(available) or available > study_end else None)})
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(masks)


def _fit_train_scaler(reports, train_start, train_end, out):
    fields = list(FEATURE_COLUMNS)
    selected = reports.loc[reports.report_period.between(pd.Timestamp(train_start), pd.Timestamp(train_end))].copy()
    for column in fields:
        available = pd.to_datetime(selected[column + "_available_from"], errors="coerce")
        selected.loc[available.isna() | available.gt(pd.Timestamp(train_end)), column] = np.nan
    parameters = {}
    for column in fields:
        values = pd.to_numeric(selected[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        if len(values):
            low, high = np.quantile(values, [0.01, 0.99])
            clipped = np.clip(values, low, high)
            mean, scale = float(clipped.mean()), float(clipped.std())
        else:
            low = high = mean = 0.0
            scale = 1.0
        parameters[column] = {"lower": float(low), "upper": float(high), "mean": mean,
                              "scale": scale if scale > 0 else 1.0, "train_count": len(values)}
    path = out / "fundamental_v1_scaler.json"
    path.write_text(json.dumps({"train_start": train_start, "train_end": train_end,
                                "columns": fields, "parameters": parameters}, indent=2))
    return parameters


def single_quarter_from_ytd(current, previous, quarter, current_available, previous_available,
                            prediction_date, same_version_basis=True):
    """Audit-only safe YTD difference; Fundamental V1 itself keeps YTD ratios."""
    if pd.isna(current_available) or pd.Timestamp(current_available) > pd.Timestamp(prediction_date):
        return np.nan
    if quarter == 1:
        return float(current) if np.isfinite(current) else np.nan
    if not same_version_basis or pd.isna(previous_available) or pd.Timestamp(previous_available) > pd.Timestamp(prediction_date):
        return np.nan
    return float(current - previous) if np.isfinite(current) and np.isfinite(previous) else np.nan


def _sample_quality(reports, labels):
    by_stock = {ticker: {int(row.quarter_id): row for row in group.itertuples(index=False)}
                for ticker, group in reports.groupby("ticker")}
    data = []
    for label in labels[["ticker", "commodity", "trade_date", "split"]].itertuples(index=False):
        date = pd.Timestamp(label.trade_date)
        records = by_stock.get(label.ticker, {})
        visible = [row for row in records.values() if any(pd.notna(getattr(row, name + "_available_from")) and
                   getattr(row, name + "_available_from") <= date and np.isfinite(getattr(row, name)) for name in FEATURE_COLUMNS)]
        if visible:
            newest = max(visible, key=lambda row: row.quarter_id)
            slots = [records.get(q) for q in range(newest.quarter_id - 3, newest.quarter_id + 1)]
            masks = [row is not None and any(pd.notna(getattr(row, name + "_available_from")) and
                     getattr(row, name + "_available_from") <= date and np.isfinite(getattr(row, name)) for name in FEATURE_COLUMNS)
                     for row in slots]
            available_count = sum(masks)
            age = (date - pd.Timestamp(newest.report_period)).days
            disclosure_age = (date - pd.Timestamp(newest.announcement_date)).days if pd.notna(newest.announcement_date) else None
            feature_missing = {name: sum(not (row is not None and np.isfinite(getattr(row, name)) and
                               pd.notna(getattr(row, name + "_available_from")) and getattr(row, name + "_available_from") <= date)
                               for row in slots) for name in FEATURE_COLUMNS}
            feature_age = {}
            for name in FEATURE_COLUMNS:
                candidates = [row for row in visible if np.isfinite(getattr(row, name)) and
                              pd.notna(getattr(row, name + "_available_from")) and getattr(row, name + "_available_from") <= date]
                feature_age[name] = (date - pd.Timestamp(max(candidates, key=lambda row: row.quarter_id).report_period)).days if candidates else None
            latest_four = [str(pd.Timestamp(row.report_period).date()) if row is not None else None for row in slots]
        else:
            available_count, age, disclosure_age = 0, None, None
            feature_missing = {name: 4 for name in FEATURE_COLUMNS}
            feature_age = {name: None for name in FEATURE_COLUMNS}
            latest_four = [None] * 4
        data.append({"ticker": label.ticker, "commodity": label.commodity, "trade_date": date, "split": label.split,
                     "latest_report_period": newest.report_period if visible else pd.NaT,
                     "latest_announcement_date": newest.announcement_date if visible else pd.NaT,
                     "report_age_days": age, "disclosure_age_days": disclosure_age,
                     "visible_quarters_last_four": available_count, "four_consecutive": available_count == 4,
                     "latest_four_quarters": json.dumps(latest_four),
                     **{name + "_latest_age_days": feature_age[name] for name in FEATURE_COLUMNS},
                     **{name + "_missing_quarters": count for name, count in feature_missing.items()}})
    return pd.DataFrame(data)


def build(config_path="config/commodity.yaml", refresh_originals=False):
    cfg = yaml.safe_load(Path(config_path).read_text())
    root = Path(cfg["data_dir"])
    out = root / "fundamental_v1"
    out.mkdir(exist_ok=True)
    frozen = [root / "stage2_initial" / name for name in ("features.parquet", "labels.parquet", "manifest.json")]
    frozen += [root / "factor_v2" / name for name in ("factor_features_v2.parquet", "factor_feature_manifest.json")]
    frozen += [root / "issue_resolution" / name for name in ("continuous_returns.parquet", "commodity_features_rollover_fixed.parquet")]
    before = {str(path): _hash(path) for path in frozen}
    version_sources = [root / "stock_inputs" / f"{name}.parquet" for name in
                       ("financial_statements", "income_statement", "balance_sheet")]
    for year in range(2020, 2026):
        quarterly_audit = root / "raw" / "cninfo" / f"quarterly_{year}" / f"quarterly_{year}_field_audit.parquet"
        if quarterly_audit.exists():
            version_sources.append(quarterly_audit)
    source_hashes = {str(path): _hash(path) for path in version_sources}
    version_path = out / "fundamental_version_audit.parquet"
    version_source_path = out / "fundamental_version_source_hashes.json"
    if refresh_originals or not version_path.exists():
        versions = version_audit(root)
        write_parquet(versions, version_path)
        version_source_path.write_text(json.dumps(source_hashes, indent=2))
    else:
        if not version_source_path.exists() or json.loads(version_source_path.read_text()) != source_hashes:
            raise ValueError("Financial source table changed; rerun with --refresh-originals")
        versions = pd.read_parquet(version_path)
        for path, expected in versions[["source_pdf", "source_sha256"]].dropna().drop_duplicates().itertuples(index=False):
            if _hash(path) != expected:
                raise ValueError(f"Original PDF changed: {path}")
    calendar_frame = pd.read_parquet(cfg["trading_calendar_path"])
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_frame.loc[calendar_frame.is_open, "trade_date"]).sort_values().unique())
    calendar = calendar[calendar <= pd.Timestamp(cfg["end"])]
    reports, masks = _build_reports(root, versions, calendar, pd.Timestamp(cfg["end"]))
    write_parquet(reports, out / "fundamental_v1.parquet")
    write_parquet(masks, out / "fundamental_mask.parquet")
    train_start, train_end = cfg["stage2_splits"]["train"]
    scaler = _fit_train_scaler(reports, train_start, train_end, out)
    labels = pd.read_parquet(root / "stage2_initial" / "labels.parquet")
    quality = _sample_quality(reports, labels)
    write_parquet(quality, out / "fundamental_sample_quality.parquet")
    future_report_count = int((quality.latest_report_period > quality.trade_date).sum())
    future_announcement_count = int((quality.latest_announcement_date > quality.trade_date).sum())
    if future_report_count or future_announcement_count:
        raise ValueError("Future report or announcement entered a prediction sample")
    # Audit summaries are generated from the existing label anchors, never from a new split.
    group_stats = []
    for (commodity, split), group in quality.groupby(["commodity", "split"]):
        age = group.report_age_days.dropna()
        group_stats.append({"commodity": commodity, "split": split, "labels": len(group),
                            "stocks": int(group.ticker.nunique()), "four_quarters": int(group.four_consecutive.sum()),
                            "age_over_180": int(age.gt(180).sum()), "age_over_365": int(age.gt(365).sum()),
                            "median_report_age": float(age.median()) if len(age) else None,
                            "median_disclosure_age": float(group.disclosure_age_days.median()) if group.disclosure_age_days.notna().any() else None,
                            "feature_age_over_365": {name: int(group[name + "_latest_age_days"].gt(365).sum())
                                                     for name in FEATURE_COLUMNS},
                            "feature_missing_rate": {name: float(group[name + "_missing_quarters"].sum() / (4 * len(group)))
                                                     for name in FEATURE_COLUMNS}})
    stock_stats = []
    for (ticker, split), group in quality.groupby(["ticker", "split"]):
        stock_stats.append({"ticker": ticker, "split": split, "labels": len(group),
                            "four_quarter_rate": float(group.four_consecutive.mean()),
                            "median_report_age": float(group.report_age_days.median()) if group.report_age_days.notna().any() else None,
                            "median_disclosure_age": float(group.disclosure_age_days.median()) if group.disclosure_age_days.notna().any() else None,
                            "age_over_180": int(group.report_age_days.gt(180).sum()),
                            "age_over_365": int(group.report_age_days.gt(365).sum()),
                            "feature_missing_rate": {name: float(group[name + "_missing_quarters"].sum() / (4 * len(group)))
                                                     for name in FEATURE_COLUMNS}})
    after = {str(path): _hash(path) for path in frozen}
    if after != before:
        raise ValueError("Frozen input changed during Fundamental V1 build")
    quarterly_summary = {}
    for year in range(2020, 2026):
        raw = root / "raw" / "cninfo" / f"quarterly_{year}"
        index_path = raw / f"quarterly_{year}_index.parquet"
        audit_path = raw / f"quarterly_{year}_field_audit.parquet"
        if index_path.exists() and audit_path.exists():
            index = pd.read_parquet(index_path)
            field_audit = pd.read_parquet(audit_path)
            quarterly_summary[str(year)] = {"pdfs": int(index.status.eq("downloaded").sum()),
                                            "missing_announcements": int(index.status.eq("missing_announcement").sum()),
                                            "field_status": field_audit.verification_status.value_counts().to_dict()}
    manifest = {"features": FEATURES, "feature_columns": list(FEATURE_COLUMNS), "feature_count": len(FEATURE_COLUMNS),
                "tensor_shape": [4, len(FEATURE_COLUMNS)], "ratio_basis": "YTD for income ratios; period-end for balance ratios",
                "roic_excluded": "Provider ROIC definition lacks verified NOPAT and invested-capital formula",
                "pit_status_codes": {"missing": 0, "vendor_update_gate_original_unverified": 1,
                                     "original_pdf_value_verified": 2, "original_pdf_values_verified": 2},
                "vendor_gate_is_original_version_verified": False,
                "actual_first_available_date": "unknown; next market session after original PDF announcement for verified values",
                "source_files": {"version_audit": str(version_path), "original_reports": ["raw/cninfo/annual_pdf"] +
                                 [f"raw/cninfo/quarterly_{year}/pdf" for year in range(2020, 2026)]},
                "quarterly_original_audit": quarterly_summary,
                "rows": len(reports), "stocks": int(reports.ticker.nunique()), "mask_rows": len(masks),
                "version_status_counts": versions.verification_status.value_counts().to_dict(),
                "pdf_extraction_status_counts": versions.loc[versions.source_pdf.notna(), ["source_pdf", "extraction_status"]].drop_duplicates("source_pdf").extraction_status.value_counts().to_dict(),
                "pdfs_with_local_evidence": int(versions.source_pdf.dropna().nunique()),
                "by_commodity_split": group_stats, "by_stock_split": stock_stats,
                "leakage_checks": {"future_report_count": future_report_count,
                                   "future_announcement_count": future_announcement_count},
                "train_scaler": {"path": str(out / "fundamental_v1_scaler.json"), "parameters": scaler},
                "frozen_file_sha256": after, "frozen_files_unchanged": True,
                "training_ready": False,
                "blockers": ["Some original quarterly PDF fields still cannot be reliably extracted",
                             "Many historical vendor values have no verified original version",
                             "ROIC definition not verified", "Commodity mapping remains historical backfill"]}
    (out / "fundamental_feature_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str, allow_nan=False))
    pit_lines = ["# Fundamental V1 PIT 与版本审计", "", "当前版本只作可追溯试验输入，**不满足正式模型训练的严格 PIT 要求**。",
                 f"版本审计 {len(versions)} 条字段记录、本地原公告 PDF {versions.source_pdf.dropna().nunique()} 份；" + "、".join(f"{key} {value}" for key, value in versions.verification_status.value_counts().items()) + "。",
                 "2025 季报字段核对：" + "、".join(f"{key} {value}" for key, value in versions.loc[versions.report_period.dt.year.eq(2025), "verification_status"].value_counts().items()) + "。",
                 "", "## 2020—2025 原季报下载与核验", "", "| 年度 | PDF | 未找到公告 | 字段一致 | 字段不同 | 字段未核实 |", "|---|---:|---:|---:|---:|---:|"]
    for year, item in quarterly_summary.items():
        counts = item["field_status"]
        pit_lines.append(f"| {year} | {item['pdfs']} | {item['missing_announcements']} | {counts.get('original_value_verified', 0)} | {counts.get('original_value_differs', 0)} | {counts.get('unverified', 0)} |")
    pit_lines += ["", "字段不同不自动认定为修订；可能涉及金额单位、财务口径或 PDF 抽取。只有原公告值与缓存一致且定位明确的字段才提前开放。", "",
                 "`original_value_verified` 表示本地巨潮原始公告明确提取并与当前供应商值相符；不相符者保留两边数值与 PDF 页码，等待人工复核，不自动按公告日回填。",
                 "对仅有供应商缓存的字段，数值最早只在 `UPDATE_DATE` 后一 A 股交易日开放，状态为 `vendor_update_gate_original_unverified`；这不是原公告版本核实。`actual_first_available_date` 未知。",
                 "", "## 已发现的原公告差异", "", "| 股票 | 报告期 | 字段 | PDF 原值 | 当前缓存值 | PDF 页码 |", "|---|---|---|---:|---:|---:|"]
    examples = versions.loc[versions.verification_status.eq("original_value_extracted_vendor_differs") &
                            versions.report_period.dt.year.eq(2024)].head(25)
    for row in examples.itertuples(index=False):
        pit_lines.append(f"| {row.ticker} | {pd.Timestamp(row.report_period).date()} | {row.field} | {row.original_value:.6g} | {row.current_vendor_value:.6g} | {row.page} |")
    pit_lines += ["", "差异可能来自财报重述、供应商口径或 PDF 抽取；不能仅据差值断定原因。逐条原句、URL、哈希与状态见 `fundamental_version_audit.parquet`。",
                  "2025 年 Q1—Q3 原公告 PDF 已通过沙盒外网络缓存 198 份；仅对财务摘要或明确单位的合并报表中能定位且与供应商值一致的字段按公告次一交易日开放。其余字段维持未核实状态。2025 年报本身于 2026 年公告，不属于研究期内可用信息。",
                  "", "## 财务口径", "", "ROE 使用来源 ROEJQ；经本地原公告匹配的值确认其为加权平均 ROE。",
                  "ROIC 候选口径为 NOPAT / 平均投入资本，其中 NOPAT 通常由 EBIT 和有效税率计算、投入资本涉及有息负债和经营现金调整；当前供应商直接 ROIC 字段未核实这两部分的定义及历史版本，因此未加入 V1。",
                  "利润率分子分母来自同一期 YTD 利润表，不做比率差分；负债、流动和现金比率来自期末资产负债表。无效分母保留缺失与原因。",
                  "", "## 2025 可用性", "", "2025 年报告虽然在供应商表中存在，利润表及财务指标的当前缓存版本 `UPDATE_DATE` 在 2026 年，不能直接用于 2025。现已缓存 Q1—Q3 原件，并核对部分 ROE、收入、归母净利润、营业成本及资产负债项目；Q2 的部分报表字段及 Q3 ROE 仍无法可靠自动抽取，不能据此宣称七项完整季度输入已核实。", ""]
    (out / "fundamental_pit_report.md").write_text("\n".join(pit_lines))
    quality_lines = ["# Fundamental V1 质量与时效性", "", f"报表行 {len(reports)}，股票 {reports.ticker.nunique()}，掩码行 {len(masks)}；候选标签锚点 {len(quality)}。",
                     f"实际维度 `[4,{len(FEATURE_COLUMNS)}]`；ROIC 因定义未核实排除。季度比率是累计口径，资产负债比率是期末口径；本版不把累计比率相减。",
                     f"逐锚点检查未来报告期 {future_report_count} 条、未来公告日期 {future_announcement_count} 条；旧标签与其他输入分支文件哈希未改变。",
                     "", "| 商品 | 分割 | 标签 | 四季有数 | 超180天 | 超365天 | 中位报告年龄 |", "|---|---|---:|---:|---:|---:|---:|"]
    for item in group_stats:
        quality_lines.append(f"| {item['commodity']} | {item['split']} | {item['labels']} | {item['four_quarters']} | {item['age_over_180']} | {item['age_over_365']} | {item['median_report_age']} |")
    quality_lines += ["", "## 2025 Test 逐特征缺失率", "", "总体报告年龄可由较新的资产负债表决定；下表直接展示利润表特征的缺口。",
                     "", "| 商品 | ROE 缺失 | 毛利率缺失 | 归母净利率缺失 | 负债率缺失 | 流动比率缺失 | 现金比率缺失 | 毛利率最新值超365天 |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for item in group_stats:
        if item["split"] != "test":
            continue
        rates = item["feature_missing_rate"]
        quality_lines.append("| " + item["commodity"] + " | " + " | ".join(f"{rates[name]:.1%}" for name in FEATURE_COLUMNS) +
                             f" | {item['feature_age_over_365']['gross_margin_ytd']} |")
    quality_lines += ["", "各商品、股票和分割的逐特征缺失率在 JSON 清单；缺失季度与缺失特征均保留 mask。报告年龄、公告年龄与季度连续性按预测日动态计算。",
                     "Train 2020—2023 的可见报告值拟合每列 1%/99% 截尾和标准化；Validation/Test 只读取保存参数。原始数值留在 `fundamental_v1.parquet`，缩放仅在 Dataset 读取时进行。",
                     "`fundamental_sample_quality.parquet` 逐股票、商品、预测日保留最新四季、报告年龄、公告年龄和逐特征年龄。总体报告年龄取**至少一个特征可用**的最新报告；2025 年可能只有资产负债表较新，利润率仍旧。逐特征年龄必须结合缺失率查看。",
                     "单季度流量尚未作为输入。审计中的 Q2/Q3/Q4 差分只做可行性检查；不同财报版本不能直接相减。",
                     "", "## 训练条件", "", "**未满足**：多数历史值缺原始公告版本核对；2025 原件虽已取得，部分财务字段仍未可靠抽取。可用本版验证张量接口和缺失处理，不可声称完成无前瞻历史训练数据。", ""]
    (out / "fundamental_quality_report.md").write_text("\n".join(quality_lines))
    return {"reports": len(reports), "features": len(FEATURE_COLUMNS), "version_rows": len(versions),
            "training_ready": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/commodity.yaml")
    parser.add_argument("--refresh-originals", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.config, args.refresh_originals), ensure_ascii=False))
