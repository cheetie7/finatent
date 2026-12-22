"""Read-only Stage 2.3 audit of finance tables and quarterly input feasibility."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml


TABLES = {
    "financial_indicator": ("stock_inputs/financial_statements.parquet", "Eastmoney via AKShare; stock_financial_analysis_indicator_em"),
    "cash_flow_summary": ("stock_inputs/financial_cash_amount.parquet", "Eastmoney cash report via limited endpoint"),
    "income_statement": ("stock_inputs/income_statement.parquet", "Eastmoney income_statement"),
    "balance_sheet": ("stock_inputs/balance_sheet.parquet", "Eastmoney balance_sheet"),
    "business_segments": ("business_segments.parquet", "Eastmoney stock_zygc_em"),
}


def spec(group, formula, fields=(), *, quarterly=(), previous=(), yoy=False, status="conditional", reason="", duplicate="none"):
    return {"group": group, "formula": formula, "fields": list(fields), "quarterly_flows": list(quarterly),
            "previous_quarter_fields": list(previous), "previous_year": yoy,
            "assessment": status, "limitation": reason, "duplicate": duplicate}


FEATURES = {
    "roe": spec("profitability", "reported ROE YTD", ["f.roe"], status="direct_ytd", duplicate="Fundamental V1 roe_pit"),
    "roic": spec("profitability", "reported ROIC YTD", ["f.roic"], status="direct_ytd", duplicate="Fundamental V1 roic_pit"),
    "roa": spec("profitability", "4 × net_income_quarter / average(total_assets current, prior quarter)", ["i.NETPROFIT", "b.TOTAL_ASSETS"], quarterly=["i.NETPROFIT"], previous=["b.TOTAL_ASSETS"], reason="Annualization and average assets must be validated"),
    "gross_margin": spec("profitability", "(revenue_quarter - cost_quarter) / revenue_quarter", ["i.OPERATE_INCOME", "i.OPERATE_COST"], quarterly=["i.OPERATE_INCOME", "i.OPERATE_COST"], duplicate="Fundamental V1 gross_margin_pit uses YTD direct"),
    "net_margin": spec("profitability", "parent_net_profit_quarter / revenue_quarter", ["i.PARENT_NETPROFIT", "i.OPERATE_INCOME"], quarterly=["i.PARENT_NETPROFIT", "i.OPERATE_INCOME"], duplicate="Fundamental V1 net_margin_pit uses YTD ratio"),
    "operating_margin": spec("profitability", "operating_profit_quarter / revenue_quarter", ["i.OPERATE_PROFIT", "i.OPERATE_INCOME"], quarterly=["i.OPERATE_PROFIT", "i.OPERATE_INCOME"]),
    "ebitda_margin": spec("profitability", "EBITDA_quarter / revenue_quarter", status="not_reliable", reason="Raw cash report has only partial depreciation/amortization disclosure; no verified complete EBITDA series"),
    "revenue_yoy": spec("growth", "revenue_quarter / revenue_same_quarter_last_year - 1", ["i.OPERATE_INCOME"], quarterly=["i.OPERATE_INCOME"], yoy=True),
    "net_profit_yoy": spec("growth", "parent_profit_quarter / parent_profit_same_quarter_last_year - 1", ["i.PARENT_NETPROFIT"], quarterly=["i.PARENT_NETPROFIT"], yoy=True, reason="Negative/zero prior profit needs explicit policy"),
    "operating_profit_yoy": spec("growth", "operating_profit_quarter / same_quarter_last_year - 1", ["i.OPERATE_PROFIT"], quarterly=["i.OPERATE_PROFIT"], yoy=True, reason="Negative/zero prior profit needs explicit policy"),
    "eps_growth": spec("growth", "basic_EPS_quarter / same_quarter_last_year - 1", ["i.BASIC_EPS"], quarterly=["i.BASIC_EPS"], yoy=True, reason="Split-adjusted EPS comparability must be checked"),
    "total_asset_growth": spec("growth", "total_assets / total_assets_same_quarter_last_year - 1", ["b.TOTAL_ASSETS"], yoy=True),
    "operating_cash_flow": spec("cash_flow", "CFO_YTD - previous_quarter_CFO_YTD; Q1=CFO_YTD", ["c.cfo_ytd_cny"], quarterly=["c.cfo_ytd_cny"]),
    "free_cash_flow": spec("cash_flow", "CFO_quarter - capital_expenditure_quarter", ["c.cfo_ytd_cny", "c.capex_ytd_cny"], quarterly=["c.cfo_ytd_cny", "c.capex_ytd_cny"]),
    "cfo_net_income": spec("cash_flow", "CFO_quarter / net_income_quarter", ["c.cfo_ytd_cny", "i.NETPROFIT"], quarterly=["c.cfo_ytd_cny", "i.NETPROFIT"], reason="Zero net income invalid"),
    "cfo_revenue": spec("cash_flow", "CFO_quarter / revenue_quarter", ["c.cfo_ytd_cny", "i.OPERATE_INCOME"], quarterly=["c.cfo_ytd_cny", "i.OPERATE_INCOME"]),
    "accrual_ratio": spec("cash_flow", "(net_income_quarter - CFO_quarter) / average(total_assets current, prior quarter)", ["i.NETPROFIT", "c.cfo_ytd_cny", "b.TOTAL_ASSETS"], quarterly=["i.NETPROFIT", "c.cfo_ytd_cny"], previous=["b.TOTAL_ASSETS"]),
    "debt_ratio": spec("health", "total_liabilities / total_assets", ["b.TOTAL_LIABILITIES", "b.TOTAL_ASSETS"], duplicate="Fundamental V1 debt_ratio_pit"),
    "current_ratio": spec("health", "current_assets / current_liabilities", ["b.TOTAL_CURRENT_ASSETS", "b.TOTAL_CURRENT_LIAB"], duplicate="Fundamental V1 current_ratio_pit"),
    "quick_ratio": spec("health", "(current_assets - inventory) / current_liabilities", ["b.TOTAL_CURRENT_ASSETS", "b.INVENTORY", "b.TOTAL_CURRENT_LIAB"]),
    "cash_ratio": spec("health", "cash_and_equivalents / current_liabilities", ["b.MONETARYFUNDS", "b.TOTAL_CURRENT_LIAB"]),
    "interest_coverage": spec("health", "(profit_before_tax_quarter + interest_expense_quarter) / interest_expense_quarter", ["i.TOTAL_PROFIT", "i.FE_INTEREST_EXPENSE"], quarterly=["i.TOTAL_PROFIT", "i.FE_INTEREST_EXPENSE"], reason="Interest expense sign and accounting scope require validation"),
    "net_debt_ebitda": spec("health", "(short_debt + long_debt - cash) / EBITDA", status="not_reliable", reason="EBITDA and complete debt components unavailable"),
    "inventory_turnover": spec("efficiency", "operating_cost_quarter / average(inventory current, prior quarter)", ["i.OPERATE_COST", "b.INVENTORY"], quarterly=["i.OPERATE_COST"], previous=["b.INVENTORY"]),
    "accounts_receivable_turnover": spec("efficiency", "revenue_quarter / average(accounts_receivable current, prior quarter)", ["i.OPERATE_INCOME", "b.ACCOUNTS_RECE"], quarterly=["i.OPERATE_INCOME"], previous=["b.ACCOUNTS_RECE"]),
    "total_asset_turnover": spec("efficiency", "revenue_quarter / average(total_assets current, prior quarter)", ["i.OPERATE_INCOME", "b.TOTAL_ASSETS"], quarterly=["i.OPERATE_INCOME"], previous=["b.TOTAL_ASSETS"]),
    "fixed_asset_turnover": spec("efficiency", "revenue_quarter / average(fixed_assets current, prior quarter)", ["i.OPERATE_INCOME", "b.FIXED_ASSET"], quarterly=["i.OPERATE_INCOME"], previous=["b.FIXED_ASSET"]),
    "commodity_revenue_share": spec("commodity_exposure", "verified commodity revenue / company revenue", status="not_reliable", reason="Segment rows have no usable available_from and broad segment names mix commodities and processing"),
    "commodity_cost_share": spec("commodity_exposure", "verified commodity cost / company operating cost", status="unavailable", reason="No product/commodity-specific cost table"),
    "commodity_production": spec("commodity_exposure", "commodity physical production in consistent unit", status="unavailable", reason="No structured time-series production volume"),
    "commodity_sales_volume": spec("commodity_exposure", "commodity physical sales in consistent unit", status="unavailable", reason="No structured time-series sales volume"),
    "unit_production_cost": spec("commodity_exposure", "commodity production cost / commodity production", status="unavailable", reason="Neither reliable commodity-specific cost nor quantity exists"),
    "inventory": spec("commodity_exposure", "company-wide balance-sheet inventory", ["b.INVENTORY"], status="company_total_only", reason="Company-wide inventory is not commodity-specific"),
    "production_capacity": spec("commodity_exposure", "verified commodity capacity by reporting period", status="unavailable", reason="No structured historical capacity table"),
    "capacity_utilization": spec("commodity_exposure", "commodity production / commodity capacity", status="unavailable", reason="Production and capacity time series absent"),
}

RAW_INDICATOR_ALTERNATIVES = {
    "roa": "ZZCJLL", "net_margin": "XSJLL", "revenue_yoy": "TOTALOPERATEREVETZ",
    "net_profit_yoy": "PARENTNETPROFITTZ", "eps_growth": "EPSJBTZ",
    "cash_ratio": "CASH_RATIO", "interest_coverage": "INTEREST_COVERAGE_RATIO",
    "inventory_turnover": "CHZZTS", "accounts_receivable_turnover": "YSZKZZTS",
    "total_asset_turnover": "ZZCZZTS", "fixed_asset_turnover": "FIXED_ASSET_TR",
}


def _iso(value):
    return None if pd.isna(value) else str(pd.Timestamp(value).date())


def _inventory(root):
    result = {}
    frames = {}
    for name, (relative, source) in TABLES.items():
        path = root / relative
        if not path.exists():
            result[name] = {"file": str(path), "exists": False, "source": source, "fields": []}
            continue
        frame = pd.read_parquet(path)
        frames[name] = frame
        fields = [{"name": f.name, "dtype": str(f.type), "nonmissing": int(frame[f.name].notna().sum()),
                   "missing_rate": float(frame[f.name].isna().mean())} for f in pq.read_schema(path)]
        period_col = "report_date" if name == "business_segments" else "report_period"
        dates = pd.to_datetime(frame[period_col], errors="coerce")
        availability = pd.to_datetime(frame.available_from, errors="coerce")
        announcement = pd.to_datetime(frame.announcement_date, errors="coerce") if "announcement_date" in frame else pd.Series(pd.NaT, index=frame.index)
        update = pd.to_datetime(frame.vendor_update_date, errors="coerce") if "vendor_update_date" in frame else pd.Series(pd.NaT, index=frame.index)
        key = ["ticker", period_col] if name != "business_segments" else ["ticker", period_col, "category", "segment_name"]
        result[name] = {"file": str(path), "exists": True, "source": source,
                        "rows": int(len(frame)), "stocks": int(frame.ticker.nunique()), "fields": fields,
                        "report_start": _iso(dates.min()), "report_end": _iso(dates.max()),
                        "announcement_start": _iso(announcement.min()), "announcement_end": _iso(announcement.max()),
                        "vendor_update_start": _iso(update.min()), "vendor_update_end": _iso(update.max()),
                        "vendor_updated_after_announcement": int((update > announcement).sum()),
                        "availability_rows": int(availability.notna().sum()),
                        "rows_by_report_year": {str(y): int(dates.dt.year.eq(y).sum()) for y in range(2020, 2026)},
                        "stocks_by_report_year": {str(y): int(frame.loc[dates.dt.year.eq(y), "ticker"].nunique()) for y in range(2020, 2026)},
                        "available_by_report_year": {str(y): int(availability.loc[dates.dt.year.eq(y)].notna().sum()) for y in range(2020, 2026)},
                        "duplicate_keys": int(frame.duplicated(key).sum()),
                        "period_basis": frame.period_basis.value_counts(dropna=False).to_dict() if "period_basis" in frame else None}
    result["cash_flow_statement"] = {"exists": False, "note": "No normalized cash_flow_statement.parquet; cash_flow_summary and raw cash endpoint are present"}
    return result, frames


def _raw_cash_inventory(root):
    paths = sorted((root / "raw" / "eastmoney" / "cash_report_2018_2025_v1" / "producer_financial_cash").glob("*.parquet"))
    fields = {}
    rows = 0
    for path in paths:
        frame = pd.read_parquet(path)
        rows += len(frame)
        for name in frame.columns:
            item = fields.setdefault(name, {"nonmissing": 0, "dtype": str(frame[name].dtype)})
            item["nonmissing"] += int(frame[name].notna().sum())
    return {"cache_files": len(paths), "rows": rows, "field_count": len(fields), "fields": fields,
            "source": "Eastmoney xjllbAjaxNew raw cache; no normalized full cash-flow statement"}


def _raw_indicator_inventory(root):
    paths = sorted((root / "raw" / "akshare" / "1.19.1" / "producer_financial_indicators").glob("*.parquet"))
    frames = [pd.read_parquet(path) for path in paths]
    if not frames:
        return {"cache_files": 0, "rows": 0, "fields": {}}
    data = pd.concat(frames, ignore_index=True)
    report_dates = pd.to_datetime(data.REPORT_DATE, errors="coerce")
    updates = pd.to_datetime(data.UPDATE_DATE, errors="coerce")
    notices = pd.to_datetime(data.NOTICE_DATE, errors="coerce")
    study = report_dates.dt.year.between(2020, 2025)
    pit = study & updates.ge(notices) & updates.le(pd.Timestamp("2025-12-31"))
    fields = {}
    for column in data:
        numeric = pd.to_numeric(data[column], errors="coerce")
        fields[column] = {"dtype": str(data[column].dtype), "nonmissing": int(data[column].notna().sum()),
                          "study_nonmissing": int(data.loc[study, column].notna().sum()),
                          "study_numeric": int(numeric.loc[study].notna().sum()),
                          "pit_numeric_by_end_2025": int(numeric.loc[pit].notna().sum())}
    return {"cache_files": len(paths), "rows": len(data), "study_rows": int(study.sum()),
            "study_updated_by_end_2025": int(pit.sum()), "field_count": len(fields), "fields": fields,
            "source": "AKShare stock_financial_analysis_indicator_em raw cache, Eastmoney underlying"}


def _joined(fin, cash, income, balance):
    tables = {"f": fin, "c": cash, "i": income, "b": balance}
    merged = None
    for prefix, frame in tables.items():
        own = frame.copy()
        own.report_period = pd.to_datetime(own.report_period)
        own = own.rename(columns={col: f"{prefix}.{col}" for col in own if col not in ("ticker", "report_period")})
        merged = own if merged is None else merged.merge(own, on=["ticker", "report_period"], how="outer", validate="one_to_one")
    merged = merged.sort_values(["ticker", "report_period"]).reset_index(drop=True)
    merged["qid"] = merged.report_period.dt.year * 4 + merged.report_period.dt.quarter
    return merged


def _candidate_coverage(joined, start, end):
    base = joined.loc[joined.report_period.between(start, end)].copy()
    lookup = joined.set_index(["ticker", "qid"])
    result = {}
    for name, feature in FEATURES.items():
        if not feature["fields"]:
            result[name] = {**feature, "raw_valid_rows": 0, "pit_valid_rows": 0,
                            "report_rows": int(len(base)), "raw_coverage": 0.0, "pit_coverage": 0.0,
                            "missing_rate": 1.0}
            continue
        valid = np.ones(len(base), dtype=bool)
        pit = np.ones(len(base), dtype=bool)

        def require(fields, qid, conditional=None):
            nonlocal valid, pit
            keys = pd.MultiIndex.from_arrays([base.ticker.to_numpy(), qid], names=["ticker", "qid"])
            for field in fields:
                source = field.split(".", 1)[0]
                if field not in lookup:
                    ok = np.zeros(len(base), dtype=bool)
                    available = ok
                else:
                    values = pd.to_numeric(lookup[field].reindex(keys), errors="coerce").to_numpy()
                    available_dates = pd.to_datetime(lookup[f"{source}.available_from"].reindex(keys), errors="coerce")
                    ok = np.isfinite(values)
                    available = available_dates.notna().to_numpy() & available_dates.le(pd.Timestamp(end)).to_numpy()
                if conditional is not None:
                    ok = ok | ~conditional
                    available = available | ~conditional
                valid &= ok
                pit &= available

        qid = base.qid.to_numpy()
        q1 = base.report_period.dt.quarter.eq(1).to_numpy()
        require(feature["fields"], qid)
        if feature["quarterly_flows"]:
            require(feature["quarterly_flows"], qid - 1, ~q1)
        if feature["previous_quarter_fields"]:
            require(feature["previous_quarter_fields"], qid - 1)
        if feature["previous_year"]:
            require(feature["fields"], qid - 4)
            if feature["quarterly_flows"]:
                require(feature["quarterly_flows"], qid - 5, ~q1)
        both = valid & pit
        result[name] = {**feature, "raw_valid_rows": int(valid.sum()), "pit_valid_rows": int(both.sum()),
                        "report_rows": int(len(base)), "raw_coverage": float(valid.mean()),
                        "pit_coverage": float(both.mean()), "missing_rate": float(1 - both.mean())}
    return result


def _quarter_sequences(joined, labels, end):
    core = joined.copy()
    core["core_available"] = pd.to_datetime(core[[f"{prefix}.available_from" for prefix in ("f", "c", "i", "b")]].max(axis=1), errors="coerce")
    for prefix in ("f", "c", "i", "b"):
        core.loc[pd.to_datetime(core[f"{prefix}.available_from"], errors="coerce").isna(), "core_available"] = pd.NaT
    core = core.loc[core.core_available.notna() & core.core_available.le(pd.Timestamp(end))]
    label = labels[["ticker", "commodity", "trade_date", "split"]].copy()
    label.trade_date = pd.to_datetime(label.trade_date)
    records = []
    core_by_stock = {ticker: group[["qid", "report_period", "core_available"]].sort_values("report_period").to_dict("records")
                     for ticker, group in core.groupby("ticker")}
    for row in label.itertuples(index=False):
        visible = [x for x in core_by_stock.get(row.ticker, []) if x["core_available"] <= row.trade_date]
        latest = visible[-4:]
        quarters = [int(x["qid"]) for x in latest]
        consecutive = len(quarters) == 4 and quarters == list(range(quarters[-1] - 3, quarters[-1] + 1))
        age = (row.trade_date - latest[-1]["report_period"]).days if latest else None
        records.append({"ticker": row.ticker, "commodity": row.commodity, "trade_date": row.trade_date,
                        "split": row.split, "visible_quarters": len(visible), "four_consecutive": bool(consecutive),
                        "latest_report_age_days": age, "latest_report_period": latest[-1]["report_period"] if latest else pd.NaT})
    result = pd.DataFrame(records)
    coverage = []
    for (commodity, split), group in result.groupby(["commodity", "split"]):
        latest_age = group.latest_report_age_days.dropna()
        coverage.append({"commodity": commodity, "split": split, "label_rows": len(group),
                         "stocks": int(group.ticker.nunique()),
                         "with_one_quarter": int(group.visible_quarters.ge(1).sum()),
                         "with_two_quarters": int(group.visible_quarters.ge(2).sum()),
                         "with_four_quarters": int(group.visible_quarters.ge(4).sum()),
                         "with_four_consecutive": int(group.four_consecutive.sum()),
                         "four_consecutive_rate": float(group.four_consecutive.mean()),
                         "latest_report_over_365_days": int(latest_age.gt(365).sum()),
                         "latest_report_age_median_days": float(latest_age.median()) if len(latest_age) else None})
    return result, coverage


def run(config_path="config/commodity.yaml"):
    cfg = yaml.safe_load(Path(config_path).read_text())
    root = Path(cfg["data_dir"])
    out = root / "fundamental_audit"
    out.mkdir(exist_ok=True)
    inventory, frames = _inventory(root)
    cash_raw = _raw_cash_inventory(root)
    indicator_raw = _raw_indicator_inventory(root)
    mapping = pd.read_parquet(root / "commodity_stock_mapping_initial.parquet")
    labels = pd.read_parquet(root / "stage2_initial" / "labels.parquet")
    joined = _joined(frames["financial_indicator"], frames["cash_flow_summary"],
                     frames["income_statement"], frames["balance_sheet"])
    feature_audit = _candidate_coverage(joined, cfg["start"], cfg["end"])
    for name, field in RAW_INDICATOR_ALTERNATIVES.items():
        counts = indicator_raw["fields"].get(field, {})
        feature_audit[name]["raw_indicator_alternative"] = {
            "field": field, "study_numeric_rows": counts.get("study_numeric", 0),
            "study_rows": indicator_raw.get("study_rows", 0),
            "updated_by_end_2025_numeric_rows": counts.get("pit_numeric_by_end_2025", 0),
            "unit_and_historical_revision_verified": False}
    sequences, coverage = _quarter_sequences(joined, labels, cfg["end"])
    announcement_only = {}
    for name in ("financial_indicator", "cash_flow_summary", "income_statement", "balance_sheet"):
        frame = frames[name]
        periods = pd.to_datetime(frame.report_period)
        announced = pd.to_datetime(frame.announcement_date, errors="coerce").le(pd.Timestamp(cfg["end"]))
        announcement_only[name] = {str(y): int((periods.dt.year.eq(y) & announced).sum()) for y in range(2020, 2026)}
    test_latest_period = {str(period.date()): int(count) for period, count in
                          sequences.loc[sequences.split.eq("test"), "latest_report_period"].value_counts().sort_index().items()}
    by_commodity = []
    for commodity, group in mapping.groupby("commodity"):
        related = set(group.ticker)
        quarter = joined.loc[joined.ticker.isin(related) & joined.report_period.between(cfg["start"], cfg["end"])]
        seq = sequences.loc[sequences.commodity.eq(commodity)]
        by_commodity.append({"commodity": commodity, "mapped_stocks": len(related),
                             "stocks_with_income_rows": int(quarter.loc[quarter["i.announcement_date"].notna(), "ticker"].nunique()),
                             "stocks_with_pit_income_rows": int(quarter.loc[quarter["i.available_from"].notna(), "ticker"].nunique()),
                             "stocks_with_pit_2025_income_rows": int(quarter.loc[quarter.report_period.dt.year.eq(2025) & quarter["i.available_from"].notna(), "ticker"].nunique()),
                             "label_rows": int(len(seq)), "four_consecutive_label_rows": int(seq.four_consecutive.sum()),
                             "four_consecutive_rate": float(seq.four_consecutive.mean()) if len(seq) else None,
                             "mapping_pit_verified": int(group.point_in_time_verified.fillna(False).sum()),
                             "commodity_revenue_share_rows": int(group.revenue_share.notna().sum())})
    period = joined.loc[joined.report_period.between(cfg["start"], cfg["end"])]
    q4 = period.loc[period.report_period.dt.quarter.eq(4)]
    q3_keys = pd.MultiIndex.from_arrays([q4.ticker, q4.qid - 1], names=["ticker", "qid"])
    indexed = joined.set_index(["ticker", "qid"])
    q4_conversion = {}
    for field in ("i.OPERATE_INCOME", "i.PARENT_NETPROFIT", "i.OPERATE_PROFIT", "c.cfo_ytd_cny", "c.capex_ytd_cny"):
        current = pd.to_numeric(q4[field], errors="coerce").notna().to_numpy()
        prior = pd.to_numeric(indexed[field].reindex(q3_keys), errors="coerce").notna().to_numpy()
        source = field.split(".", 1)[0]
        available = pd.to_datetime(q4[f"{source}.available_from"], errors="coerce").notna().to_numpy()
        prior_available = pd.to_datetime(indexed[f"{source}.available_from"].reindex(q3_keys), errors="coerce").notna().to_numpy()
        q4_conversion[field] = {"q4_reports": int(len(q4)), "raw_pair_rows": int((current & prior).sum()),
                                "pit_pair_rows": int((current & prior & available & prior_available).sum())}
    segments = frames["business_segments"]
    relation_review = pd.read_parquet(root / "historical_relation_review.parquet")
    historical_passages = pd.read_parquet(root / "historical_business_passages.parquet")
    segment_audit = {"rows": len(segments), "mapped_stock_rows": int(segments.ticker.isin(mapping.ticker).sum()),
                     "mapped_stocks": int(segments.loc[segments.ticker.isin(mapping.ticker), "ticker"].nunique()),
                     "available_from_rows": int(segments.available_from.notna().sum()),
                     "revenue_share_rows": int(segments.revenue_share.notna().sum()),
                     "categories": segments.category.value_counts().to_dict(),
                     "mapping_rows": len(mapping), "mapping_stocks": int(mapping.ticker.nunique()),
                     "mapping_verified_pit_rows": int(mapping.point_in_time_verified.fillna(False).sum()),
                     "mapping_revenue_share_rows": int(mapping.revenue_share.notna().sum()),
                     "historical_relation_review_rows": len(relation_review),
                     "historical_relation_status": relation_review.relation_status.value_counts(dropna=False).to_dict(),
                     "historical_annual_passages": len(historical_passages),
                     "historical_annual_passages_with_text": int(historical_passages.passage.notna().sum())}
    report = {"period": [cfg["start"], cfg["end"]], "tables": inventory,
              "raw_cash_statement_cache": cash_raw, "raw_indicator_cache": indicator_raw,
              "feature_candidates": feature_audit,
              "quarterly_sequence_by_commodity_split": coverage, "commodity_coverage": by_commodity,
              "announcement_only_rows_by_report_year": announcement_only,
              "test_latest_core_report_period": test_latest_period,
              "q4_conversion": q4_conversion, "commodity_exposure": segment_audit,
              "pit_policy": "available_from is next A-share trading day after vendor UPDATE_DATE; announcement alone does not validate current cached value",
              "revision_status": "one normalized row per ticker/report_period; no original historical revision snapshots",
              "recommended_first_version": ["roe_reported_ytd", "roic_reported_ytd", "gross_margin_reported_ytd",
                                             "net_margin_ytd", "debt_ratio", "current_ratio", "cash_ratio"],
              "recommendation_status": "pilot_only_until_2024_2025_PIT_revisions_resolved"}
    json_path = out / "fundamental_feature_manifest.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str, allow_nan=False))
    lines = ["# Fundamental 数据可行性审计", "", f"范围：{cfg['start']} 至 {cfg['end']}；只读原始表和既有标签，未构建正式特征。",
             "Factor V2 的 12 项市场因子与本审计的盈利、成长、现金流、健康及经营特征分开；与 Fundamental V1 的重复项逐行注明。",
             "", "## 原始财务表", "", "| 表 | 行 | 股票 | 报告期 | 公告期 | 供应商更新期 | available_from 非空 | 字段数 | 重复键 | 来源 |",
             "|---|---:|---:|---|---|---|---:|---:|---:|---|"]
    for name, info in inventory.items():
        if not info.get("exists"):
            lines.append(f"| {name} | — | — | — | — | — | — | — | — | {info.get('note', '')} |")
            continue
        lines.append(f"| {name} | {info['rows']} | {info['stocks']} | {info['report_start']}—{info['report_end']} | {info['announcement_start']}—{info['announcement_end']} | {info['vendor_update_start']}—{info['vendor_update_end']} | {info['availability_rows']} | {len(info['fields'])} | {info['duplicate_keys']} | {info['source']} |")
    lines += ["", f"原始现金流缓存：{cash_raw['cache_files']} 份、{cash_raw['rows']} 行、{cash_raw['field_count']} 字段；标准化表仅保留 CFO 与资本支出等摘要字段。",
              "原始现金流的折旧摊销项目非空行数：" + "、".join(f"{k} {cash_raw['fields'].get(k, {}).get('nonmissing', 0)}" for k in ("FA_IR_DEPR", "OILGAS_BIOLOGY_DEPR", "IA_AMORTIZE", "LPE_AMORTIZE")) + "。缺报不能按零处理。",
              f"原始财务指标缓存：{indicator_raw['cache_files']} 份、{indicator_raw['rows']} 行，其中研究期 {indicator_raw['study_rows']} 行，{indicator_raw['field_count']} 字段；它比标准化财务指标表保留更多直接指标，但当前缓存的历史修订版本不能直接视为最初披露值。",
              "", "### 各报告年原始行数及截至 2025-12-31 的 PIT 可用行数", "",
              "| 表 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name in ("financial_indicator", "cash_flow_summary", "income_statement", "balance_sheet"):
        x = inventory[name]["available_by_report_year"]
        raw_rows = inventory[name]["rows_by_report_year"]
        lines.append("| " + name + "（PIT/原始） | " + " | ".join(f"{x[str(y)]}/{raw_rows[str(y)]}" for y in range(2020, 2026)) + " |")
    lines += ["", "下表只看公告日期，不代表当前缓存的财务数值在公告日已经可见；它用于量化补原始公告版本的潜在收益。", "",
              "| 表 | 2024 报告期行且研究期已公告 | 2025 报告期行且研究期已公告 |", "|---|---:|---:|"]
    for name in ("financial_indicator", "cash_flow_summary", "income_statement", "balance_sheet"):
        x = announcement_only[name]
        lines.append(f"| {name} | {x['2024']} | {x['2025']} |")
    lines += ["", "**重大时点限制：**利润表、财务指标和现金流的 2025 年报告均有原始行，但 `available_from` 有效行数为 0；这些缓存行的 `UPDATE_DATE` 在 2026 年。2024 年年报也均未在研究期末前通过该规则。不能把当前缓存值直接按原公告日回填到 2025 年。资产负债表 2025 年有部分可用记录，跨表特征仍受利润表/现金流阻塞。",
              "", "## 候选特征", "", "覆盖率分母为 2020—2025 的公司报告期行；字段联结和所需前期报告均非空记为原始覆盖，进一步要求各相关表 `available_from` 在研究期内记为 PIT 覆盖。比率的无效分母、季度差分的修订问题仍须在正式实现前处理。", "",
              "| 特征 | 组 | 公式 | 来源字段 | 原始覆盖 | PIT 覆盖 | 判断/重复 |", "|---|---|---|---|---:|---:|---|"]
    for name, item in feature_audit.items():
        src = ", ".join(item["fields"]) if item["fields"] else "缺少可靠字段"
        note = item["assessment"] + ("；" + item["limitation"] if item["limitation"] else "") + ("；重复 " + item["duplicate"] if item["duplicate"] != "none" else "")
        lines.append(f"| {name} | {item['group']} | {item['formula']} | {src} | {item['raw_coverage']:.1%} | {item['pit_coverage']:.1%} | {note} |")
    lines += ["", "### 原始财务指标缓存中的直接候选列", "", "以下是缓存的数值覆盖，不代表已核实指标口径或历史最初版本。分母为研究期原始财务指标行。", "",
              "| 特征 | 原始列 | 研究期数值覆盖 | 截至2025末更新且有数值 | 使用限制 |", "|---|---|---:|---:|---|"]
    for name, field in RAW_INDICATOR_ALTERNATIVES.items():
        item = feature_audit[name]["raw_indicator_alternative"]
        lines.append(f"| {name} | `{field}` | {item['study_numeric_rows']}/{item['study_rows']} | {item['updated_by_end_2025_numeric_rows']} | 单位、供应商修订及公告原版未核实 |")
    lines += ["", "## 四个已披露季度序列", "", "按每个既有标签预测日期检查四张财务表同时 `available_from <= trade_date` 的报告，再按报告期核验连续四季。历史窗口可以跨越 Train/Validation/Test，但不得晚于预测日。下表是原始序列可见性，不是正式 `[4,D_f]` Tensor。", "",
              "| 商品 | 分割 | 标签锚点 | ≥1季 | ≥2季 | ≥4季 | 连续4季 | 连续4季比例 | 最新财报超365天 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for item in coverage:
        lines.append(f"| {item['commodity']} | {item['split']} | {item['label_rows']} | {item['with_one_quarter']} | {item['with_two_quarters']} | {item['with_four_quarters']} | {item['with_four_consecutive']} | {item['four_consecutive_rate']:.1%} | {item['latest_report_over_365_days']} |")
    lines += ["", "缺失季度未来可用 mask 表示；不得用当前最新报告填补历史。四季可见不代表所有特征非空，尤其不代表供应商缓存值是该日期的历史原版。",
              "2025 Test 标签锚点所能看到的最新四表共同报告期分布：" + "、".join(f"{k}：{v}" for k, v in test_latest_period.items()) + "。这说明‘有四季’也可能是严重过时的四季。",
              "", "### Q4 单季度转换", "", "Q1 直接取累计值；Q2/Q3/Q4 用当季累计减同年上一季度累计。Q4 必须同时有年报与 Q3，且两份报告在预测日都已可用。", "",
              "| 累计字段 | Q4 原始配对/总数 | 研究期内 PIT 配对 |", "|---|---:|---:|"]
    for key, item in q4_conversion.items():
        lines.append(f"| {key} | {item['raw_pair_rows']}/{item['q4_reports']} | {item['pit_pair_rows']} |")
    lines += ["", "标准化表按 `ticker,report_period` 只有一行，没有历史修订快照。`UPDATE_DATE` 多次晚于 `NOTICE_DATE`，因此无法区分当年首次披露值与后来重述值。年报 Q4 差分若两期采用不同修订口径还需再核对。",
              "", "## 各商品股票覆盖", "", "| 商品 | 映射股票 | 有利润表 | 任意年份 PIT 利润表 | 2025 年 PIT 利润表 | 标签锚点 | 连续4季锚点 | PIT 已核映射 | 商品收入占比非空 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in by_commodity:
        lines.append(f"| {x['commodity']} | {x['mapped_stocks']} | {x['stocks_with_income_rows']} | {x['stocks_with_pit_income_rows']} | {x['stocks_with_pit_2025_income_rows']} | {x['label_rows']} | {x['four_consecutive_label_rows']} | {x['mapping_pit_verified']} | {x['commodity_revenue_share_rows']} |")
    lines += ["", "## 商品经营暴露", "", f"`business_segments` 有 {segment_audit['rows']} 行，其中映射股票 {segment_audit['mapped_stock_rows']} 行、{segment_audit['mapped_stocks']} 只；{segment_audit['revenue_share_rows']} 行有一般分部收入占比，但 `available_from` 非空 **{segment_audit['available_from_rows']}** 行。",
              f"映射表 {segment_audit['mapping_rows']} 条、{segment_audit['mapping_stocks']} 只股票；PIT 已核实关联 {segment_audit['mapping_verified_pit_rows']} 条，商品收入占比非空 {segment_audit['mapping_revenue_share_rows']} 条。产业链位置有标记，但由 2024 业务证据向历史回填，不能作逐年商品收入权重。",
              f"历史年报业务段落 {segment_audit['historical_annual_passages']} 行，其中正文非空 {segment_audit['historical_annual_passages_with_text']} 行；逐年关系审阅队列 {segment_audit['historical_relation_review_rows']} 行。这些文本可作主营业务证据，不能直接转成统一口径的商品收入、成本或产销量。",
              "分部名称常把多种商品与开采/冶炼/销售合并，不能把行业、分部总收入或公司总存货当作某一种商品的收入、成本、产销量或库存。相关项在特征矩阵标记不可构造。",
              "", "## 第一版建议", "", "可先做受限试验：ROE、ROIC、毛利率的**已披露累计口径**，以及净利率、负债率、流动比率、现金比率。四季序列保留缺失 mask；季频现金流和增长指标需先确认单季度差分与修订。",
              "**正式 2020—2025 四季 Fundamental 输入仍未就绪**：当前 2025 利润表/现金流缓存按供应商更新时间不可在 2025 年使用；需获取原始公告版本或历史快照，再做严格 PIT。商品经营暴露暂不加入数值特征。",
              "", "## 完整字段清单", "", "字段类型、各字段非空数和缺失率在 JSON `tables.*.fields`；以下列出表内全部字段名。", ""]
    for name, info in inventory.items():
        if info.get("exists"):
            lines += [f"### {name}", "", ", ".join(f"`{field['name']}`" for field in info["fields"]), ""]
    lines += ["### raw_cash_statement_cache", "", ", ".join(f"`{field}`" for field in cash_raw["fields"]), ""]
    lines += ["### raw_indicator_cache", "", ", ".join(f"`{field}`" for field in indicator_raw["fields"]), ""]
    (out / "fundamental_data_availability.md").write_text("\n".join(lines))
    return {"tables": len(inventory), "candidates": len(feature_audit), "label_rows_audited": len(sequences),
            "reports": [str(out / "fundamental_data_availability.md"), str(json_path)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/commodity.yaml")
    args = parser.parse_args()
    print(json.dumps(run(args.config), ensure_ascii=False))
