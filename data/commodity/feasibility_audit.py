"""Read-only Stage 1.5 audit of commodity model input feasibility.

The older 24-stock pilot is inventoried as an existing source, never substituted
for the independently selected commodity producer pool.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from data.pipeline.factors import FACTORS, TIMESERIES
from data.pipeline.industry_features import INDUSTRY
from data.pipeline.market_features import MARKET


DATE_FIELDS = ("trade_date", "report_period", "report_date", "announcement_date", "evidence_available_date", "valid_from")
KEYS = {
    "stock_daily_bar": ["ticker", "trade_date"],
    "stock_daily_valuation": ["ticker", "trade_date"],
    "stock_market_cap": ["ticker", "trade_date"],
    "financial_statements": ["ticker", "report_period", "available_from"],
    "financial_cash_amount": ["ticker", "report_period", "available_from"],
    "business_segments": ["ticker", "report_date", "category", "segment_name"],
    "commodity_stock_mapping": ["ticker", "commodity", "valid_from"],
    "stock_pool": ["ticker"],
    "commodity_universe": ["commodity"],
    "trading_calendar": ["trade_date"],
}


def jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (pd.Series,)):
        return value.to_dict()
    raise TypeError(f"Cannot serialize {type(value)}")


def inventory(paths):
    rows = []
    for group, root in paths.items():
        for path in sorted(root.glob("*.parquet")):
            frame = pd.read_parquet(path)
            date_col = next((col for col in DATE_FIELDS if col in frame), None)
            date = pd.to_datetime(frame[date_col], errors="coerce") if date_col else None
            ticker_col = next((col for col in ("ticker", "ts_code") if col in frame), None)
            keys = [col for col in KEYS.get(path.stem, []) if col in frame]
            numeric = frame.select_dtypes(include="number")
            rows.append({
                "group": group, "table": path.stem, "path": str(path),
                "rows": len(frame), "columns": {col: str(dtype) for col, dtype in frame.dtypes.items()},
                "date_field": date_col, "first_date": str(date.min().date()) if date is not None and date.notna().any() else None,
                "last_date": str(date.max().date()) if date is not None and date.notna().any() else None,
                "stocks": int(frame[ticker_col].nunique()) if ticker_col else None,
                "commodities": int(frame.commodity.nunique()) if "commodity" in frame else None,
                "key": keys, "duplicate_keys": int(frame.duplicated(keys).sum()) if keys else None,
                "nulls": {col: int(n) for col, n in frame.isna().sum().items()},
                "nonfinite_numeric": {col: int((~np.isfinite(pd.to_numeric(numeric[col], errors="coerce").dropna().to_numpy(dtype=float))).sum()) for col in numeric},
                "frequency": "daily" if date_col == "trade_date" else "quarterly" if date_col in ("report_period", "report_date") else "event_or_snapshot",
                "source_columns": {col: sorted(frame[col].dropna().astype(str).unique().tolist())[:10] for col in ("source", "endpoint") if col in frame},
                "available_from_nonnull": int(frame.available_from.notna().sum()) if "available_from" in frame else None,
            })
    return rows


def price_audit(root, universe, calendar, settings):
    start, end = pd.Timestamp(settings["start"]), pd.Timestamp(settings["end"])
    market = calendar.loc[calendar.is_open, "trade_date"]
    market = pd.DatetimeIndex(pd.to_datetime(market)).sort_values()
    market = market[(market >= start) & (market <= end)]
    rows = []
    for item in universe.itertuples(index=False):
        path = root / "prices" / f"{item.commodity}.parquet"
        if not path.exists():
            rows.append({"commodity": item.commodity, "status": "no_price_file", "rows": 0,
                         "first": None, "last": None, "window_coverage": {},
                         "source": item.source, "code": item.code, "currency": item.currency,
                         "unit": item.unit, "roll": item.roll})
            continue
        frame = pd.read_parquet(path).copy()
        frame["trade_date"] = pd.to_datetime(frame.trade_date)
        frame["available_from"] = pd.to_datetime(frame.available_from)
        frame = frame.sort_values("trade_date")
        price = pd.to_numeric(frame.raw_price, errors="coerce")
        valid = price.gt(0) & np.isfinite(price)
        actual = frame.loc[frame.trade_date.between(start, end)]
        observed = frame.loc[valid & frame.available_from.notna() & frame.available_from.le(frame.trade_date)]
        own = observed.loc[observed.trade_date.between(start, end)]
        coverage = {}
        for window in settings["commodity_windows"]:
            own_count = max(0, len(observed) - window + 1)
            own_count = int(observed.iloc[window - 1:].trade_date.between(start, end).sum()) if own_count else 0
            if len(observed) >= window:
                eligible = observed.iloc[window - 1:][["trade_date", "available_from"]].copy()
                eligible["known_date"] = eligible[["trade_date", "available_from"]].max(axis=1)
                eligible = eligible.sort_values("known_date")
                aligned = pd.merge_asof(pd.DataFrame({"market_date": market}), eligible,
                                        left_on="market_date", right_on="known_date", direction="backward")
                staleness = (aligned.market_date - aligned.trade_date).dt.days
                market_count = int(staleness.between(0, settings["max_price_staleness_calendar_days"]).sum())
            else:
                market_count = 0
            coverage[str(window)] = {"commodity_observation_end_dates": own_count,
                                      "a_share_prediction_dates": market_count,
                                      "a_share_prediction_rate": market_count / len(market) if len(market) else None}
        returns = price.div(price.shift()) - 1
        rows.append({
            "commodity": item.commodity, "status": "observed", "rows": len(actual),
            "first": str(actual.trade_date.min().date()) if len(actual) else None,
            "last": str(actual.trade_date.max().date()) if len(actual) else None,
            "duplicate_dates": int(frame.trade_date.duplicated().sum()),
            "missing_prices": int(price.isna().sum()), "nonpositive_prices": int(price.le(0).sum()),
            "large_abs_daily_return_over_20pct": int(returns.abs().gt(.2).sum()),
            "available_before_or_on_trade_date": int((frame.available_from.le(frame.trade_date)).sum()),
            "raw_fields": list(frame.columns), "window_coverage": coverage,
            "source": item.source, "code": item.code, "currency": item.currency,
            "unit": item.unit, "roll": item.roll,
        })
    return rows, market


def raw_futures_audit(root, universe, start, end):
    base = root / "raw" / "akshare"
    codes = {str(item.code): item.commodity for item in universe.itertuples(index=False)}
    results = []
    for path in sorted(base.glob("*/commodity_daily/*.parquet")):
        meta = pq.read_metadata(path).metadata or {}
        source = json.loads(meta[b"source"]) if b"source" in meta else {}
        code = source.get("params", {}).get("symbol")
        if code not in codes:
            continue
        frame = pd.read_parquet(path)
        date = pd.to_datetime(frame["日期"])
        mask = date.between(pd.Timestamp(start), pd.Timestamp(end))
        current = frame.loc[mask].copy()
        standardized = pd.read_parquet(root / "prices" / f"{codes[code]}.parquet")
        standardized["trade_date"] = pd.to_datetime(standardized.trade_date)
        standardized = standardized.loc[standardized.trade_date.between(pd.Timestamp(start), pd.Timestamp(end))]
        compare = pd.DataFrame({"trade_date": date.loc[mask], "raw_close": pd.to_numeric(current["收盘价"], errors="coerce")})
        joined = compare.merge(standardized[["trade_date", "raw_price"]], on="trade_date", how="outer", indicator=True)
        mismatch = joined.loc[joined._merge.eq("both") & (joined.raw_close - joined.raw_price).abs().gt(1e-8)]
        results.append({"commodity": codes[code], "code": code, "path": str(path),
                        "source_params": source.get("params"), "raw_fields": list(frame.columns),
                        "rows_in_research_period": len(current), "first": str(date.loc[mask].min().date()),
                        "last": str(date.loc[mask].max().date()), "duplicate_dates": int(date.duplicated().sum()),
                        "missing": {col: int(current[col].isna().sum()) for col in current},
                        "nonpositive": {col: int(pd.to_numeric(current[col], errors="coerce").le(0).sum())
                                        for col in ("收盘价", "成交量", "持仓量")},
                        "standardized_close_mismatches": len(mismatch),
                        "standardized_missing_or_extra_dates": int(joined._merge.ne("both").sum())})
    return results


def mapping_audit(root, pool, universe):
    mapping = pd.read_parquet(root / "commodity_stock_mapping.parquet")
    producer = set(pool.ticker)
    rows = []
    for commodity in universe.commodity:
        group = mapping.loc[mapping.commodity.eq(commodity)]
        rows.append({"commodity": commodity, "candidate_stocks": int(group.ticker.nunique()),
                     "candidate_stocks_in_2024_producer_pool": len(set(group.ticker) & producer),
                     "commodity_confirmed_stocks": int(group.loc[group.business_confirmed, "ticker"].nunique()),
                     "commodity_confirmed_producer_stocks": len(set(group.loc[group.business_confirmed, "ticker"]) & producer),
                     "positions": group.chain_position.value_counts(dropna=False).to_dict(),
                     "relation_types": group.relation_type.value_counts(dropna=False).to_dict(),
                     "first_valid_from": str(group.valid_from.min()) if len(group) else None,
                     "last_valid_to": str(group.valid_to.max()) if len(group) else None,
                     "multi_commodity_candidate_stocks": int(group.loc[group.ticker.isin(
                         mapping.groupby("ticker").commodity.nunique().loc[lambda x: x.gt(1)].index), "ticker"].nunique())})
    return rows


def candidate_anchor_counts(root, pool, market, universe):
    links = pd.read_parquet(root / "commodity_stock_mapping.parquet")
    result = {}
    for commodity in universe.commodity:
        related = links.loc[links.commodity.eq(commodity)]
        rows = 0
        for stock in pool.itertuples(index=False):
            intervals = related.loc[related.ticker.eq(stock.ticker)]
            if intervals.empty:
                continue
            pool_start, pool_end = pd.Timestamp(stock.valid_from), pd.Timestamp(stock.valid_to)
            dates = market[(market >= pool_start) & (market < pool_end)]
            eligible = np.zeros(len(dates), dtype=bool)
            for interval in intervals.itertuples(index=False):
                eligible |= (dates >= pd.Timestamp(interval.valid_from)) & (dates < pd.Timestamp(interval.valid_to))
            rows += int(eligible.sum())
        result[commodity] = rows
    return result


def feature_matrix(pilot, pool):
    specs = [
        ("commodity_price", "direct", "commodity/prices:raw_price"),
        ("commodity_returns_1_5_20_60_120", "calculable_with_roll_caveat", "raw_price"),
        ("commodity_volatility_ma_drawdown", "calculable_with_roll_caveat", "raw_price"),
        ("commodity_volume_open_interest", "raw_futures_cache_only", "AKShare raw:成交量,持仓量; EIA spot lacks both; contract units and roll effects unverified"),
        ("futures_term_structure", "missing_raw_field", "individual_contract_prices,expiry"),
        ("stock_ohlcv_turnover", "direct_pilot_only", "stock_daily_bar:open,high,low,close,volume_shares,amount_cny,turnover"),
        ("adjusted_stock_price_60d", "provisional_pilot_only", "stock_daily_bar:close,preclose; verified adjustment factor absent"),
        ("roe", "direct_pilot_only_pit_vendor", "financial_statements:roe; financial_profit:roeAvg has no available_from"),
        ("roa", "not_direct; proxy_requires_definition_check", "financial_dupont:dupontNitogr,dupontAssetTurn; direct net income/assets absent"),
        ("gross_margin", "direct_pilot_only_pit_vendor", "financial_statements:gross_margin; financial_profit:gpMargin lacks available_from"),
        ("net_margin", "direct_pilot_without_verified_vintage", "financial_profit:npMargin"),
        ("revenue_yoy", "calculable_pilot_only_pit_vendor", "financial_statements:revenue_ytd_cny, comparable prior-year YTD"),
        ("net_income_yoy", "calculable_pilot_only_pit_vendor", "financial_statements:net_income_parent_ytd_cny, comparable prior-year YTD"),
        ("debt_ratio_current_ratio", "direct_pilot_without_verified_vintage", "financial_balance:liabilityToAsset,currentRatio"),
        ("operating_cash_flow", "direct_pilot_only_pit_vendor", "financial_cash_amount:cfo_ytd_cny"),
        ("free_cash_flow", "missing_raw_field", "capital_expenditure (CFO alone is insufficient)"),
        ("inventory_asset_turnover", "direct_pilot_without_verified_vintage", "financial_operation:INVTurnRatio,AssetTurnRatio"),
        ("operating_cost", "missing_raw_field", "operating_cost_cny"),
        ("cost_to_revenue", "proxy_only", "1-gross_margin if same scope and period; actual costs absent"),
        ("commodity_revenue_share", "unverified_timing", "business_segments:revenue_share; available_from all null"),
        ("commodity_output_sales_unit_cost", "missing_structured_field", "commodity_output,commodity_sales,unit_cost"),
        ("traditional_factors", "pilot_only", "data/processed/features.parquet:24 pilot stocks"),
    ]
    return [{"feature": name, "source_feasibility": status, "required_or_existing_fields": source,
             "commodity_pool_coverage": ("price_only" if name in ("commodity_price", "commodity_returns_1_5_20_60_120", "commodity_volatility_ma_drawdown")
                                         else "raw_futures_only" if name == "commodity_volume_open_interest" else "none")}
            for name, status, source in specs]


def run(config_path):
    audit_cfg = yaml.safe_load(Path(config_path).read_text())
    commodity_cfg = yaml.safe_load(Path(audit_cfg["commodity_config"]).read_text())
    root = Path(commodity_cfg["data_dir"])
    pilot = Path(audit_cfg["pilot_data_dir"])
    processed = Path(audit_cfg["pilot_processed_dir"])
    output = Path(audit_cfg["output_dir"])
    pool = pd.read_parquet(root / "stock_pool.parquet")
    audit = pd.read_parquet(root / "extraction_audit_2024.parquet")
    universe = pd.read_parquet(root / "commodity_universe.parquet")
    calendar = pd.read_parquet(pilot / "trading_calendar.parquet")
    bars = pd.read_parquet(pilot / "stock_daily_bar.parquet")
    statements = pd.read_parquet(pilot / "financial_statements.parquet")
    segments = pd.read_parquet(root / "business_segments.parquet")
    prior_features = pd.read_parquet(processed / "features.parquet")
    if set(pool.ticker) != set(audit.ticker):
        raise ValueError("2024 extraction audit differs from selected stock pool")
    paths = {"commodity": root, "commodity_prices": root / "prices", "prior_pilot": pilot,
             "prior_processed": processed}
    tables = inventory(paths)
    prices, market = price_audit(root, universe, calendar, {**commodity_cfg, **audit_cfg})
    raw_futures = raw_futures_audit(root, universe, commodity_cfg["start"], commodity_cfg["end"])
    mapping = mapping_audit(root, pool, universe)
    mapping_frame = pd.read_parquet(root / "commodity_stock_mapping.parquet")
    candidate_anchors = candidate_anchor_counts(root, pool, market, universe)
    overlap_bars = set(pool.ticker) & set(bars.ticker)
    overlap_finance = set(pool.ticker) & set(statements.ticker)
    confirmed_producers = sum(item["commodity_confirmed_producer_stocks"] for item in mapping)
    if overlap_bars or overlap_finance or confirmed_producers:
        raise RuntimeError("Prerequisites changed: recompute joint sample grid rather than reuse the zero-sample shortcut")
    pool_dates = pd.to_datetime(pool.valid_from)
    possible_anchors = {str(y): int(sum((pool_dates <= pd.Timestamp(f"{y}-12-31")) &
                                  (pd.to_datetime(pool.valid_to) > pd.Timestamp(f"{y}-01-01"))))
                        for y in range(2020, 2026)}
    # No commodity-stock relation has been confirmed, and none of the 66
    # producer tickers occurs in the available stock bars or statements.
    strict_samples = []
    for item in universe.commodity:
        for cw in audit_cfg["commodity_windows"]:
            for sw in audit_cfg["stock_windows"]:
                for fq in audit_cfg["financial_quarters"]:
                    strict_samples.append({"commodity": item, "commodity_window": cw,
                                           "stock_window": sw, "disclosed_quarters": fq,
                                           "valid_stocks": 0, "prediction_dates": 0,
                                           "samples": 0, "joint_retention_rate": 0.0,
                                           "candidate_stock_date_anchors": candidate_anchors[item],
                                           "annual_samples": {str(y): 0 for y in range(2020, 2026)},
                                           "train": 0, "validation": 0, "test": 0,
                                           "top1_date_rate": None, "top3_date_rate": None,
                                           "top5_date_rate": None})
    end = pd.Timestamp(commodity_cfg["end"])
    tail_dates = market[-audit_cfg["label_horizon_sessions"]:] if len(market) >= audit_cfg["label_horizon_sessions"] else market
    potential_tail = sum(int((pd.to_datetime(pool.valid_from) <= date).sum()) for date in tail_dates)
    split_tails = {}
    for split, (split_start, split_end) in audit_cfg["splits"].items():
        split_dates = market[(market >= pd.Timestamp(split_start)) & (market <= pd.Timestamp(split_end))]
        tail = split_dates[-audit_cfg["label_horizon_sessions"]:]
        split_tails[split] = {"market_dates_without_within_split_target": len(tail),
                              "potential_pool_anchor_rows": int(sum(
                                  ((pd.to_datetime(pool.valid_from) <= date) &
                                   (pd.to_datetime(pool.valid_to) > date)).sum() for date in tail))}
    result = {
        "audit_scope": "Stage 1.5 read-only; no formal features, labels or dataset written",
        "research_dates": [commodity_cfg["start"], commodity_cfg["end"]],
        "assumptions": {"price_staleness_calendar_days": audit_cfg["max_price_staleness_calendar_days"],
                        "target_horizon_market_sessions": audit_cfg["label_horizon_sessions"],
                        "strict_pool": "2024 report confirmed extraction, visible from 2025 disclosure date",
                        "commodity_relation": "business_confirmed=true required for per-commodity training"},
        "table_inventory": tables, "price_coverage": prices, "raw_futures_cache": raw_futures, "mapping": mapping,
        "mapping_summary": {"rows": len(mapping_frame), "unique_stocks": int(mapping_frame.ticker.nunique()),
                            "stocks_with_multiple_candidate_commodities": int(mapping_frame.groupby("ticker").commodity.nunique().gt(1).sum()),
                            "business_confirmed_rows": int(mapping_frame.business_confirmed.sum()),
                            "business_confirmed_producer_rows": int(mapping_frame.loc[mapping_frame.ticker.isin(pool.ticker) & mapping_frame.business_confirmed].shape[0]),
                            "positions": mapping_frame.chain_position.value_counts(dropna=False).to_dict(),
                            "relation_types": mapping_frame.relation_type.value_counts(dropna=False).to_dict()},
        "candidate_anchor_rows_by_commodity": candidate_anchors,
        "feature_matrix": feature_matrix(pilot, pool),
        "prior_feature_list": {"stock_timeseries": [f"ts__{name}" for name in TIMESERIES],
                               "stock_factors": list(FACTORS), "industry": list(INDUSTRY),
                               "market": list(MARKET)},
        "feature_overlap_with_fundamentals": ["roe", "gross_margin", "revenue_yoy", "net_income_yoy",
                                             "cfo_to_net_income"],
        "feature_overlap_with_timeseries": ["pe_ttm", "pb"],
        "prior_pilot_stock_bar_quality": {
            "rows": len(bars), "duplicate_ticker_trade_date": int(bars.duplicated(["ticker", "trade_date"]).sum()),
            "missing_close": int(bars.close.isna().sum()),
            "nonpositive_close": int(pd.to_numeric(bars.close, errors="coerce").le(0).sum()),
            "negative_volume": int(pd.to_numeric(bars.volume_shares, errors="coerce").lt(0).sum()),
            "suspended_rows": int(bars.trade_status.eq(0).sum()),
            "producer_pool_rows": int(bars.ticker.isin(pool.ticker).sum()),
            "fields": list(bars.columns),
        },
        "prior_feature_observations": {col: {"non_null_rows": int(prior_features[col].notna().sum()),
                                              "non_null_stocks": int(prior_features.loc[prior_features[col].notna(), "ts_code"].nunique()),
                                              "producer_pool_stocks": 0}
                                       for col in prior_features if col not in ("ts_code", "trade_date", "industry_code")},
        "financial_time_basis": {
            "pilot_financial_statements_period_basis": statements.period_basis.value_counts(dropna=False).to_dict(),
            "pilot_financial_statements_announcement_nonnull": int(statements.announcement_date.notna().sum()),
            "pilot_financial_statements_available_from_nonnull": int(statements.available_from.notna().sum()),
            "pilot_financial_statements_available_not_after_announcement": int((
                pd.to_datetime(statements.available_from).notna() &
                pd.to_datetime(statements.available_from).le(pd.to_datetime(statements.announcement_date))).sum()),
            "pilot_financial_statements_announcement_before_report_period": int((
                pd.to_datetime(statements.announcement_date).lt(pd.to_datetime(statements.report_period))).sum()),
            "pilot_financial_statements_pit_rows_in_producer_pool": 0,
            "pilot_baostock_profit_available_from_nonnull": next(x["available_from_nonnull"] for x in tables if x["table"] == "financial_profit"),
        },
        "source_acquisition_status": json.loads((root / "source_status.json").read_text()),
        "stock_and_finance": {"producer_pool_stocks": len(pool), "pilot_bar_stocks": int(bars.ticker.nunique()),
                              "pilot_financial_stocks": int(statements.ticker.nunique()),
                              "pool_bar_overlap": len(overlap_bars), "pool_financial_overlap": len(overlap_finance),
                              "pool_bar_tickers": sorted(overlap_bars), "pool_financial_tickers": sorted(overlap_finance),
                              "pool_by_year_asof_2024_report": possible_anchors,
                              "stock_window_valid": {str(w): {"stocks": 0, "anchors": 0} for w in audit_cfg["stock_windows"]},
                              "disclosed_quarter_window_valid": {str(q): {"stocks": 0, "anchors": 0,
                                  "retention_rate": 0.0} for q in audit_cfg["financial_quarters"]},
                              "business_segment_pool_stocks": int(segments.loc[segments.ticker.isin(pool.ticker), "ticker"].nunique()),
                              "business_segment_pool_rows": int(segments.ticker.isin(pool.ticker).sum()),
                              "business_segment_available_from_nonnull": int(segments.available_from.notna().sum())},
        "label_quality": {"formal_labels_generated": False, "commodity_pool_valid_labels": 0,
                          "reason": "No stock daily bars for any of the 66 producers; no verified adjustment factor",
                          "valid_date_range_by_stock": {}, "return_distribution": None,
                          "tail_prediction_dates_without_60_market_sessions": len(tail_dates),
                          "potential_pool_anchor_rows_at_tail": int(potential_tail),
                          "split_boundary_tails": split_tails,
                          "split_counts": {split: 0 for split in audit_cfg["splits"]}},
        "joint_sample_grid": strict_samples,
        "per_commodity_joint_summary": [{"commodity": item, "candidate_stock_date_anchors": candidate_anchors[item],
                                         "valid_stocks": 0, "prediction_dates": 0, "samples": 0,
                                         "annual_samples": {str(y): 0 for y in range(2020, 2026)},
                                         "stock_count_per_date_distribution": None,
                                         "top1_date_rate": None, "top3_date_rate": None,
                                         "top5_date_rate": None, "joint_retention_rate": 0.0 if candidate_anchors[item] else None}
                                        for item in universe.commodity],
        "joint_blockers": ["No stock bars for any producer ticker", "No quarterly financial statements for any producer ticker",
                           "No per-commodity business_confirmed mapping within the 66-stock producer pool",
                           "2024 report evidence cannot establish 2020-2024 pool eligibility",
                           "No verified stock adjustment factor or corporate action validation"],
        "leakage_risks": ["2024 年报到 2025 年披露后才可用，不能倒填至 2020—2024 年",
                          "business_segments.available_from 全空，报告期不是公开可用日",
                          "申万历史行业计入日期不等于当时公开日期",
                          "旧试点已处理因子来自另一组 24 家股票，缩放参数也不能沿用",
                          "期货主力连续合约换月可能造成虚假的价格收益",
                          "EIA 美国现货的实际发布时间尚未核验，trade_date 不能直接视为可用时点",
                          "SC0 与 Brent 是同一原油商品的不同市场基准，不能直接当作两种独立商品模型",
                          "Henry Hub 是美国天然气基准，AL0 是原铝价格；与境内煤层气及铝土矿企业的经济口径需再核对",
                          "焦煤 JM0 不得替代未取得的动力煤日价"],
        "recommended_next_inputs": ["补齐 66 家的日线 OHLCV、交易状态及已核验复权因子，并取少量 2019 年预热数据",
                                    "补齐 66 家有公告日和版本可用日的季度财报，区分 YTD 与单季度",
                                    "根据带日期的公告逐商品确认主营业务关联与有效区间",
                                    "若要计算期货期限结构或可靠换月收益，补逐合约价格、到期日和换月日历"],
        "recommended_model_window": None,
        "window_reason": "No joint training samples; price-only window coverage cannot validate a model input window",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=jsonable), encoding="utf-8")
    md = ["# Commodity Stage 1.5 数据可行性审计", "", "本报告直接读取本地 Parquet；未生成正式特征、标签或训练样本。", "",
          "## 结论", "", f"2024 年报核实开采企业 {len(pool)} 家；旧试点日线 {bars.ticker.nunique()} 家，交集 {len(overlap_bars)} 家；旧试点季报 {statements.ticker.nunique()} 家，交集 {len(overlap_finance)} 家。按已确认逐商品映射和现有输入，所有商品的联合有效样本均为 **0**。", "",
          "## 1. 原始表、字段与关联键", "", "共盘点 45 张实际 Parquet 表。以下为关键表；完整字段、类型、空值、重复键与日期范围见 `audit.json` 的 `table_inventory`。", "",
          "| 文件 | 行数 | 股票数 | 日期范围 | 关联键 |", "|---|---:|---:|---|---|"]
    for table in tables:
        if table["table"] in {"stock_pool", "stock_universe", "commodity_stock_mapping", "business_segments",
                              "stock_daily_bar", "stock_daily_valuation", "financial_statements", "financial_cash_amount",
                              "trading_calendar", "features"}:
            md.append(f"| {table['path']} | {table['rows']} | {table['stocks'] if table['stocks'] is not None else '—'} | {table['first_date'] or '—'} 至 {table['last_date'] or '—'} | {','.join(table['key']) or '见字段清单'} |")
    md += ["", "## 2. 候选特征矩阵", "", "39 个旧输入位置的准确名称及每列实际非空数量见 `audit.json` 的 `prior_feature_list`、`prior_feature_observations`。", "",
           "## 3. 商品价格覆盖与关联", "",
          "| 商品 | 价格行数（2020—2025） | 起止 | 候选企业 | 已确认生产企业 | 20/60/120/240日 A 股预测日覆盖 |", "|---|---:|---|---:|---:|---|"]
    links = {x["commodity"]: x for x in mapping}
    for row in prices:
        m = links[row["commodity"]]
        counts = "/".join(str(row["window_coverage"].get(str(w), {}).get("a_share_prediction_dates", 0)) for w in audit_cfg["commodity_windows"])
        md.append(f"| {row['commodity']} | {row['rows']} | {row['first'] or '—'} 至 {row['last'] or '—'} | {m['candidate_stocks']} | {m['commodity_confirmed_producer_stocks']} | {counts} |")
    md += ["", f"候选映射共 {len(mapping_frame)} 行、{mapping_frame.ticker.nunique()} 只股票，其中 {mapping_frame.groupby('ticker').commodity.nunique().gt(1).sum()} 只关联多种候选商品；已核实的唯一逐商品记录属于加工企业，66 家开采企业内的已确认逐商品映射为 0。候选映射的产业链位置仍为 `unverified`，不能用行业候选代替主营商品确认。", ""]
    md += ["| 商品 | 缺价 | 重复日 | 非正价 | 单日绝对变动>20% |", "|---|---:|---:|---:|---:|"]
    for row in prices:
        md.append(f"| {row['commodity']} | {row.get('missing_prices', '—')} | {row.get('duplicate_dates', '—')} | {row.get('nonpositive_prices', '—')} | {row.get('large_abs_daily_return_over_20pct', '—')} |")
    md += ["", "价格窗口以已实际取得的正价格观测数计，按当日已可用的最近报价对齐 A 股交易日；超过配置的 7 个自然日则视为过期。主力连续合约的窗口仅说明数据量，不保证换月收益可靠。7 条国内期货是人民币主力连续价；Brent 与 Henry Hub 为美元现货，不能直接拼接。9 张标准价格表只有 raw_price；但 7 份 AKShare 原始期货缓存另有开高低、成交量、持仓量、动态结算价，可在核对单位与换月口径后使用。EIA 两份现货无量仓字段。所有文件均无逐合约期限结构。价格波动超过 20% 的记录仅作检查标记，不自动判为错误。", "",
           "## 4. 公司基本面及公告时点", "", f"旧试点 `financial_statements` 共 {len(statements)} 行，{statements.available_from.notna().sum()} 行有可用日，period_basis 全为 YTD；66 家股票交集为 0。BaoStock 季频指标有真实公告日字段，但本地 `available_from` 全空，不能直接用于严格 PIT。主营构成覆盖 66 家、{segments.ticker.isin(pool.ticker).sum()} 行，但 `available_from` 全空，不能作为逐日已知的收入占比；产销量和单位成本未结构化落盘。", "",
           "## 5. 股票行情、旧因子和历史窗口", "", f"旧实验股票日线和 39 维因子只覆盖另一组 24 家，66 家股票没有一条。旧日线有 {bars.trade_status.eq(0).sum()} 条停牌记录，应按统一日历保留缺口而不能将下一次成交记录当作下一市场交易日。旧因子中的 ROE、毛利率、营收同比、净利润同比、现金流比率与拟议基本面输入重复；PE、PB 在旧时序和因子中也重复。", "",
           "## 6. 60 个统一市场交易日标签", "", "目标定义为 `adjusted_price[t+60] / adjusted_price[t] - 1`，其中 `t+60` 必须在统一 A 股开市日历上定位。当前 66 家无日线，无法核验复权因子、停牌区间、退市终点或计算真实收益分布；旧试点的 `close/preclose` 链只能作为待核对的复权代理。", "",
           "| 检查 | 结果 |", "|---|---:|",
           f"| 20/60/120 个交易日股票窗口有效样本 | 0 / 0 / 0 |",
           f"| 最近 1/2/4/8 个已披露季度有效样本 | 0 / 0 / 0 / 0 |",
           f"| 60 日绝对收益候选标签 | 0 |",
           f"| 数据集末尾缺未来 60 个市场交易日 | {len(tail_dates)} 个预测日期；当前池最多 {potential_tail} 个潜在股票日期 |",
           "| Train 2020—2022 / Validation 2023 / Test 2024—2025 联合样本 | 0 / 0 / 0 |", "",
           "66 家公司的日线和财报均未落盘，无法计算真实标签分布或 Top-1/3/5 日期比例；这些比例在机器报告中为 null，表示当前无可预测日期。若标签不得跨 Train、Validation、Test 边界，每段最后 60 个市场交易日都无法成为该段训练锚点；各段尾部的潜在股票日期数见 `split_boundary_tails`。2024 年报信息从 2025 年披露日才可用，训练期和验证期不能倒填。", "",
           "## 7. 联合样本和窗口组合", "", "机器报告 `joint_sample_grid` 包含每种商品 × 4 个商品窗口 × 3 个股票窗口 × 4 个季报窗口的全部组合。所有组合均为 0；候选股票日期分母见 `candidate_anchor_rows_by_commodity`。没有有效预测日，所以 Top-K 比例和每日期股票数分布均未定义。", "",
           "## 8. 每项特征的可构造性", "", "以下区分已有原始字段、可计算、需要补充和仅在旧试点有值。", "",
           "| 特征 | 原始来源层状态 | 当前 66 家联合状态 |", "|---|---|---|"]
    for feature in result["feature_matrix"]:
        md.append(f"| {feature['feature']} | {feature['source_feasibility']}：{feature['required_or_existing_fields']} | {feature['commodity_pool_coverage']} |")
    md += ["", "## 9. 时间对齐和潜在泄露", ""]
    md += [f"- {x}" for x in result["leakage_risks"]]
    md += ["", "## 10. 缺失数据、建议来源及窗口结论", ""] + [f"- {x}" for x in result["recommended_next_inputs"]]
    md += ["", "建议优先扩展仓库已有的 [BaoStock 历史日线与复权因子接口](https://www.baostock.com/mainContent?file=localdatafactorInfo.md)；财报公告日期和业务证据继续用 [巨潮资讯公告](https://www.cninfo.com.cn/new/commonUrl?location=relation&url=disclosure%2Flist%2Fnotice) 核对；若需要期限结构，先核实 [上期所逐合约日数据](https://www.shfe.com.cn/reports/tradedata/dailyandweeklydata/) 的历史范围和使用条件。", "",
           "目前不能依据联合样本推荐正式模型历史窗口。商品价格单独可计算窗口，股票、财报及逐商品业务关联补齐后需重跑本审计。", ""]
    (output / "audit.md").write_text("\n".join(md), encoding="utf-8")
    return {"output": str(output), "tables": len(tables), "prices": len(prices),
            "producer_pool": len(pool), "stock_overlap": len(overlap_bars), "joint_samples": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/commodity_audit.yaml")
    args = parser.parse_args()
    print(json.dumps(run(args.config), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
