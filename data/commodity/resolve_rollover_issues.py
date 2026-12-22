"""Resolve the documented futures rollover issues without changing Stage 2 inputs."""
import hashlib
import json
from pathlib import Path

from akshare.futures import futures_daily_bar
import numpy as np
import pandas as pd
import yaml

from data.historical.storage import write_parquet


PRODUCTS = {"coking_coal": ("DCE", "JM"), "copper": ("SHFE", "CU"),
            "crude_sc": ("INE", "SC"), "gold": ("SHFE", "AU"),
            "lead": ("SHFE", "PB"), "zinc": ("SHFE", "ZN")}
RULES = {
    "coking_coal": ("delivery month's 10th trading day", "DCE_2013_to_2024_handbooks",
                    "https://hsqhyx202507141706.oss-cn-beijing.aliyuncs.com/2025/12/03/fcff752e954b44c5abb449e001dfc392%E7%84%A6%E7%85%A4%E6%9C%9F%E8%B4%A7%E4%BA%A4%E6%98%93%E6%89%8B%E5%86%8C.pdf"),
    "copper": ("delivery month's 15th, holiday postponement; special adjustment possible", "SHFE_2019_manual",
               "https://www.shfe.com.cn/products/futures/metal/nonferrousmetal/al_f/manual/201909/P020240320684498511385.pdf"),
    "gold": ("delivery month's 15th, holiday postponement; special adjustment possible", "SHFE_2020_contract",
             "https://www.shfe.com.cn/products/futures/metal/ferrousandpreciousmetal/"),
    "lead": ("delivery month's 15th, holiday postponement; special adjustment possible", "SHFE_2019_manual",
             "https://www.shfe.com.cn/products/futures/metal/nonferrousmetal/al_f/manual/201909/P020240320684498511385.pdf"),
    "zinc": ("delivery month's 15th, holiday postponement; special adjustment possible", "SHFE_2019_manual_and_2023_revision",
             "https://www.shfe.com.cn/products/futures/metal/nonferrousmetal/zn_f/standard_zn_f/202312/t20231205_309038.html"),
    "crude_sc": ("last trading day of month before delivery; special adjustment possible", "INE_2020_manual",
                 "https://www.ine.cn/upload/20200415/1586917715064.pdf"),
}
OLD_ARTIFACTS = ("daily_dominant_contract.parquet", "rollover_events.parquet",
                 "continuous_returns.parquet", "commodity_features_rollover_fixed.parquet")
FEATURES = ("commodity_return_1d", "commodity_return_20d", "commodity_return_60d",
            "commodity_volatility_20d")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_official(root, market, varieties):
    folder = root / "raw_official" / market.lower()
    rows, daily_status = [], []
    for meta_path in sorted(folder.glob("*.json")):
        meta = json.loads(meta_path.read_text())
        day = meta["trade_date"]
        status = {"exchange": market, "trade_date": day, "http_status": meta.get("http_status"),
                  "has_contract_rows": meta.get("has_contract_rows", False), "error": meta.get("error"),
                  "raw_body": meta.get("body_file")}
        daily_status.append(status)
        if not (meta.get("http_status") == 200 and meta.get("has_contract_rows")):
            continue
        body = folder / f"{day}.body"
        if sha256(body) != meta.get("sha256"):
            raise ValueError(f"Official response checksum mismatch: {body}")
        raw = json.loads(body.read_bytes())
        if str(raw.get("report_date")) != day:
            status["error"] = "report_date_mismatch"
            continue
        for item in raw["o_curinstrument"]:
            product_id = str(item.get("PRODUCTGROUPID") or item.get("PRODUCTID", "").split("_")[0]).strip().upper()
            month = str(item.get("DELIVERYMONTH", "")).strip()
            if product_id not in varieties or not (len(month) == 4 and month.isdigit()):
                continue
            rows.append({"commodity": varieties[product_id], "exchange": market,
                         "symbol": product_id + month, "trade_date": pd.Timestamp(day),
                         "delivery_month": month, "close": item.get("CLOSEPRICE"),
                         "settle": item.get("SETTLEMENTPRICE"), "pre_settle": item.get("PRESETTLEMENTPRICE"),
                         "volume": item.get("VOLUME"), "open_interest": item.get("OPENINTEREST"),
                         "source": f"{market}_official_domain_daily_report", "source_url": meta["url"],
                         "source_sha256": meta.get("sha256"), "source_update_date": raw.get("update_date")})
    frame = pd.DataFrame(rows)
    if not frame.empty:
        for col in ("close", "settle", "pre_settle", "volume", "open_interest"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame, pd.DataFrame(daily_status)


def load_sina(root, commodity):
    frame = pd.read_parquet(root / "raw" / "exchange_contracts" / "normalized" / f"{commodity}.parquet")
    frame = frame[["commodity", "exchange", "symbol", "trade_date", "delivery_month",
                   "close", "settle", "pre_settle", "volume", "open_interest", "source", "raw_cache_file"]].copy()
    frame["trade_date"] = pd.to_datetime(frame.trade_date)
    frame["source_url"] = None
    frame["source_sha256"] = None
    frame["source_update_date"] = None
    return frame


def load_parameters(root):
    rows = []
    by_code = {code: commodity for commodity, (_, code) in PRODUCTS.items()}
    for market in ("SHFE", "INE"):
        folder = root / "raw_official_params" / market.lower()
        for meta_path in sorted(folder.glob("*.json")):
            meta = json.loads(meta_path.read_text())
            if meta.get("http_status") != 200 or not meta.get("contract_rows"):
                continue
            body = folder / (meta["trade_date"] + ".body")
            if sha256(body) != meta.get("sha256"):
                raise ValueError(f"Official parameter checksum mismatch: {body}")
            raw = json.loads(body.read_bytes())
            for item in raw.get("ContractBaseInfo", []):
                symbol = str(item.get("INSTRUMENTID", "")).strip().upper()
                code = symbol[:2]
                if code not in by_code or PRODUCTS[by_code[code]][0] != market or len(symbol) != 6:
                    continue
                rows.append({"exchange": market, "commodity": by_code[code], "contract": symbol,
                             "snapshot_date": pd.Timestamp(meta["trade_date"]),
                             "parameter_expiry": pd.to_datetime(item.get("EXPIREDATE"), format="%Y%m%d", errors="coerce"),
                             "parameter_update_date": item.get("UPDATE_DATE"),
                             "source_url": meta["url"], "source_sha256": meta.get("sha256")})
    return pd.DataFrame(rows)


def rule_expected_date(commodity, delivery_month, calendar):
    month = pd.Timestamp("20" + delivery_month + "01")
    days = calendar[(calendar.year == month.year) & (calendar.month == month.month)]
    if commodity == "coking_coal":
        return days[9] if len(days) >= 10 else pd.NaT
    if commodity == "crude_sc":
        previous = month - pd.DateOffset(months=1)
        prior_days = calendar[(calendar.year == previous.year) & (calendar.month == previous.month)]
        return prior_days[-1] if len(prior_days) else pd.NaT
    later = days[days.day >= 15]
    return later[0] if len(later) else pd.NaT


def build_expiry(contracts, official, calendar, parameters, study_end):
    rows = []
    official_last = official.groupby(["commodity", "symbol"]).trade_date.max().to_dict() if not official.empty else {}
    parameter_groups = {(commodity, symbol): group.sort_values("snapshot_date")
                        for (commodity, symbol), group in parameters.groupby(["commodity", "contract"])}
    for (commodity, symbol), group in contracts.groupby(["commodity", "symbol"]):
        exchange, month = PRODUCTS[commodity][0], symbol[-4:]
        expected = rule_expected_date(commodity, month, calendar)
        observed = official_last.get((commodity, symbol), pd.NaT)
        params = parameter_groups.get((commodity, symbol), pd.DataFrame())
        if not params.empty:
            params = params.loc[params.snapshot_date.le(observed if pd.notna(observed) else pd.Timestamp(study_end))]
        param = params.iloc[-1] if not params.empty else None
        param_expiry = param.parameter_expiry if param is not None else pd.NaT
        if pd.notna(param_expiry) and pd.notna(observed) and param_expiry == observed:
            final, status = param_expiry, "official_parameter_and_last_report_match"
        elif pd.notna(param_expiry) and param_expiry > pd.Timestamp(study_end):
            final, status = pd.NaT, "future_contract_parameter_not_final"
        elif commodity == "coking_coal" and pd.notna(expected):
            final, status = expected, "rule_derived_calendar_not_contract_confirmed"
        else:
            final, status = pd.NaT, "unknown"
        rule, version, url = RULES[commodity]
        rows.append({"exchange": exchange, "commodity": commodity, "contract": symbol,
                     "delivery_month": month, "last_trading_date": final,
                     "rule_expected_date": expected, "last_official_observed_date": observed,
                     "official_parameter_expiry": param_expiry,
                     "official_parameter_snapshot_date": param.snapshot_date if param is not None else pd.NaT,
                     "official_parameter_source": param.source_url if param is not None else None,
                     "last_sina_observed_date": group.trade_date.max() if group.source.str.contains("sina", case=False).any() else pd.NaT,
                     "last_trading_date_status": status, "rule_text": rule, "rule_source": url,
                     "rule_version": version})
    return pd.DataFrame(rows)


def choose_dominant(contracts, calendar, rule):
    valid = contracts.loc[contracts.close.gt(0) & contracts.volume.gt(0) & contracts.open_interest.ge(0)].copy()
    valid = valid.sort_values(["commodity", "symbol", "trade_date"])
    previous_dates = dict(zip(calendar[1:], calendar[:-1]))
    valid["previous_date"] = valid.trade_date.map(previous_dates)
    prior = valid[["commodity", "symbol", "trade_date", "close", "volume", "open_interest"]].rename(
        columns={"trade_date": "previous_date", "close": "same_contract_previous_close",
                 "volume": "previous_volume", "open_interest": "previous_open_interest"})
    valid = valid.merge(prior, on=["commodity", "symbol", "previous_date"], how="left", validate="many_to_one")
    if rule == "A":
        sort_cols = ["commodity", "trade_date", "volume", "open_interest", "symbol"]
        ascending = [True, True, False, False, True]
    elif rule == "B":
        valid = valid.loc[valid.previous_volume.gt(0)]
        sort_cols = ["commodity", "trade_date", "previous_volume", "previous_open_interest", "symbol"]
        ascending = [True, True, False, False, True]
    else:
        valid = valid.loc[valid.previous_volume.gt(0) & valid.previous_open_interest.ge(0)].copy()
        grouping = valid.groupby(["commodity", "trade_date"])
        valid["prior_volume_rank"] = grouping.previous_volume.rank(ascending=False, method="min")
        valid["prior_interest_rank"] = grouping.previous_open_interest.rank(ascending=False, method="min")
        valid["combined_rank"] = valid.prior_volume_rank + valid.prior_interest_rank
        sort_cols = ["commodity", "trade_date", "combined_rank", "previous_volume", "symbol"]
        ascending = [True, True, True, False, True]
    dominant = valid.sort_values(sort_cols, ascending=ascending).drop_duplicates(["commodity", "trade_date"])
    dominant = dominant.sort_values(["commodity", "trade_date"]).copy()
    dominant["previous_symbol"] = dominant.groupby("commodity").symbol.shift()
    dominant["switched"] = dominant.previous_symbol.notna() & dominant.symbol.ne(dominant.previous_symbol)
    dominant["selection_rule"] = rule
    dominant["return_1d"] = dominant.close.div(dominant.same_contract_previous_close) - 1
    dominant["missing_reason"] = np.where(dominant.previous_date.isna(), "first_observation",
                                          np.where(dominant.same_contract_previous_close.isna(),
                                                   "same_contract_previous_close_missing", None))
    return dominant


def build_features(dominant, stock_calendar, study_start, study_end):
    raw = dominant[["commodity", "trade_date", "symbol", "return_1d"]].copy()
    raw["commodity_return_1d"] = raw.return_1d
    for commodity, index in raw.groupby("commodity").groups.items():
        values = raw.loc[index, "return_1d"]
        for size in (20, 60):
            raw.loc[index, f"commodity_return_{size}d"] = (1 + values).rolling(size, min_periods=size).apply(np.prod, raw=True) - 1
        raw.loc[index, "commodity_volatility_20d"] = values.rolling(20, min_periods=20).std()
    sessions = pd.to_datetime(stock_calendar.loc[stock_calendar.is_open, "trade_date"]).astype("datetime64[ns]")
    sessions = sessions[sessions.between(study_start, study_end)].sort_values().drop_duplicates()
    aligned = []
    for commodity in PRODUCTS:
        source = raw.loc[raw.commodity.eq(commodity), ["trade_date", "symbol", *FEATURES]].copy()
        source = source.rename(columns={"trade_date": "source_trade_date"}).sort_values("source_trade_date")
        source["source_trade_date"] = source.source_trade_date.astype("datetime64[ns]")
        result = pd.merge_asof(pd.DataFrame({"trade_date": sessions}), source,
                               left_on="trade_date", right_on="source_trade_date", direction="backward",
                               allow_exact_matches=False)
        result.insert(0, "commodity", commodity)
        aligned.append(result)
    return raw, pd.concat(aligned, ignore_index=True)


def compare_contract_rows(official, sina, study_start, study_end):
    keys = ["commodity", "symbol", "trade_date"]
    joined = official.merge(sina[keys + ["close", "settle", "volume", "open_interest"]], on=keys,
                            suffixes=("_official", "_sina"), how="inner", validate="one_to_one")
    joined = joined.loc[joined.trade_date.between(study_start, study_end)].copy()
    for field in ("close", "settle", "volume", "open_interest"):
        joined[f"{field}_difference"] = joined[f"{field}_official"] - joined[f"{field}_sina"]
    return joined


def contract_coverage(official, sina, overlap, study_start, study_end):
    keys = ["commodity", "symbol"]
    def summarize(frame, prefix):
        part = frame.loc[frame.trade_date.between(study_start, study_end)]
        return part.groupby(keys).agg(**{f"{prefix}_first": ("trade_date", "min"),
                                         f"{prefix}_last": ("trade_date", "max"),
                                         f"{prefix}_days": ("trade_date", "nunique")}).reset_index()
    result = summarize(official, "official").merge(summarize(sina, "sina"), on=keys, how="outer")
    shared = overlap.groupby(keys).trade_date.nunique().rename("overlap_days").reset_index()
    result = result.merge(shared, on=keys, how="left")
    for col in ("official_days", "sina_days", "overlap_days"):
        result[col] = result[col].fillna(0).astype(int)
    result["official_only_days"] = result.official_days - result.overlap_days
    result["sina_only_days"] = result.sina_days - result.overlap_days
    result["sina_coverage_of_official_days"] = result.overlap_days.div(result.official_days.replace(0, np.nan))
    return result


def compare_main(root, dominant, contracts, raw_features, study_start, study_end):
    parts = []
    for commodity in PRODUCTS:
        old = pd.read_parquet(root / "prices" / f"{commodity}.parquet")
        old["trade_date"] = pd.to_datetime(old.trade_date)
        old = old.sort_values("trade_date")
        price = pd.to_numeric(old.raw_price, errors="coerce")
        old["sina_main_return_1d"] = price.pct_change(fill_method=None)
        old["sina_main_return_20d"] = price.pct_change(20, fill_method=None)
        old["sina_main_return_60d"] = price.pct_change(60, fill_method=None)
        old["sina_main_volatility_20d"] = old.sina_main_return_1d.rolling(20).std()
        new = dominant.loc[dominant.commodity.eq(commodity), ["commodity", "trade_date", "symbol", "close", "settle", "return_1d", "switched"]].copy()
        joined = new.merge(old[["trade_date", "raw_price", "sina_main_return_1d", "sina_main_return_20d",
                                "sina_main_return_60d", "sina_main_volatility_20d"]], on="trade_date")
        joined = joined.merge(raw_features.loc[raw_features.commodity.eq(commodity), ["trade_date", *FEATURES]], on="trade_date")
        joined = joined.loc[joined.trade_date.between(study_start, study_end)].copy().reset_index(drop=True)
        near = np.zeros(len(joined), dtype=bool)
        for position in np.flatnonzero(joined.switched.to_numpy()):
            near[max(0, position - 2):position + 3] = True
        joined["near_switch_2_sessions"] = near
        joined["matched_selected_close"] = np.isclose(joined.raw_price, joined.close, rtol=0, atol=1e-8)
        joined["matched_selected_settle"] = np.isclose(joined.raw_price, joined.settle, rtol=0, atol=1e-8)
        joined["return_abs_difference"] = (joined.return_1d - joined.sina_main_return_1d).abs()
        for name in ("return_20d", "return_60d", "volatility_20d"):
            joined[f"{name}_abs_difference"] = (joined[f"commodity_{name}"] - joined[f"sina_main_{name}"]).abs()
        joined["close_settle_abs_difference"] = (joined.close - joined.settle).abs()
        parts.append(joined)
    comparison = pd.concat(parts, ignore_index=True)
    source = contracts[["commodity", "trade_date", "symbol", "close"]].merge(
        comparison[["commodity", "trade_date", "raw_price"]], on=["commodity", "trade_date"])
    source["match_other_contract_close"] = np.isclose(source.close, source.raw_price, rtol=0, atol=1e-8)
    matching = (source.loc[source.match_other_contract_close].groupby(["commodity", "trade_date"])
                .symbol.agg(lambda symbols: ",".join(sorted(symbols))).rename("matching_contract_symbols"))
    comparison = comparison.merge(matching, on=["commodity", "trade_date"], how="left")
    comparison["matched_any_contract_close"] = comparison.matching_contract_symbols.notna()
    comparison["inferred_sina_main_symbol"] = comparison.matching_contract_symbols.where(
        comparison.matching_contract_symbols.notna() & ~comparison.matching_contract_symbols.str.contains(",", na=False))
    comparison["inferred_sina_main_switch"] = (comparison.groupby("commodity").inferred_sina_main_symbol.shift().notna() &
                                               comparison.inferred_sina_main_symbol.notna() &
                                               comparison.inferred_sina_main_symbol.ne(comparison.groupby("commodity").inferred_sina_main_symbol.shift()))
    comparison["difference_class"] = np.select(
        [comparison.matched_selected_close,
         comparison.matched_selected_settle,
         comparison.matched_any_contract_close],
        ["selected_close_matches", "selected_settle_matches", "another_contract_close_matches"],
        default="unexplained_price_basis_or_adjustment")
    return comparison


def event_details(dominant, contracts):
    events = dominant.loc[dominant.switched].copy()
    old_today = contracts[["commodity", "symbol", "trade_date", "close", "volume", "open_interest"]].rename(
        columns={"symbol": "previous_symbol", "close": "old_contract_close_today",
                 "volume": "old_contract_volume_today", "open_interest": "old_contract_open_interest_today"})
    events = events.merge(old_today, on=["commodity", "previous_symbol", "trade_date"], how="left", validate="many_to_one")
    old_prior = contracts[["commodity", "symbol", "trade_date", "close", "volume", "open_interest"]].rename(
        columns={"symbol": "previous_symbol", "trade_date": "previous_date",
                 "close": "old_contract_previous_close", "volume": "old_contract_previous_volume",
                 "open_interest": "old_contract_previous_open_interest"})
    events = events.merge(old_prior, on=["commodity", "previous_symbol", "previous_date"], how="left", validate="many_to_one")
    events["new_vs_old_previous_spread"] = events.same_contract_previous_close - events.old_contract_previous_close
    events["new_vs_old_previous_spread_ratio"] = events.same_contract_previous_close.div(events.old_contract_previous_close) - 1
    events["reverse_switch"] = events.symbol.str[-4:].astype(int) < events.previous_symbol.str[-4:].astype(int)
    return events


def rule_summary(dominant_by_rule, study_start, study_end):
    base = dominant_by_rule["A"]
    summaries = []
    for rule, frame in dominant_by_rule.items():
        for commodity in PRODUCTS:
            current = frame.loc[frame.commodity.eq(commodity) & frame.trade_date.between(study_start, study_end)]
            baseline = base.loc[base.commodity.eq(commodity) & base.trade_date.between(study_start, study_end),
                                ["trade_date", "symbol", "return_1d"]]
            joined = current[["trade_date", "symbol", "return_1d"]].merge(baseline, on="trade_date", suffixes=("", "_A"))
            summaries.append({"commodity": commodity, "rule": rule, "days": len(current),
                              "switches": int(current.switched.sum()),
                              "reverse_switches": int((current.loc[current.switched, "symbol"].str[-4:].astype(int) <
                                                       current.loc[current.switched, "previous_symbol"].str[-4:].astype(int)).sum()),
                              "different_contract_days_vs_A": int(joined.symbol.ne(joined.symbol_A).sum()),
                              "mean_abs_return_difference_vs_A": float((joined.return_1d - joined.return_1d_A).abs().mean()),
                              "missing_returns": int(current.return_1d.isna().sum())})
    return summaries


def resolve(root=Path("data/commodity"), output=None):
    root = Path(root)
    output = Path(output) if output else root / "issue_resolution"
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path("config/commodity.yaml").read_text())
    study_start, study_end, fetch_start = config["start"], config["end"], config["fetch_start"]
    calendar = pd.DatetimeIndex(pd.to_datetime(
        [day for day in futures_daily_bar.calendar
         if fetch_start.replace("-", "") <= day <= study_end.replace("-", "")], format="%Y%m%d"))
    expected = set(calendar[calendar >= pd.Timestamp(study_start)])
    old_hashes = {name: sha256(root / name) for name in OLD_ARTIFACTS}
    label_path = root / "stage2_initial" / "labels.parquet"
    old_hashes["stage2_initial/labels.parquet"] = sha256(label_path)

    shfe, shfe_status = load_official(output, "SHFE", {"CU": "copper", "AU": "gold", "PB": "lead", "ZN": "zinc"})
    ine, ine_status = load_official(output, "INE", {"SC": "crude_sc"})
    official = pd.concat([shfe, ine], ignore_index=True)
    source_status = pd.concat([shfe_status, ine_status], ignore_index=True)
    write_parquet(source_status, output / "official_download_status.parquet")
    write_parquet(official, output / "official_contract_rows.parquet")
    parameters = load_parameters(output)
    write_parquet(parameters, output / "official_contract_parameters.parquet")
    sina = pd.concat([load_sina(root, commodity) for commodity in PRODUCTS], ignore_index=True)
    comparison_contract = compare_contract_rows(official, sina, study_start, study_end)
    write_parquet(comparison_contract, output / "official_sina_contract_comparison.parquet")
    per_contract_coverage = contract_coverage(official, sina, comparison_contract, study_start, study_end)
    write_parquet(per_contract_coverage, output / "contract_coverage_by_symbol.parquet")

    coverage = {}
    selected_parts = []
    for commodity, (exchange, _) in PRODUCTS.items():
        exchange_rows = official.loc[official.commodity.eq(commodity)]
        exchange_dates = set(exchange_rows.loc[exchange_rows.trade_date.between(study_start, study_end), "trade_date"])
        use_official = exchange != "DCE" and expected.issubset(exchange_dates)
        selected_parts.append(exchange_rows if use_official else sina.loc[sina.commodity.eq(commodity)])
        coverage[commodity] = {
            "exchange": exchange,
            "official_calendar_days": len(expected & exchange_dates),
            "expected_calendar_days": len(expected),
            "official_missing_dates": [str(day.date()) for day in sorted(expected - exchange_dates)],
            "yearly_official_days": {str(year): {"covered": sum(day.year == year for day in exchange_dates),
                                                 "expected": sum(day.year == year for day in expected)}
                                     for year in range(int(study_start[:4]), int(study_end[:4]) + 1)},
            "official_contracts": int(exchange_rows.symbol.nunique()),
            "selected_source": "official_domain_daily_report" if use_official else "sina_single_contract_fallback"}
    contracts = pd.concat(selected_parts, ignore_index=True)
    contracts["trade_date"] = pd.to_datetime(contracts.trade_date).astype("datetime64[ns]")
    if contracts.duplicated(["commodity", "symbol", "trade_date"]).any():
        raise ValueError("Duplicate selected contract quote")
    write_parquet(contracts, output / "selected_contract_rows.parquet")

    expiry = build_expiry(contracts, official, calendar, parameters, study_end)
    write_parquet(expiry, output / "contract_last_trading_dates.parquet")
    contracts = contracts.merge(expiry[["commodity", "contract", "last_trading_date", "rule_expected_date",
                                        "last_trading_date_status"]], left_on=["commodity", "symbol"],
                                right_on=["commodity", "contract"], how="left", validate="many_to_one")
    expired_rows = contracts.last_trading_date.notna() & contracts.trade_date.gt(contracts.last_trading_date)
    expired_count = int(expired_rows.sum())
    contracts = contracts.loc[~expired_rows].copy()
    dominant_by_rule = {rule: choose_dominant(contracts, calendar, rule) for rule in ("A", "B", "C")}
    a = dominant_by_rule["A"]
    events = event_details(a, contracts)
    write_parquet(a, output / "daily_dominant_contract.parquet")
    write_parquet(events, output / "rollover_events.parquet")
    write_parquet(a, output / "continuous_returns.parquet")
    write_parquet(pd.concat(dominant_by_rule.values(), ignore_index=True), output / "rule_daily_choices.parquet")
    stock_calendar = pd.read_parquet(config["trading_calendar_path"])
    raw_features, aligned = build_features(a, stock_calendar, study_start, study_end)
    write_parquet(aligned, output / "commodity_features_rollover_fixed.parquet")
    write_parquet(raw_features, output / "commodity_features_unaligned_audit.parquet")
    main_comparison = compare_main(root, a, contracts, raw_features, study_start, study_end)
    write_parquet(main_comparison, output / "sina_main_comparison.parquet")
    rule_stats = rule_summary(dominant_by_rule, study_start, study_end)

    old_events = pd.read_parquet(root / "rollover_events.parquet")
    old_events["trade_date"] = pd.to_datetime(old_events.trade_date)
    old_reverse = old_events.loc[old_events.trade_date.between(study_start, study_end) &
                                 (old_events.symbol.str[-4:].astype(int) < old_events.previous_symbol.str[-4:].astype(int))].copy()
    old_today = sina[["commodity", "symbol", "trade_date", "volume", "open_interest"]].rename(
        columns={"symbol": "previous_symbol", "volume": "old_contract_volume_today",
                 "open_interest": "old_contract_open_interest_today"})
    old_reverse = old_reverse.merge(old_today, on=["commodity", "previous_symbol", "trade_date"], how="left")
    new_choice = a[["commodity", "trade_date", "symbol", "switched"]].rename(
        columns={"symbol": "new_selected_symbol", "switched": "new_rule_switch"})
    old_reverse = old_reverse.merge(new_choice, on=["commodity", "trade_date"], how="left")
    official_old = official[["commodity", "symbol", "trade_date", "volume", "open_interest"]].rename(
        columns={"symbol": "previous_symbol", "volume": "official_old_volume",
                 "open_interest": "official_old_open_interest"})
    official_new = official[["commodity", "symbol", "trade_date", "volume", "open_interest"]].rename(
        columns={"volume": "official_new_volume", "open_interest": "official_new_open_interest"})
    old_reverse = old_reverse.merge(official_old, on=["commodity", "previous_symbol", "trade_date"], how="left")
    old_reverse = old_reverse.merge(official_new, on=["commodity", "symbol", "trade_date"], how="left")
    old_reverse["verification_status"] = np.where(
        old_reverse.commodity.eq("crude_sc"), "check_official_rule_A_and_source_difference",
        "sina_only_no_independent_exchange_confirmation")
    write_parquet(old_reverse, output / "five_reverse_switch_review.parquet")

    daily_coverage = a.loc[a.trade_date.between(study_start, study_end)].groupby("commodity").trade_date.nunique().to_dict()
    if any(daily_coverage.get(commodity, 0) != len(expected) for commodity in PRODUCTS):
        raise ValueError(f"Dominant coverage failed: {daily_coverage}")
    if not (aligned.source_trade_date < aligned.trade_date).all():
        raise ValueError("Commodity feature date is not strictly before prediction date")
    if list(aligned.columns[-4:]) != list(FEATURES):
        raise ValueError("Commodity feature set changed")
    for name, digest in old_hashes.items():
        if sha256(root / name) != digest:
            raise ValueError(f"Prior output changed: {name}")

    issue_manifest = {
        "period": [study_start, study_end], "publication_time_status": "unknown",
        "prediction_time_assumption": "A-share decision at trade_date; only strictly earlier futures trade_date used",
        "chosen_rule": "A_max_same_day_volume_used_only_after_one_A_share_session_lag",
        "coverage": coverage, "source_status": source_status.groupby("exchange").agg(
            requested=("trade_date", "size"), valid=("has_contract_rows", "sum")).to_dict("index"),
        "old_artifact_sha256": old_hashes, "old_artifacts_unchanged": True,
        "expiry_unknown_contracts": int(expiry.last_trading_date.isna().sum()),
        "expired_quote_rows_excluded": expired_count,
        "rule_comparison": rule_stats,
        "study_period_switches": {commodity: int(group.switched.sum()) for commodity, group in
                                  a.loc[a.trade_date.between(study_start, study_end)].groupby("commodity")},
        "study_period_reverse_switches": {commodity: int(group.reverse_switch.sum()) for commodity, group in
                                          events.loc[events.trade_date.between(study_start, study_end)].groupby("commodity")},
        "missing_new_contract_prior_close": {commodity: int(group.loc[group.switched].same_contract_previous_close.isna().sum())
                                             for commodity, group in a.loc[a.trade_date.between(study_start, study_end)].groupby("commodity")},
        "training_ready": False,
    }
    issue_manifest["return_quality"] = {}
    for commodity, group in a.loc[a.trade_date.between(study_start, study_end)].groupby("commodity"):
        features_part = aligned.loc[aligned.commodity.eq(commodity)]
        issue_manifest["return_quality"][commodity] = {
            "days": len(group), "missing_return_1d": int(group.return_1d.isna().sum()),
            "missing_switch_prior_close": int(group.loc[group.switched].same_contract_previous_close.isna().sum()),
            "abs_return_above_20_percent": int(group.return_1d.abs().gt(0.2).sum()),
            "min_return_1d": float(group.return_1d.min()), "max_return_1d": float(group.return_1d.max()),
            "missing_aligned_features": {name: int(features_part[name].isna().sum()) for name in FEATURES}}
    issue_manifest["official_quote_quality"] = {}
    for commodity, group in official.loc[official.trade_date.between(study_start, study_end)].groupby("commodity"):
        issue_manifest["official_quote_quality"][commodity] = {
            "rows": len(group), "contracts": int(group.symbol.nunique()),
            "duplicate_contract_dates": int(group.duplicated(["symbol", "trade_date"]).sum()),
            "missing_or_nonpositive_close": int((group.close.isna() | group.close.le(0)).sum()),
            "nonpositive_volume": int(group.volume.le(0).sum()),
            "missing_or_negative_open_interest": int((group.open_interest.isna() | group.open_interest.lt(0)).sum())}
    dce_records = [json.loads(path.read_text()) for path in sorted((output / "raw_official" / "dce").glob("*.json"))
                   if path.stem.isdigit()]
    issue_manifest["dce_official_probe"] = {"attempted_dates": len(dce_records),
                                            "valid_contract_days": sum(item.get("http_status") == 200 and item.get("has_contract_rows") for item in dce_records),
                                            "error_types": sorted({str(item.get("error", "")).split(":")[0] for item in dce_records if item.get("error")})}
    portal_meta = output / "raw_official" / "dce" / "portal_home.json"
    issue_manifest["dce_portal_probe"] = json.loads(portal_meta.read_text()) if portal_meta.exists() else None
    (output / "commodity_rollover_issue_resolution.json").write_text(json.dumps(issue_manifest, ensure_ascii=False, indent=2))
    write_report(root, output, issue_manifest, expiry, old_reverse, main_comparison,
                 comparison_contract, per_contract_coverage, aligned, events)
    return {"status": "reconstructed", "official_source_commodities": sum(
        x["selected_source"] == "official_domain_daily_report" for x in coverage.values()),
        "study_period_switches": sum(issue_manifest["study_period_switches"].values())}


def write_report(root, output, manifest, expiry, old_reverse, main_comparison,
                 contract_comparison, per_contract_coverage, aligned, events):
    lines = ["# Commodity Rollover Issue Resolution", "",
             "研究期 2020-01-01 至 2025-12-31；2019-12 为预热。旧版四个合约收益产物与股票标签的 SHA-256 在运行前后相同。新文件仅写入 `issue_resolution/`。", "",
             "## 来源与覆盖", "",
             "| 商品 | 研究期官方日报覆盖 | 本版来源 | 原版来源 | 到期日期未知合约 | 主力切换：前→后 | 反向切换：前→后 |", "|---|---:|---|---|---:|---:|---:|"]
    old_manifest = json.loads((root / "futures_contract_raw_manifest.json").read_text())
    for commodity in PRODUCTS:
        info = manifest["coverage"][commodity]
        n_unknown = int(expiry.loc[expiry.commodity.eq(commodity), "last_trading_date"].isna().sum())
        old_switch = old_manifest["commodities"][commodity]["dominant_switches"]
        old_reverse_count = old_manifest["commodities"][commodity]["reverse_delivery_month_switches"]
        lines.append(f"| {commodity} | {info['official_calendar_days']}/{info['expected_calendar_days']} | {info['selected_source']} | 新浪单合约 | {n_unknown} | {old_switch}→{manifest['study_period_switches'][commodity]} | {old_reverse_count}→{manifest['study_period_reverse_switches'].get(commodity, 0)} |")
    lines += ["", "SHFE、INE 日报来自对应交易所官方域名，原始响应及请求元数据逐日保存在 `raw_official/`。这证明**响应来源域名**，并不证明 AKShare 旧批量调用完整。DCE 官方日行情的 10 个抽样日期均未取得有效合约行；本版焦煤明确使用新浪单合约数据。", "",
              "| 交易所 | 已缓存官方日报日期 | 可解析合约行日期 |", "|---|---:|---:|"]
    for exchange, item in manifest["source_status"].items():
        lines.append(f"| {exchange} | {item['requested']} | {item['valid']} |")
    lines += ["", "| 商品 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for commodity, info in manifest["coverage"].items():
        values = [f"{info['yearly_official_days'][str(year)]['covered']}/{info['yearly_official_days'][str(year)]['expected']}"
                  for year in range(2020, 2026)]
        lines.append(f"| {commodity} | {' | '.join(values)} |")
    lines += ["", "| 官方商品 | 合约行情行数 | 合约数 | 重复合约日期 | 缺失或非正收盘 | 零成交量行 | 缺失或负持仓 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for commodity, item in manifest["official_quote_quality"].items():
        lines.append(f"| {commodity} | {item['rows']} | {item['contracts']} | {item['duplicate_contract_dates']} | {item['missing_or_nonpositive_close']} | {item['nonpositive_volume']} | {item['missing_or_negative_open_interest']} |")
    lines += ["", "零成交量合约行保留在官方原始表中，但不参与当日主力选择。", ""]
    lines += ["", f"DCE 官方探测：{manifest['dce_official_probe']['attempted_dates']} 日期、有效 {manifest['dce_official_probe']['valid_contract_days']} 日期；错误类型：{', '.join(manifest['dce_official_probe']['error_types'])}。具体请求、原始响应及报错见 `raw_official/dce/*.json`。", "",
              f"DCE 对外门户主页另行探测：{manifest['dce_portal_probe'].get('error') if manifest['dce_portal_probe'] else '未探测'}；该探测不是合约行情。", "",
              "## 合约最后交易日", "", "按品种使用交易所历史规则：JM 为交割月第 10 个交易日；CU/AU/PB/ZN 为交割月 15 日（休市顺延，交易所可另调）；SC 为交割月前一月最后交易日（可另调）。SHFE/INE 另下载官方 `ContractBaseInfo` 历史文件，其中含逐合约 `EXPIREDATE`。参数到期日与官方日报最后出现日期一致时才标记已核对。JM 仅由规则与交易日历推算，未获官方逐合约参数确认。", "",
              "| 商品 | 官方参数与日报一致 | 规则推算未逐合约确认 | 未来合约参数待最终确认 | unknown |", "|---|---:|---:|---:|---:|"]
    for commodity, group in expiry.groupby("commodity"):
        status = group.last_trading_date_status.value_counts()
        lines.append(f"| {commodity} | {status.get('official_parameter_and_last_report_match', 0)} | {status.get('rule_derived_calendar_not_contract_confirmed', 0)} | {status.get('future_contract_parameter_not_final', 0)} | {status.get('unknown', 0)} |")
    lines += ["", "| 商品 | 历史规则版本 | 规则依据 | 逐合约到期日依据 |", "|---|---|---|---|"]
    for commodity in PRODUCTS:
        _, version, url = RULES[commodity]
        parameter = "官方 ContractBaseInfo 历史快照" if commodity != "coking_coal" else "无；手册为第三方存档镜像"
        lines.append(f"| {commodity} | {version} | [规则文本]({url}) | {parameter} |")
    matured_unknown = expiry.loc[expiry.last_trading_date.isna() &
                                 pd.to_datetime("20" + expiry.delivery_month + "01", format="%Y%m%d").lt("2026-01-01")]
    parameter_files = {market: len(list((output / "raw_official_params" / market.lower()).glob("*.json")))
                       for market in ("SHFE", "INE")}
    lines += ["", f"官方参数快照：SHFE {parameter_files['SHFE']} 个月、INE {parameter_files['INE']} 个月；研究期内已到期但仍无法确认到期日的合约为 **{len(matured_unknown)}** 个。表中的 unknown 主要是 2026 年到期、超出本次历史采集范围的合约。", ""]
    lines += ["", f"按已核对或规则推算的最后交易日，排除超过到期日的原始行情 **{manifest['expired_quote_rows_excluded']}** 行。`contract_last_trading_dates.parquet` 保存官方参数到期日、快照日期、规则推算日和官方日报最后出现日；未把交割月月底当作到期日。节假日调整以官方参数为准；仍为 `unknown` 的合约不得自行猜测到期日。", "",
              "## 五次旧版反向切换逐条核验", "", "以下为旧版新浪规则 A 的五次事件。成交量、持仓量均为事件当日；`新官方A` 表示本版官方源对同日的选择，不等于交易所公布的主力标志。", "",
              "| 商品 | 日期 | 前主力→新主力 | 新浪前合约量/持仓 | 新浪新合约量/持仓 | 官方前合约量/持仓 | 官方新合约量/持仓 | 交割月前→后 | 新官方A | 数据异常/核实状态 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for row in old_reverse.sort_values(["commodity", "trade_date"]).itertuples():
        anomaly = "无缺价或非正量" if pd.notna(row.old_contract_volume_today) and row.old_contract_volume_today > 0 and row.volume > 0 else "需复核缺量"
        status = "官方日报可复核A规则" if row.commodity == "crude_sc" else "仅新浪，官方待核"
        official_old = f"{row.official_old_volume}/{row.official_old_open_interest}" if pd.notna(row.official_old_volume) else "无官方数据"
        official_new = f"{row.official_new_volume}/{row.official_new_open_interest}" if pd.notna(row.official_new_volume) else "无官方数据"
        lines.append(f"| {row.commodity} | {row.trade_date:%Y-%m-%d} | {row.previous_symbol}→{row.symbol} | {row.old_contract_volume_today}/{row.old_contract_open_interest_today} | {row.volume}/{row.open_interest} | {official_old} | {official_new} | {row.previous_symbol[-4:]}→{row.symbol[-4:]} | {row.new_selected_symbol} | {anomaly}；{status} |")
    lines += ["", "反向切换不是自动错误：当日成交量最大的合约可能回到较近交割月。没有官方逐日主力标志时，只能确认数据与选择规则是否一致，不能断言交易所正式指定的主力合约。", "",
              "## 三种无前瞻主力规则", "", "A：当日成交量最大，持仓量平局决胜。B：前一交易日成交量最大。C：前一交易日成交量与持仓量名次之和最小。B/C 仅在合约当日行情有效且前日行情存在时选择。最终保留 A；其结果再滞后一个 A 股交易日，具有直接的当日流动性依据。B/C 只作敏感性对照，不为消除反向切换而改规则。", "",
              "| 商品 | 规则 | 有效日期 | 切换 | 反向切换 | 与A不同的合约日期 | 日收益与A平均绝对差 |", "|---|---|---:|---:|---:|---:|---:|"]
    for item in manifest["rule_comparison"]:
        lines.append(f"| {item['commodity']} | {item['rule']} | {item['days']} | {item['switches']} | {item['reverse_switches']} | {item['different_contract_days_vs_A']} | {item['mean_abs_return_difference_vs_A']:.6f} |")
    lines += ["", "## 新连续收益与四项特征质量", "", "| 商品 | 有效交易日 | 日收益缺失 | 切换日新合约前日无价 | 日收益绝对值超过20% | 日收益最小/最大 | 对齐20日收益缺失 | 对齐60日收益缺失 |", "|---|---:|---:|---:|---:|---|---:|---:|"]
    for commodity, item in manifest["return_quality"].items():
        missing = item["missing_aligned_features"]
        lines.append(f"| {commodity} | {item['days']} | {item['missing_return_1d']} | {item['missing_switch_prior_close']} | {item['abs_return_above_20_percent']} | {item['min_return_1d']:.4f}/{item['max_return_1d']:.4f} | {missing['commodity_return_20d']} | {missing['commodity_return_60d']} |")
    lines += ["", "20 日、60 日收益是对应窗口内日收益的复合积，20 日波动率是窗口内日收益标准差；窗口含缺失时结果保留缺失。四项特征沿用原定义，未新增输入维度。", ""]
    lines += ["", "## 官方单合约与新浪单合约", "", "逐合约、逐交易日对照位于 `official_sina_contract_comparison.parquet`；只统计两源均有的合约日期，不把新浪缺失当作价格差。", "",
              "| 商品 | 重叠合约日期行 | 收盘价完全相同率 | 结算价完全相同率 | 成交量完全相同率 |", "|---|---:|---:|---:|---:|"]
    for commodity, group in contract_comparison.groupby("commodity"):
        lines.append(f"| {commodity} | {len(group)} | {group.close_difference.eq(0).mean():.2%} | {group.settle_difference.eq(0).mean():.2%} | {group.volume_difference.eq(0).mean():.2%} |")
    lines += ["", "`contract_coverage_by_symbol.parquet` 逐合约列出两源首末日期、有效日数、重叠日数及各自独有日数。", "",
              "| 商品 | 官方合约数 | 新浪合约数 | 官方独有合约日期行 | 新浪独有合约日期行 |", "|---|---:|---:|---:|---:|"]
    for commodity, group in per_contract_coverage.groupby("commodity"):
        lines.append(f"| {commodity} | {group.official_days.gt(0).sum()} | {group.sina_days.gt(0).sum()} | {group.official_only_days.sum()} | {group.sina_only_days.sum()} |")
    lines += ["", "焦煤缺官方合约日报，无法做逐合约官方对照。", "",
              "## 与新浪主连的差异", "", "先比价格层级，再比收益；`matched_selected_close` 说明新浪主连价格等于本版所选合约收盘价，`matched_selected_settle` 说明等于结算价，`matched_any_contract_close` 说明等于同日其他合约收盘价。这些匹配只能提供线索，不能证明新浪主连具体复权方法。", "",
              "| 商品 | 区间 | 日期数 | 日收益平均绝对差 | 主连=所选收盘率 | 主连=所选结算率 | 主连=任一合约收盘率 |", "|---|---|---:|---:|---:|---:|---:|"]
    for commodity, group in main_comparison.groupby("commodity"):
        segments = {"切换当日": group.switched,
                    "切换前后两日（不含当日）": group.near_switch_2_sessions & ~group.switched,
                    "其他日期": ~group.near_switch_2_sessions}
        for label, mask in segments.items():
            part = group.loc[mask]
            lines.append(f"| {commodity} | {label} | {len(part)} | {part.return_abs_difference.mean():.6f} | {part.matched_selected_close.mean():.2%} | {part.matched_selected_settle.mean():.2%} | {part.matched_any_contract_close.mean():.2%} |")
    lines += ["", "| 商品 | 日收益平均绝对差 | 20日收益平均绝对差 | 60日收益平均绝对差 | 20日波动率平均绝对差 |", "|---|---:|---:|---:|---:|"]
    for commodity, group in main_comparison.groupby("commodity"):
        lines.append(f"| {commodity} | {group.return_abs_difference.mean():.6f} | {group.return_20d_abs_difference.mean():.6f} | {group.return_60d_abs_difference.mean():.6f} | {group.volatility_20d_abs_difference.mean():.6f} |")
    lines += ["", "| 商品 | 主连价=所选收盘 | 主连价=所选结算（但非收盘） | 主连价=另一合约收盘 | 无法匹配 | 可唯一反推主连合约的日期 | 所选合约收盘与结算平均绝对价差 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for commodity, group in main_comparison.groupby("commodity"):
        counts = group.difference_class.value_counts()
        lines.append(f"| {commodity} | {counts.get('selected_close_matches', 0)} | {counts.get('selected_settle_matches', 0)} | {counts.get('another_contract_close_matches', 0)} | {counts.get('unexplained_price_basis_or_adjustment', 0)} | {group.inferred_sina_main_symbol.notna().sum()} | {group.close_settle_abs_difference.mean():.4f} |")
    lines += ["", "主连价格若等于另一交割月份合约的收盘价，直接支持主力选择差异；若两源同合约报价不同，则属于数据源数值差异。仅匹配结算价的日期单列。无法匹配的日期保留未知，可能涉及历史修订或主连特殊处理。切换日两种收益还会因拼接与同合约计算口径不同而分离；不能仅由价格跳变证明换月或复权。逐日证据在 `sina_main_comparison.parquet`。", "",
              "## 发布时间与预测时点", "", "官方日报 JSON 含 `report_date` 和 `update_date`，后者是文件记载的更新时刻，**不是经核实的首次公开发布时间**。新浪单合约没有可靠的逐日首次发布时间。本版统一标记 `publication_time_status = unknown`。A 股决策日为 `trade_date`，具体决策钟点未设定；每条商品输入的 `source_trade_date` 严格早于该日，避免把同日收盘后的期货信息用于当日预测。", "",
              "| 来源 | 行情日期 | 行情生成时间 | 报表更新字段 | 首次公开发布时间 | A股预测时点 | 使用的商品日期 |", "|---|---|---|---|---|---|---|"]
    official_rows = pd.read_parquet(output / "official_contract_rows.parquet")
    for exchange, group in official_rows.groupby("exchange"):
        example = group.loc[group.trade_date.eq(group.trade_date.min()), "source_update_date"].iloc[0]
        lines.append(f"| {exchange} 官方日报 | `trade_date`/`report_date` | unknown | 示例 {example} | unknown | A股 `trade_date`，钟点未指定 | 严格早于预测日 |")
    lines.append("| 新浪 JM 单合约 | `date` | unknown | 无可靠字段 | unknown | A股 `trade_date`，钟点未指定 | 严格早于预测日 |")
    lines += ["",
              f"对齐文件 {len(aligned)} 行，检查结果：`source_trade_date < trade_date` 为 {bool((aligned.source_trade_date < aligned.trade_date).all())}。未改变原有四个 Commodity 特征名称与股票 60 日标签。", "",
              "## 逐项结论", "", "| 既有问题 | 本次措施与结果 | 尚未解决 |", "|---|---|---|"]
    issues = [
        ("DCE 官方接口失败", "保存 2020/2025 官方端点请求与报错，焦煤保持新浪来源", "注册门户 API 或官方历史导出仍未取得"),
        ("SHFE/INE 批量不完整", "按月直接下载官方域名日报，研究期每日可解析", "需要核实官方历史文件是否追溯修订"),
        ("最后交易日缺失", "取得 SHFE/INE 官方历史合约参数，逐合约与日报末行核对；研究期内已到期合约均有核验结果", "JM 无官方逐合约确认；未来合约到期日仍可能调整"),
        ("五次反向切换", "逐日列出双合约量价持仓并比较 A/B/C", "JM 的官方主力状态无法独立核实"),
        ("发布时间未核实", "读取官方 update_date，继续严格前日滞后", "首次发布时间仍 unknown"),
        ("与新浪主连差异", "逐合约和分切换区间做收盘/结算/合约匹配", "新浪主连历史调整算法无法由公开字段完全还原"),
    ]
    for problem, fixed, pending in issues:
        lines.append(f"| {problem} | {fixed} | {pending} |")
    lines += ["", "**正式六商品统一训练：仍有阻塞。** 五个品种已获得完整官方域名日报和历史到期参数；焦煤仍缺官方合约日报及逐合约到期确认。所有来源的首次公开发布时间也未核实，因此继续使用严格前一交易日滞后。本版可作敏感性审计，不能把焦煤标为交易所官方数据。", ""]
    (output / "commodity_rollover_issue_resolution.md").write_text("\n".join(lines))


if __name__ == "__main__":
    print(json.dumps(resolve(), ensure_ascii=False))
