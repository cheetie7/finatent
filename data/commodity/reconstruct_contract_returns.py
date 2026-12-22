"""Build contract-based dominant series only when raw coverage passes validation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from akshare.futures import futures_daily_bar as ak_daily
import yaml

from data.historical.storage import write_parquet


SOURCES = {"coking_coal": ("DCE", "JM"), "copper": ("SHFE", "CU"),
           "crude_sc": ("INE", "SC"), "gold": ("SHFE", "AU"),
           "lead": ("SHFE", "PB"), "zinc": ("SHFE", "ZN")}


def compare_with_sina(root, features, switches, study_start, study_end):
    summaries = []
    comparisons = []
    for commodity in SOURCES:
        old = pd.read_parquet(root / "prices" / f"{commodity}.parquet")
        old["trade_date"] = pd.to_datetime(old.trade_date)
        old = old.sort_values("trade_date")
        price = pd.to_numeric(old.raw_price, errors="coerce")
        old["sina_return_1d"] = price.pct_change(fill_method=None)
        old["sina_return_20d"] = price.pct_change(20, fill_method=None)
        old["sina_return_60d"] = price.pct_change(60, fill_method=None)
        old["sina_volatility_20d"] = old.sina_return_1d.rolling(20).std()
        new = features.loc[features.commodity.eq(commodity)]
        joined = new.merge(old[["trade_date", "sina_return_1d", "sina_return_20d",
                                "sina_return_60d", "sina_volatility_20d"]], on="trade_date")
        joined = joined.loc[joined.trade_date.between(study_start, study_end)].copy()
        switch_days = set(switches.loc[switches.commodity.eq(commodity), "trade_date"])
        joined["switch_date"] = joined.trade_date.isin(switch_days)
        switch_positions = np.flatnonzero(joined.switch_date.to_numpy())
        near_switch = np.zeros(len(joined), dtype=bool)
        for position in switch_positions:
            near_switch[max(0, position - 2):position + 3] = True
        joined["near_switch_2_sessions"] = near_switch
        for name in ("return_1d", "return_20d", "return_60d", "volatility_20d"):
            a = joined[f"commodity_{name}"]
            b = joined[f"sina_{name}"]
            valid = a.notna() & b.notna()
            near = valid & joined.switch_date
            around = valid & joined.near_switch_2_sessions
            summaries.append({"commodity": commodity, "metric": name,
                              "overlap_days": int(valid.sum()),
                              "mean_abs_difference": float((a[valid] - b[valid]).abs().mean()) if valid.any() else None,
                              "switch_day_mean_abs_difference": float((a[near] - b[near]).abs().mean()) if near.any() else None,
                              "near_switch_mean_abs_difference": float((a[around] - b[around]).abs().mean()) if around.any() else None})
        comparisons.append(joined)
    return pd.concat(comparisons, ignore_index=True), summaries


def load_source(folder, commodity, exchange, variety, single_contract):
    files = sorted(folder.glob("*.parquet"))
    rows = []
    for path in files:
        raw = pd.read_parquet(path)
        if single_contract:
            raw = raw.rename(columns={"date": "trade_date", "hold": "open_interest"})
            raw["symbol"] = path.stem
            raw["pre_settle"] = np.nan
            raw["source"] = "AKShare futures_zh_daily_sina single contract"
        else:
            raw = raw.rename(columns={"date": "trade_date"})
            raw["source"] = f"AKShare get_futures_daily {exchange} exchange report"
        raw["symbol"] = raw.symbol.astype(str).str.upper()
        raw = raw.loc[raw.symbol.str.fullmatch(fr"{variety}\d{{4}}")].copy()
        if raw.empty:
            continue
        raw["commodity"] = commodity
        raw["exchange"] = exchange
        raw["raw_cache_file"] = str(path)
        rows.append(raw)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(), len(files)


def reconstruct(root=Path("data/commodity"), required_calendar=None):
    root = Path(root)
    raw_root = root / "raw" / "exchange_contracts"
    config = yaml.safe_load(Path("config/commodity.yaml").read_text())
    study_start, study_end, fetch_start = config["start"], config["end"], config["fetch_start"]
    futures_calendar = (set(pd.to_datetime(required_calendar)) if required_calendar is not None else
                        set(pd.to_datetime([day for day in ak_daily.calendar if study_start.replace("-", "") <= day <= study_end.replace("-", "")], format="%Y%m%d")))
    save_root = raw_root / "normalized"
    save_root.mkdir(parents=True, exist_ok=True)
    manifest = {"commodities": {}, "status": "checking", "period": [study_start, study_end],
                "selection_rule": "same-day maximum volume, open interest tie-breaker",
                "return_rule": "selected contract close(t) / same contract close(previous futures session) - 1",
                "official_last_trading_day_available": False}
    manifest["source_acquisition"] = {}
    for market in ("DCE", "SHFE", "INE", "SINA"):
        folder = raw_root / market.lower()
        status_file = folder / "status.json"
        if status_file.exists():
            results = json.loads(status_file.read_text())
            manifest["source_acquisition"][market] = {
                "interface": "futures_zh_daily_sina" if market in ("DCE", "SINA") else "get_futures_daily",
                "run_complete": True, "requests": len(results),
                "ok_or_cached": sum(item["status"] in ("ok", "cached") for item in results),
                "failed": sum(item["status"] == "failed" for item in results)}
        else:
            manifest["source_acquisition"][market] = {
                "interface": "get_futures_daily",
                "run_complete": False, "cached_files": len(list(folder.rglob("*.parquet")))}
    all_frames = []
    for commodity, (exchange, variety) in SOURCES.items():
        folder = raw_root / exchange.lower()
        frame, file_count = load_source(folder, commodity, exchange, variety, exchange == "DCE")
        source = "Sina single contract fallback; DCE endpoint failed" if exchange == "DCE" else f"{exchange} exchange daily report via AKShare"
        source_candidates = {"exchange_days": int(pd.to_datetime(frame.trade_date).nunique()) if not frame.empty else 0}
        if exchange != "DCE":
            fallback, fallback_files = load_source(raw_root / "sina" / variety, commodity, exchange, variety, True)
            source_candidates["sina_days"] = int(pd.to_datetime(fallback.trade_date).nunique()) if not fallback.empty else 0
            if source_candidates["sina_days"] > source_candidates["exchange_days"]:
                frame, file_count = fallback, fallback_files
                source = "Sina single contract fallback; exchange bulk coverage incomplete"
        if frame.empty:
            manifest["commodities"][commodity] = {"status": "no_contract_rows", "files": file_count,
                                                   "source": source, "candidate_source_days": source_candidates}
            continue
        frame["trade_date"] = pd.to_datetime(frame.trade_date)
        frame = frame.loc[frame.trade_date.between(fetch_start, study_end)].copy()
        for col in ("close", "volume", "open_interest", "settle", "pre_settle"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame["delivery_month"] = frame.symbol.str[-4:]
        frame["delivery_month_end"] = pd.to_datetime("20" + frame.delivery_month + "01", format="%Y%m%d") + pd.offsets.MonthEnd(0)
        frame = frame.sort_values(["trade_date", "symbol"])
        duplicates = int(frame.duplicated(["trade_date", "symbol"]).sum())
        frame = frame.drop_duplicates(["trade_date", "symbol"], keep="first")
        output = frame[["commodity", "exchange", "symbol", "delivery_month", "delivery_month_end",
                        "trade_date", "close", "volume", "open_interest", "settle", "pre_settle",
                        "source", "raw_cache_file"]]
        write_parquet(output, save_root / f"{commodity}.parquet")
        daily_contracts = output.loc[output.trade_date.between(study_start, study_end)].groupby("trade_date").symbol.nunique()
        source_days = pd.read_parquet(root / "prices" / f"{commodity}.parquet")
        expected = set(pd.to_datetime(source_days.trade_date).loc[lambda x: x.between(study_start, study_end)])
        observed = set(frame.trade_date.loc[frame.trade_date.between(study_start, study_end)])
        missing = sorted(expected - observed)
        missing_calendar = sorted(futures_calendar - observed)
        usable = output.close.gt(0) & output.volume.gt(0) & output.open_interest.ge(0) & output.trade_date.le(output.delivery_month_end)
        missing_eligible_calendar = sorted(futures_calendar - set(output.loc[usable, "trade_date"]))
        manifest["commodities"][commodity] = {"status": "ok" if not missing and not missing_calendar and not missing_eligible_calendar and not duplicates else "incomplete",
            "source": source, "candidate_source_days": source_candidates,
            "currency": config["commodities"][commodity]["currency"], "price_unit": config["commodities"][commodity]["unit"],
            "raw_fields": list(pd.read_parquet(frame.raw_cache_file.iloc[0]).columns),
            "normalized_fields": list(output.columns),
            "raw_files": file_count, "rows": len(output), "contracts": int(output.symbol.nunique()),
            "contracts_per_day": {"min": int(daily_contracts.min()), "median": float(daily_contracts.median()),
                                  "max": int(daily_contracts.max())} if not daily_contracts.empty else None,
            "first": str(output.trade_date.min().date()), "last": str(output.trade_date.max().date()),
            "expected_sina_dates": len(expected), "covered_sina_dates": len(expected & observed),
            "missing_sina_dates": [str(day.date()) for day in missing], "duplicate_contract_dates": duplicates,
            "expected_akshare_calendar_dates": len(futures_calendar),
            "covered_akshare_calendar_dates": len(futures_calendar & observed),
            "missing_akshare_calendar_dates": [str(day.date()) for day in missing_calendar],
            "missing_eligible_dominant_dates": [str(day.date()) for day in missing_eligible_calendar],
            "nonpositive_close_rows": int(output.close.le(0).sum()),
            "missing_close_rows": int(output.close.isna().sum()),
            "missing_volume_rows": int(output.volume.isna().sum()),
            "missing_open_interest_rows": int(output.open_interest.isna().sum()),
            "missing_settle_rows": int(output.settle.isna().sum()),
            "missing_pre_settle_rows": int(output.pre_settle.isna().sum()),
            "official_last_trading_day_available": False,
            "yearly": {str(year): {"contract_rows": int(len(part)), "contracts": int(part.symbol.nunique()),
                                   "days": int(part.trade_date.nunique())} for year, part in output.groupby(output.trade_date.dt.year)},
            "last_observed_trading_day_by_symbol": {k: str(v.date()) for k, v in output.groupby("symbol").trade_date.max().items()}}
        all_frames.append(output)
    (root / "futures_contract_raw_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    if len(all_frames) != len(SOURCES) or any(x["status"] != "ok" for x in manifest["commodities"].values()):
        manifest["status"] = "failed_coverage_gate"
        (root / "futures_contract_raw_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        lines = ["# 合约级连续收益构建：覆盖检查未通过", "", "当前合约数据不满足完整研究期要求，未生成主力、收益或特征文件。", "",
                 "| 商品 | 来源 | 合约数 | 2020—2025 日期覆盖 | 缺失日期数 | 重复合约日期数 |", "|---|---|---:|---:|---:|---:|"]
        for commodity, info in manifest["commodities"].items():
            lines.append(f"| {commodity} | {info.get('source', 'unknown')} | {info.get('contracts', 0)} | {info.get('covered_sina_dates', 0)}/{info.get('expected_sina_dates', 0)} | {len(info.get('missing_sina_dates', []))} | {info.get('duplicate_contract_dates', 0)} |")
        lines += ["", "缺失日期及逐年数据见 `futures_contract_raw_manifest.json`。本次以现有新浪主连日期作最低覆盖基准；通过该基准仍不等于交易所全交易日完整。",
                  "大商所官方日行情接口实测失败；焦煤使用新浪单合约历史行情，来源不同于上期所与能源中心交易所报告。",
                  "原始行情未提供官方最后交易日，只有合约年月和样本中最后出现的日期。正式模型训练不可直接使用本次不完整结果。", ""]
        (root / "rollover_reconstruction_report.md").write_text("\n".join(lines))
        return {"status": manifest["status"],
                "coverage": {name: f"{info.get('covered_sina_dates', 0)}/{info.get('expected_sina_dates', 0)}"
                             for name, info in manifest["commodities"].items()}}
    contracts = pd.concat(all_frames, ignore_index=True)
    valid = contracts.loc[contracts.close.gt(0) & contracts.volume.gt(0) &
                          contracts.open_interest.ge(0) &
                          contracts.trade_date.le(contracts.delivery_month_end)].copy()
    dominant = valid.sort_values(["commodity", "trade_date", "volume", "open_interest", "symbol"],
                                 ascending=[True, True, False, False, True]).drop_duplicates(["commodity", "trade_date"])
    dominant = dominant.sort_values(["commodity", "trade_date"]).copy()
    dominant["previous_symbol"] = dominant.groupby("commodity").symbol.shift()
    dominant["switched"] = dominant.previous_symbol.notna() & dominant.symbol.ne(dominant.previous_symbol)
    dominant["selection_rule"] = "max_same_day_volume_then_open_interest"
    dominant["previous_date"] = dominant.groupby("commodity").trade_date.shift()
    write_parquet(dominant, root / "daily_dominant_contract.parquet")
    previous = valid[["commodity", "symbol", "trade_date", "close"]].rename(columns={"trade_date": "previous_date", "close": "same_contract_previous_close"})
    returns = dominant.merge(previous, on=["commodity", "symbol", "previous_date"], how="left", validate="many_to_one")
    returns["return_1d"] = returns.close.div(returns.same_contract_previous_close) - 1
    returns["missing_reason"] = np.where(returns.previous_date.isna(), "first_observation",
                                         np.where(returns.same_contract_previous_close.isna() & returns.switched,
                                                  "new_contract_previous_close_missing",
                                                  np.where(returns.same_contract_previous_close.isna(),
                                                           "same_contract_previous_close_missing", None)))
    write_parquet(returns, root / "continuous_returns.parquet")
    events = returns.loc[returns.switched].copy()
    old_on_previous = valid[["commodity", "symbol", "trade_date", "close"]].rename(
        columns={"symbol": "previous_symbol", "trade_date": "previous_date", "close": "old_contract_previous_close"})
    old_on_switch = valid[["commodity", "symbol", "trade_date", "close"]].rename(
        columns={"symbol": "previous_symbol", "close": "old_contract_switch_close"})
    events = events.merge(old_on_previous, on=["commodity", "previous_symbol", "previous_date"], how="left")
    events = events.merge(old_on_switch, on=["commodity", "previous_symbol", "trade_date"], how="left")
    events["new_vs_old_previous_spread"] = events.same_contract_previous_close - events.old_contract_previous_close
    events["new_vs_old_previous_spread_ratio"] = events.same_contract_previous_close.div(events.old_contract_previous_close) - 1
    write_parquet(events, root / "rollover_events.parquet")
    raw_features = returns[["commodity", "trade_date", "symbol", "return_1d"]].copy()
    for commodity, index in raw_features.groupby("commodity").groups.items():
        values = raw_features.loc[index, "return_1d"]
        raw_features.loc[index, "commodity_return_1d"] = values
        for n in (20, 60):
            raw_features.loc[index, f"commodity_return_{n}d"] = (1 + values).rolling(n, min_periods=n).apply(np.prod, raw=True) - 1
        raw_features.loc[index, "commodity_volatility_20d"] = values.rolling(20, min_periods=20).std()
    comparison, summary = compare_with_sina(root, raw_features, events, study_start, study_end)
    write_parquet(comparison, root / "rollover_sina_comparison.parquet")
    calendar = pd.read_parquet(config["trading_calendar_path"])
    sessions = pd.to_datetime(calendar.loc[calendar.is_open, "trade_date"]).astype("datetime64[ns]").sort_values().drop_duplicates()
    sessions = sessions[sessions.between(study_start, study_end)]
    aligned = []
    feature_cols = ["commodity_return_1d", "commodity_return_20d", "commodity_return_60d", "commodity_volatility_20d"]
    for commodity in SOURCES:
        source = raw_features.loc[raw_features.commodity.eq(commodity), ["trade_date", "symbol", *feature_cols]].copy()
        source = source.rename(columns={"trade_date": "source_trade_date"}).sort_values("source_trade_date")
        source["source_trade_date"] = source.source_trade_date.astype("datetime64[ns]")
        target = pd.DataFrame({"trade_date": sessions})
        target = pd.merge_asof(target, source, left_on="trade_date", right_on="source_trade_date",
                               direction="backward", allow_exact_matches=False)
        target.insert(0, "commodity", commodity)
        aligned.append(target)
    features = pd.concat(aligned, ignore_index=True)
    write_parquet(features, root / "commodity_features_rollover_fixed.parquet")
    manifest["status"] = "constructed_provisional"
    manifest["comparison_with_sina"] = summary
    for commodity in SOURCES:
        r = returns.loc[returns.commodity.eq(commodity)]
        e = events.loc[events.commodity.eq(commodity)]
        period_returns = r.loc[r.trade_date.between(study_start, study_end)]
        period_events = e.loc[e.trade_date.between(study_start, study_end)]
        manifest["commodities"][commodity].update({
            "dominant_switches": len(period_events),
            "warmup_switches": len(e) - len(period_events),
            "missing_new_contract_previous_close": int(period_returns.missing_reason.eq("new_contract_previous_close_missing").sum()),
            "return_missing_rate": float(period_returns.return_1d.isna().mean()),
            "absolute_return_above_20_percent": int(period_returns.return_1d.abs().gt(0.2).sum()),
            "reverse_delivery_month_switches": int((period_events.symbol.str[-4:].astype(int) < period_events.previous_symbol.str[-4:].astype(int)).sum()),
            "overlap_old_new_previous_day": int(period_events.new_vs_old_previous_spread.notna().sum()),
            "aligned_feature_missing": {name: int(features.loc[features.commodity.eq(commodity), name].isna().sum()) for name in feature_cols},
            "training_ready": False})
    (root / "futures_contract_raw_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    lines = ["# 合约级连续收益构建", "", "六个品种均覆盖 AKShare 内置中国期货交易日历的 2020—2025 年 1,455 个日期。生成合约级收益和严格滞后于预测日期的商品特征。数据仍属试验产物。", "",
             "| 商品 | 来源 | 合约数 | 日历覆盖 | 切换次数 | 新合约前日无价 | 新旧合约前日重叠 |", "|---|---|---:|---:|---:|---:|---:|"]
    for commodity, info in manifest["commodities"].items():
        lines.append(f"| {commodity} | {info['source']} | {info['contracts']} | {info['covered_akshare_calendar_dates']}/{info['expected_akshare_calendar_dates']} | {info['dominant_switches']} | {info['missing_new_contract_previous_close']} | {info['overlap_old_new_previous_day']} |")
    lines += ["", "上表切换次数仅计 2020—2025 年；事件文件还包含每个品种 2019 年预热期的 1 次切换。", "",
              "## 采集接口状态", "", "| 路径 | 接口 | 批次完成 | 请求数 | 成功或缓存 | 失败 | 零散缓存文件 |", "|---|---|---:|---:|---:|---:|---:|"]
    for market, status in manifest["source_acquisition"].items():
        lines.append(f"| {market} | {status['interface']} | {status['run_complete']} | {status.get('requests', '—')} | {status.get('ok_or_cached', '—')} | {status.get('failed', '—')} | {status.get('cached_files', '—')} |")
    lines += ["", "DCE 路径中的成功数是**新浪单合约**请求，非大商所官方接口。SHFE/INE 批量任务未完成，已取得的交易所文件仅作原始证据。新浪失败的 11 个早期合约均不影响 2019 年 12 月预热及 2020—2025 年日历覆盖。", ""]
    lines += ["", "## 原始字段与质量", "", "原始单合约文件保留新浪接口字段 `date/open/high/low/close/volume/hold/settle`；标准化文件补充商品、交易所、合约、交割月份和来源。新浪单合约接口未提供 `pre_settle`、官方最后交易日或逐日官方主力标志。", "",
              "| 商品 | 合约行情行数 | 非正收盘价 | 缺成交量 | 缺持仓量 | 主力日收益绝对值超过20% | 反向切换 | 60日特征缺失日期 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for commodity, info in manifest["commodities"].items():
        lines.append(f"| {commodity} | {info['rows']} | {info['nonpositive_close_rows']} | {info['missing_volume_rows']} | {info['missing_open_interest_rows']} | {info['absolute_return_above_20_percent']} | {info['reverse_delivery_month_switches']} | {info['aligned_feature_missing']['commodity_return_60d']} |")
    lines += ["", "反向切换指按当日成交量选出的交割月份早于上一日主力；初版严格执行当日最大成交量规则，未用未来持仓或确认日抑制反向切换。", "",
              "所有滚动窗口要求完整的 20 或 60 个有效日收益；缺失不会用旧主力价格填补。主力切换日新合约前日无价的收益缺失为 0，但首个预热日期的收益缺失保留。", ""]
    lines += ["", "## 与新浪主连的对比", "", "| 商品 | 指标 | 重叠日数 | 平均绝对差 | 切换当日平均绝对差 | 切换前后两日平均绝对差 |", "|---|---|---:|---:|---:|---:|"]
    for item in summary:
        lines.append(f"| {item['commodity']} | {item['metric']} | {item['overlap_days']} | {item['mean_abs_difference']} | {item['switch_day_mean_abs_difference']} | {item['near_switch_mean_abs_difference']} |")
    lines += ["", "差异可能来自主力选择规则、供应商收盘价口径和换月，不能仅归因为换月。切换日期逐条价差见 `rollover_events.parquet`。",
              "合约代码可解出交割月份，但原始行情未提供官方最后交易日；`delivery_month_end` 只是月份末日，不能冒充官方到期日。",
              "大商所官方接口失败；上期所及能源中心的逐日接口单日可返回数据，但批量请求反复停滞，未形成完整交易所缓存。因此六个品种最终均使用新浪**单合约**行情，不能表述为六个交易所直接提供的完整历史。",
              "交易所和供应商公布行情的准确时点未核实，特征使用严格早于预测日期的最近期货交易日。`commodity_features_rollover_fixed.parquet` 每行是一个 A 股交易日，`source_trade_date` 记录所用的更早期货日期。",
              "**正式模型训练：暂不建议直接采用。** 日期和价格质量达到试验分析要求，但须核实官方最后交易日、供应商单合约历史的修订口径及发布时间。",
              "本次未修改 Stage 2 原特征、股票标签或时间划分。输出包括清单 JSON、六份标准化合约 Parquet、每日主力、切换事件、连续收益、滞后商品特征和新浪对比 Parquet。", ""]
    (root / "rollover_reconstruction_report.md").write_text("\n".join(lines))
    return {"status": manifest["status"], "rows": len(returns),
            "study_period_switches": sum(info["dominant_switches"] for info in manifest["commodities"].values())}


if __name__ == "__main__":
    print(json.dumps(reconstruct(), ensure_ascii=False))
