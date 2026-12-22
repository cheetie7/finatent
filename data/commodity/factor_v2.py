"""Build a separate, point-in-time Factor V2 from the local stock inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from torch.utils.data import DataLoader

from data.commodity.dataset import CommodityRankingDataset
from data.commodity.factor_v2_preprocessing import FactorV2Preprocessor
from data.historical.storage import write_parquet


FACTOR_SPECS = {
    "pb_mrq": ("stock_daily_valuation.pb_mrq", "PB MRQ, positive only"),
    "pe_ttm": ("stock_daily_valuation.pe_ttm", "PE TTM, positive only"),
    "ps_ttm": ("stock_daily_valuation.ps_ttm", "PS TTM, positive only"),
    "pcf_ncf_ttm": ("stock_daily_valuation.pcf_ncf_ttm", "PCF TTM, positive only"),
    "momentum_120d": ("stock_daily_bar.close;stock_adjust_factor.backward_factor", "adjusted_close[t]/adjusted_close[t-120]-1"),
    "reversal_5d": ("stock_daily_bar.close;stock_adjust_factor.backward_factor", "-(adjusted_close[t]/adjusted_close[t-5]-1)"),
    "momentum_12_1": ("stock_daily_bar.close;stock_adjust_factor.backward_factor", "adjusted_close[t-20]/adjusted_close[t-252]-1"),
    "amihud_20d": ("stock_daily_bar.amount_cny;adjusted_close", "log1p(1e9 * mean_20(abs(return_1d)/amount_CNY))"),
    "average_turnover_20d": ("stock_daily_bar.turnover", "mean_20(turnover_fraction)"),
    "turnover_volatility_20d": ("stock_daily_bar.turnover", "std_20(turnover_fraction)"),
    "volatility_60d": ("adjusted_close", "std_60(return_1d)"),
    "volatility_120d": ("adjusted_close", "std_120(return_1d)"),
}
FACTOR_COLUMNS = tuple(FACTOR_SPECS)
UNAVAILABLE = {
    "log_market_cap": "No verified historical total share count. Balance-sheet SHARE_CAPITAL is currency, not shares; old pilot market cap is a different universe.",
    "log_float_market_cap": "No historical free-float shares or float market capitalization for this universe.",
    "ev_ebitda": "No historical EV and no complete PIT depreciation/amortization series for EBITDA.",
    "dividend_yield": "No historical cash-dividend/ex-date series with verified availability.",
    "beta_60d": "No complete, verified CSI 300 or CSI All-Share daily index series in the commodity input data.",
    "beta_120d": "No complete, verified CSI 300 or CSI All-Share daily index series in the commodity input data.",
}


def _numeric(frame, column):
    return pd.to_numeric(frame[column], errors="coerce")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _factor_for_stock(bar, value, adjustment, sessions):
    bar = bar.set_index("trade_date").reindex(sessions)
    # The vendor does not provide first-publication timestamps for daily valuations.
    # The previous A-share session is the latest valuation admitted at decision date t.
    value = value.set_index("trade_date").reindex(sessions).shift(1)
    adjustment = adjustment.sort_values("effective_date").set_index("effective_date")
    factor = _numeric(adjustment, "backward_factor").reindex(sessions, method="ffill")
    price = (_numeric(bar, "close") * factor).where(bar.trade_status.eq(1))
    daily_return = price.pct_change(fill_method=None)
    amount = _numeric(bar, "amount_cny").where(lambda s: s > 0)
    turnover = _numeric(bar, "turnover").where(lambda s: s > 0)
    output = pd.DataFrame(index=sessions)
    for column in ("pb_mrq", "pe_ttm", "ps_ttm", "pcf_ncf_ttm"):
        output[column] = _numeric(value, column).where(lambda s: s > 0)
    output["momentum_120d"] = price.div(price.shift(120)) - 1
    output["reversal_5d"] = -(price.div(price.shift(5)) - 1)
    output["momentum_12_1"] = price.shift(20).div(price.shift(252)) - 1
    illiq = daily_return.abs().div(amount).replace([np.inf, -np.inf], np.nan)
    output["amihud_20d"] = np.log1p(1e9 * illiq.rolling(20, min_periods=20).mean())
    output["average_turnover_20d"] = turnover.rolling(20, min_periods=20).mean()
    output["turnover_volatility_20d"] = turnover.rolling(20, min_periods=20).std()
    output["volatility_60d"] = daily_return.rolling(60, min_periods=60).std()
    output["volatility_120d"] = daily_return.rolling(120, min_periods=120).std()
    output["ticker"] = bar.ticker.dropna().iloc[0] if bar.ticker.notna().any() else None
    output["trade_date"] = sessions
    return output.loc[bar.ticker.notna()].reset_index(drop=True)


def _coverage(frame, field, valid=None):
    present = pd.to_numeric(frame[field], errors="coerce").notna()
    if valid is not None:
        present &= valid
    return {"rows": int(len(frame)), "valid_rows": int(present.sum()),
            "coverage": float(present.mean()) if len(frame) else 0.0,
            "missing_rate": float((~present).mean()) if len(frame) else 1.0}


def _write_availability(path, raw, factor, date_bounds):
    bar, val, adjustment, balance, income = raw
    field_rows = [
        ("PE TTM", "BaoStock", "stock_daily_valuation.pe_ttm", val, "pe_ttm", True),
        ("PB MRQ", "BaoStock", "stock_daily_valuation.pb_mrq", val, "pb_mrq", True),
        ("PS TTM", "BaoStock", "stock_daily_valuation.ps_ttm", val, "ps_ttm", True),
        ("PCF TTM", "BaoStock", "stock_daily_valuation.pcf_ncf_ttm", val, "pcf_ncf_ttm", True),
        ("复权价格原价", "BaoStock", "stock_daily_bar.close", bar, "close", True),
        ("历史成交额 CNY", "BaoStock", "stock_daily_bar.amount_cny", bar, "amount_cny", True),
        ("历史换手率 fraction", "BaoStock", "stock_daily_bar.turnover", bar, "turnover", True),
        ("后复权因子事件", "BaoStock", "stock_adjust_factor.backward_factor", adjustment, "backward_factor", True),
        ("资产负债表股本金额", "Eastmoney", "balance_sheet.SHARE_CAPITAL", balance, "SHARE_CAPITAL", True),
    ]
    lines = ["# Factor V2 数据可行性", "", f"研究日期：{date_bounds[0]} 至 {date_bounds[1]}。以下覆盖按实际原始表行计；因子覆盖另见最终报告。",
             "", "| 数据 | 来源 | 原始字段 | 有效/总行 | 覆盖率 | PIT 判断 |", "|---|---|---|---:|---:|---|"]
    for name, source, field_name, table, field, positive in field_rows:
        stats = _coverage(table, field, _numeric(table, field).gt(0) if positive else None)
        pit = ("当日收盘后使用；首次发布时间未核实" if table is bar else
               "V2 中滞后一 A 股交易日使用；历史修订未核实" if table is val else
               "按事件生效日" if table is adjustment else
               "仅 available_from 已到达的财报可用；字段是金额，不是股数")
        lines.append(f"| {name} | {source} | `{field_name}` | {stats['valid_rows']}/{stats['rows']} | {stats['coverage']:.2%} | {pit} |")
    lines += ["", "| 缺失数据 | 实际情况 |", "|---|---|"]
    for name, reason in [
        ("历史总市值", UNAVAILABLE["log_market_cap"]), ("历史流通市值", UNAVAILABLE["log_float_market_cap"]),
        ("历史总股本", "无直接股数表；SHARE_CAPITAL 是货币金额，不能默认面值 1 元"),
        ("历史流通股本", "无直接字段；不能从当前流通股本回填"),
        ("历史市场指数", UNAVAILABLE["beta_60d"]), ("EV/EBITDA", UNAVAILABLE["ev_ebitda"]),
        ("股息率", UNAVAILABLE["dividend_yield"]),
    ]:
        lines.append(f"| {name} | {reason} |")
    lines += ["", "## 候选因子", "", "| 因子 | 来源 | 公式 | 历史覆盖率 | PIT/状态 |", "|---|---|---|---:|---|"]
    for column, (source, formula) in FACTOR_SPECS.items():
        stats = _coverage(factor, column)
        pit = "前一交易日估值；历史修订未知" if column in ("pb_mrq", "pe_ttm", "ps_ttm", "pcf_ncf_ttm") else "仅使用当日及以前行情"
        lines.append(f"| {column} | `{source}` | {formula} | {stats['coverage']:.2%} | 可构造；{pit} |")
    for column, reason in UNAVAILABLE.items():
        lines.append(f"| {column} | 缺原始字段 | — | 0% | 暂不实现：{reason} |")
    lines += ["", "本项目的 Commodity 股票输入目录没有完整的市场指数日线；旧试点市值数据只覆盖另一批股票，不能用于本股票池。",
              "现有 balance_sheet 与 income_statement 的 available_from 有历史披露门控，但没有足够字段据此可靠构建 EV/EBITDA 或分红收益率。", ""]
    path.write_text("\n".join(lines))


def build(config_path="config/commodity.yaml"):
    cfg = yaml.safe_load(Path(config_path).read_text())
    root = Path(cfg["data_dir"])
    source = root / "stock_inputs"
    output = root / "factor_v2"
    output.mkdir(exist_ok=True)
    frozen_files = [root / "stage2_initial" / name for name in ("features.parquet", "labels.parquet", "manifest.json")]
    frozen_files += [root / "issue_resolution" / name for name in
                     ("commodity_features_rollover_fixed.parquet", "continuous_returns.parquet")]
    frozen_before = {str(path): _sha256(path) for path in frozen_files}
    raw = [pd.read_parquet(source / f"{name}.parquet") for name in
           ("stock_daily_bar", "stock_daily_valuation", "stock_adjust_factor", "balance_sheet", "income_statement")]
    bar, value, adjustment, balance, income = raw
    for frame, date_col in ((bar, "trade_date"), (value, "trade_date"), (adjustment, "effective_date")):
        frame[date_col] = pd.to_datetime(frame[date_col])
        if frame.duplicated(["ticker", date_col]).any():
            raise ValueError(f"Duplicate source key: {date_col}")
    calendar = pd.read_parquet(cfg["trading_calendar_path"])
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open, "trade_date"]).sort_values().unique())
    sessions = sessions[(sessions >= pd.Timestamp(cfg["fetch_start"])) & (sessions <= pd.Timestamp(cfg["end"]))]
    frames = []
    for ticker, stock_bar in bar.groupby("ticker"):
        frames.append(_factor_for_stock(stock_bar.copy(), value.loc[value.ticker.eq(ticker)].copy(),
                                        adjustment.loc[adjustment.ticker.eq(ticker)].copy(), sessions))
    factors = pd.concat(frames, ignore_index=True)
    factors = factors.loc[factors.trade_date.between(cfg["start"], cfg["end"])].copy()
    if factors.duplicated(["ticker", "trade_date"]).any():
        raise ValueError("Duplicate factor key")
    study_bars = bar.loc[bar.trade_date.between(cfg["start"], cfg["end"])]
    study_values = value.loc[value.trade_date.between(cfg["start"], cfg["end"])]
    study_factors = adjustment.loc[adjustment.effective_date.le(pd.Timestamp(cfg["end"]))]
    _write_availability(output / "factor_data_availability.md",
                        (study_bars, study_values, study_factors, balance, income), factors,
                        (cfg["start"], cfg["end"]))
    write_parquet(factors, output / "factor_features_v2.parquet")
    train_start, train_end = cfg["stage2_splits"]["train"]
    scaler = FactorV2Preprocessor.fit(factors, FACTOR_COLUMNS, train_start, train_end)
    scaler.save(output / "factor_v2_scaler.json")
    (output / "factor_feature_manifest.json").write_text(json.dumps(
        {"version": "factor_v2", "factor_columns": list(FACTOR_COLUMNS)}, indent=2))
    old_root = root / "stage2_initial"
    old_manifest = json.loads((old_root / "manifest.json").read_text())
    old = pd.read_parquet(old_root / "features.parquet", columns=["ticker", "trade_date", "active", "stock_return_1d", "stock_return_20d", "stock_return_60d", "stock_volatility_20d", "log_amount", "turnover"])
    joined = old.merge(factors, on=["ticker", "trade_date"], how="left", validate="many_to_one", indicator=True)
    if joined.loc[joined.active, "_merge"].ne("both").any():
        raise ValueError("Factor V2 missing for an active Stage 2 stock/date")
    per_commodity = []
    loading = []
    for commodity in sorted(old_manifest["labels_by_commodity"]):
        own = pd.read_parquet(old_root / "features.parquet", columns=["ticker", "commodity", "trade_date"])
        own = own.loc[own.commodity.eq(commodity)].merge(factors, on=["ticker", "trade_date"], how="left", validate="many_to_one")
        record = {"commodity": commodity, "mapped_stocks": int(own.ticker.nunique()),
                  "missing_rate": {column: float(own[column].isna().mean()) for column in FACTOR_COLUMNS}, "splits": {}}
        for split in cfg["stage2_splits"]:
            ds = CommodityRankingDataset(root=old_root, commodity=commodity, split=split,
                                         factor_version="v2", factor_root=output)
            record["splits"][split] = {"valid_samples": len(ds),
                                         "valid_stocks": len({s[0] for s in ds.samples}),
                                         "valid_dates": len({s[4] for s in ds.samples})}
            if len(ds):
                batch = next(iter(DataLoader(ds, batch_size=8, shuffle=False)))
                loading.append({"commodity": commodity, "split": split,
                                "factor_shape": list(batch["factor_x"].shape),
                                "factor_mask_shape": list(batch["factor_mask"].shape),
                                "nan": int(batch["factor_x"].isnan().sum()),
                                "inf": int(batch["factor_x"].isinf().sum())})
        per_commodity.append(record)
    corr = {}
    for factor_col in FACTOR_COLUMNS:
        corr[factor_col] = {stock_col: float(joined[[factor_col, stock_col]].corr().iloc[0, 1])
                            if joined[[factor_col, stock_col]].dropna().shape[0] >= 2 else None
                            for stock_col in ("stock_return_1d", "stock_return_20d", "stock_return_60d", "stock_volatility_20d", "log_amount", "turnover")}
    coverage = {column: _coverage(factors, column) for column in FACTOR_COLUMNS}
    factor_raw = factors[list(FACTOR_COLUMNS)].to_numpy(dtype=np.float64)
    factor_scaled, factor_mask = scaler.transform(factor_raw)
    train_rows = factors.trade_date.between(train_start, train_end).to_numpy()
    train_scaled = factor_scaled[train_rows]
    train_mask = factor_mask[train_rows]
    train_means = [float(train_scaled[train_mask[:, i], i].mean()) if train_mask[:, i].any() else None
                   for i in range(len(FACTOR_COLUMNS))]
    if not np.isfinite(factor_scaled).all() or not np.array_equal(factor_mask, np.isfinite(factor_raw)):
        raise ValueError("Factor V2 scaling did not preserve the missing mask")
    if any(value is not None and abs(value) > 1e-5 for value in train_means):
        raise ValueError("Factor V2 train scaling is not centered")
    preprocessing_check = {"fit_rows": int(train_rows.sum()), "fit_latest_date": str(factors.trade_date[train_rows].max().date()),
                           "fit_end": train_end, "train_scaled_mean": dict(zip(FACTOR_COLUMNS, train_means)),
                           "mask_preserved": True, "scaled_nonfinite": 0,
                           "clipped_observations_by_feature": {column: int((np.isfinite(factor_raw[:, i]) &
                               ((factor_raw[:, i] < scaler.lower[i]) | (factor_raw[:, i] > scaler.upper[i]))).sum())
                               for i, column in enumerate(FACTOR_COLUMNS)}}
    frozen_after = {str(path): _sha256(path) for path in frozen_files}
    if frozen_after != frozen_before:
        raise ValueError("Frozen Stage 2 or Commodity artifact changed")
    manifest = {"version": "factor_v2", "factor_columns": list(FACTOR_COLUMNS), "sources_and_formulas": FACTOR_SPECS,
                "unavailable": UNAVAILABLE, "feature_rows": len(factors), "stocks": int(factors.ticker.nunique()),
                "date_start": str(factors.trade_date.min().date()), "date_end": str(factors.trade_date.max().date()),
                "feature_coverage": coverage, "preprocessing": "factor_v2_scaler.json; train-only 0.5/99.5 percentile clipping then z-score",
                "train_bounds": [train_start, train_end], "stage2_manifest": str(old_root / "manifest.json"),
                "stage2_labels": str(old_root / "labels.parquet"), "per_commodity": per_commodity,
                "loader_checks": loading, "stock_correlations": corr, "exact_stock_duplicates": [],
                "preprocessing_check": preprocessing_check,
                "frozen_artifact_sha256": frozen_after, "frozen_artifacts_unchanged": True,
                "valuation_publication_time": "unknown; prior A-share session used", "market_data_decision": "A-share close of trade_date"}
    (output / "factor_feature_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False))
    lines = ["# Factor V2", "", f"{len(factors)} 条唯一股票日因子记录，{factors.ticker.nunique()} 只股票，{factors.trade_date.min().date()} 至 {factors.trade_date.max().date()}。",
             "Stage 2 初版 features、labels、manifest 及 Commodity 连续收益与四特征文件在本次运行前后 SHA-256 相同。",
             "预测时点设为 A 股当日收盘后。价格、成交额和换手率使用当日收盘记录；BaoStock 估值额外滞后一 A 股交易日。历史修订/首次发布时间仍未知，故估值严格 PIT 仍待供应商验证。",
             "", "## 因子", "", "| 因子 | 来源及计算 | 有效覆盖 |", "|---|---|---:|"]
    for col, (src, method) in FACTOR_SPECS.items():
        lines.append(f"| {col} | `{src}`；{method} | {coverage[col]['coverage']:.2%} |")
    lines += ["", "## 未能可靠构造", ""]
    lines += [f"- {col}: {why}" for col, why in UNAVAILABLE.items()]
    lines += ["", "## 与 Stock 去重", "", "完全相同特征：无。Factor 未重复 1/20/60 日收益、20 日波动、当日 log_amount 或当日 turnover。",
              "相关系数按唯一股票日期计算，避免多商品关联重复计数。完整矩阵在 `factor_feature_manifest.json` 的 `stock_correlations`。", "",
              "| Factor | 最相关 Stock 特征 | Pearson r |", "|---|---|---:|"]
    for col in FACTOR_COLUMNS:
        candidates = [(k, v) for k, v in corr[col].items() if v is not None]
        if candidates:
            stock_col, coefficient = max(candidates, key=lambda item: abs(item[1]))
            lines.append(f"| {col} | {stock_col} | {coefficient:.3f} |")
    lines += ["", "## Dataset 与预处理", "", "Factor V1 保持默认；Factor V2 需显式 `factor_version='v2'`。可选因子缺失仅保留 mask，不删除标签样本。",
              "Train 日期拟合每列 0.5%/99.5% 截尾及均值标准差，Validation/Test 复用同一文件；收益标签保持原尺度。",
              f"拟合使用 {preprocessing_check['fit_rows']} 个唯一股票日记录，末日 {preprocessing_check['fit_latest_date']}；Train 变换后各有效列均值误差不超过 1e-5，mask 保持一致。",
              f"Factor 张量维度为 [{len(FACTOR_COLUMNS)}]，完整特征张量维度为 [{len(old_manifest['feature_order'])-4+len(FACTOR_COLUMNS)}]。", "",
              "| 商品 | 关联股票 | Train | Validation | Test |", "|---|---:|---:|---:|---:|"]
    for rec in per_commodity:
        ss = rec["splits"]
        lines.append(f"| {rec['commodity']} | {rec['mapped_stocks']} | {ss['train']['valid_samples']} | {ss['validation']['valid_samples']} | {ss['test']['valid_samples']} |")
    lines += ["", "## 各商品因子缺失率", "", "| 商品 | " + " | ".join(FACTOR_COLUMNS) + " |",
              "|---|" + "---:|" * len(FACTOR_COLUMNS)]
    for rec in per_commodity:
        lines.append("| " + rec["commodity"] + " | " + " | ".join(f"{rec['missing_rate'][c]:.1%}" for c in FACTOR_COLUMNS) + " |")
    lines += ["", "批次 shape、mask、NaN/Inf 及各商品各分割有效日期和股票数见 JSON。", "",
              "## 尚未解决", "", "- 历史总/流通股本及市值、股息事件、EV/EBITDA 原始资料不足，相关因子未添加。",
              "- 市场指数日线不可用，Beta 未添加。",
              "- BaoStock 历史估值的首次发布时间和历史修订策略未核实，四项估值因子暂不能宣称严格 PIT。",
              "- 原有业务映射及其他分支的既有风险未因 Factor V2 消除。", ""]
    (output / "factor_v2_report.md").write_text("\n".join(lines))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/commodity.yaml")
    args = parser.parse_args()
    result = build(args.config)
    print(json.dumps({"rows": result["feature_rows"], "factors": len(result["factor_columns"]),
                      "stocks": result["stocks"]}, ensure_ascii=False))
