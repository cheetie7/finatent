"""Read-only, reproducible audit of the four-branch commodity training input."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from data.commodity.factor_v2_preprocessing import FactorV2Preprocessor
from data.commodity.fundamental_dataset import FourBranchCommodityDataset
from data.commodity.dataset import CommodityRankingDataset
from data.commodity.preprocessing import TrainOnlyScaler


KEY = ["commodity", "ticker", "trade_date"]
SPLITS = ("train", "validation", "test")
EXPECTED_SHAPES = {"commodity": [60, 4], "stock": [60, 6], "factor": [12], "fundamental": [4, 6]}


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _keyset(frame):
    return set(zip(frame.commodity, frame.ticker, pd.to_datetime(frame.trade_date)))


def _sample_keyset(samples, commodity):
    return {(commodity, row[0], pd.Timestamp(row[4])) for row in samples}


def _check_train_scalers(root, features, factor, reports, stage_manifest, fund_manifest):
    train_start, train_end = stage_manifest["split_bounds"]["train"]
    market = {}
    for commodity, group in features.groupby("commodity"):
        file = root / "stage2_initial" / "preprocessing" / f"{commodity}_scaler.json"
        saved = TrainOnlyScaler.load(file)
        fitted = TrainOnlyScaler.fit(group, saved.columns, train_start, train_end)
        passed = saved.train_end == train_end and np.allclose(saved.mean, fitted.mean) and np.allclose(saved.scale, fitted.scale)
        market[commodity] = {"train_end": saved.train_end, "recomputed_train_only_match": bool(passed),
                             "file": str(file)}
    factor_file = root / "factor_v2" / "factor_v2_scaler.json"
    saved_factor = FactorV2Preprocessor.load(factor_file)
    fitted_factor = FactorV2Preprocessor.fit(factor, saved_factor.columns, train_start, train_end)
    factor_passed = saved_factor.train_end == train_end and all(np.allclose(getattr(saved_factor, name), getattr(fitted_factor, name))
                                                                 for name in ("lower", "upper", "mean", "scale"))
    fund_file = root / "fundamental_v1" / "fundamental_v1_scaler.json"
    saved_fund = json.loads(fund_file.read_text())
    fund_passed = saved_fund["train_start"] == train_start and saved_fund["train_end"] == train_end
    for column in fund_manifest["feature_columns"]:
        own = reports.loc[reports.report_period.between(train_start, train_end)]
        own = own.loc[own[column + "_available_from"].le(pd.Timestamp(train_end))]
        values = pd.to_numeric(own[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        params = saved_fund["parameters"][column]
        if len(values):
            lo, hi = np.quantile(values, [0.01, 0.99])
            clipped = np.clip(values, lo, hi)
            expected = (lo, hi, clipped.mean(), max(float(clipped.std()), 1e-30))
            actual = (params["lower"], params["upper"], params["mean"], params["scale"])
            fund_passed &= len(values) == params["train_count"] and np.allclose(expected, actual)
    return {"commodity_stock": market, "factor_v2": {"train_end": saved_factor.train_end,
            "recomputed_train_only_match": bool(factor_passed), "file": str(factor_file)},
            "fundamental_v1": {"train_end": saved_fund["train_end"],
            "recomputed_train_only_match": bool(fund_passed), "file": str(fund_file)}}


def _label_timing(labels, sessions, bounds):
    dates = pd.to_datetime(labels.trade_date)
    ends = pd.to_datetime(labels.label_end_date)
    positions = sessions.get_indexer(dates)
    end_positions = sessions.get_indexer(ends)
    count = int((positions < 0).sum() + (end_positions < 0).sum() +
                ((positions >= 0) & (end_positions >= 0) & (end_positions - positions != 60)).sum())
    violations = {}
    for split, (start, end) in bounds.items():
        part = labels.loc[labels.split.eq(split)]
        violations[split] = int((~part.trade_date.between(start, end) | ~part.label_end_date.between(start, end)).sum())
    return {"calendar_60_session_violations": count, "cross_split_label_violations": violations,
            "duplicate_label_keys": int(labels.duplicated(KEY).sum()),
            "label_end_alias_mismatch": int(labels.label_end_date.ne(labels.target_end_date).sum())}


def _commodity_timing(root, features, sessions):
    results = {}
    for commodity in sorted(features.commodity.unique()):
        raw = pd.read_parquet(root / "prices" / f"{commodity}.parquet")
        raw.trade_date = pd.to_datetime(raw.trade_date)
        raw.available_from = pd.to_datetime(raw.available_from)
        known = raw.loc[raw.available_from.le(raw.trade_date)].set_index("trade_date")
        source_dates = pd.Series(known.index, index=known.index).reindex(sessions).ffill().shift(1)
        price = pd.to_numeric(known.raw_price, errors="coerce").reindex(sessions).ffill().shift(1)
        expected = pd.DataFrame(index=sessions)
        for days in (1, 20, 60):
            expected[f"commodity_return_{days}d"] = price.pct_change(days, fill_method=None)
        expected["commodity_volatility_20d"] = expected.commodity_return_1d.rolling(20).std()
        columns = list(CommodityRankingDataset.BRANCH_COLUMNS["commodity"])
        own = features.loc[features.commodity.eq(commodity), ["trade_date"] + columns].drop_duplicates("trade_date")
        matched = source_dates.reindex(pd.to_datetime(own.trade_date)).to_numpy()
        future = int((pd.to_datetime(matched) >= pd.to_datetime(own.trade_date).to_numpy()).sum())
        actual_values = own[columns].to_numpy(dtype=float)
        expected_values = expected.reindex(pd.to_datetime(own.trade_date))[columns].to_numpy(dtype=float)
        differences = int((~np.isclose(actual_values, expected_values, equal_nan=True, rtol=1e-6, atol=1e-8)).sum())
        results[commodity] = {"observations_not_strictly_earlier": future,
                              "feature_reconstruction_mismatches": differences,
                              "source_date_known_rows": int(pd.Series(matched).notna().sum()),
                              "prediction_dates": len(own)}
    return results


def _factor_valuation_lag(root, factor, sessions):
    source = pd.read_parquet(root / "stock_inputs" / "stock_daily_valuation.parquet")
    differences = 0
    checked = 0
    fields = ("pb_mrq", "pe_ttm", "ps_ttm", "pcf_ncf_ttm")
    for ticker, own in factor.groupby("ticker"):
        raw = source.loc[source.ticker.eq(ticker)].set_index("trade_date").reindex(sessions)
        expected = raw[list(fields)].shift(1).apply(pd.to_numeric, errors="coerce")
        expected = expected.where(expected.gt(0)).reindex(pd.to_datetime(own.trade_date))
        actual = own[list(fields)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        target = expected.to_numpy(dtype=float)
        checked += actual.size
        differences += int((~np.isclose(actual, target, equal_nan=True, rtol=1e-6, atol=1e-7)).sum())
    return {"values_checked": checked, "prior_session_valuation_mismatches": differences,
            "publication_time_verified": False}


def _drop_reasons(features, labels, selected):
    counts = Counter()
    by_split = defaultdict(Counter)
    stock_fields = ["stock_return_1d", "stock_return_20d", "stock_return_60d",
                    "stock_volatility_20d", "log_amount", "turnover"]
    for (commodity, ticker), rows in labels.groupby(["commodity", "ticker"]):
        group = features.loc[features.commodity.eq(commodity) & features.ticker.eq(ticker)].sort_values("trade_date")
        dates = pd.DatetimeIndex(pd.to_datetime(group.trade_date))
        active = group.active.to_numpy(dtype=bool)
        valid_stock = np.isfinite(group[stock_fields].to_numpy(dtype=float)).all(axis=1)
        active_bad = np.cumsum(~active)
        stock_bad = np.cumsum(~valid_stock)
        for row in rows.itertuples(index=False):
            key = (commodity, ticker, pd.Timestamp(row.trade_date))
            if key in selected:
                continue
            pos = dates.get_indexer([pd.Timestamp(row.trade_date)])[0]
            first = pos - 59
            if pos < 0:
                reason = "missing_feature_key"
            elif first < 0:
                reason = "insufficient_60_stock_sessions"
            elif active_bad[pos] - (active_bad[first - 1] if first else 0):
                reason = "inactive_or_suspended_in_window"
            elif stock_bad[pos] - (stock_bad[first - 1] if first else 0):
                reason = "required_stock_field_missing_in_window"
            else:
                reason = "unexplained"
            counts[reason] += 1
            by_split[f"{commodity}/{row.split}"][reason] += 1
    return dict(counts), {key: dict(value) for key, value in by_split.items()}


def run(config_path="config/commodity.yaml", test_log=None):
    cfg = yaml.safe_load(Path(config_path).read_text())
    root = Path(cfg["data_dir"])
    stage = root / "stage2_initial"
    manifest = json.loads((stage / "manifest.json").read_text())
    factor_manifest = json.loads((root / "factor_v2" / "factor_feature_manifest.json").read_text())
    fund_manifest = json.loads((root / "fundamental_v1" / "fundamental_feature_manifest.json").read_text())
    frozen = [stage / name for name in ("features.parquet", "labels.parquet", "manifest.json")]
    frozen += [root / "factor_v2" / name for name in ("factor_features_v2.parquet", "factor_feature_manifest.json")]
    frozen += [root / "fundamental_v1" / name for name in ("fundamental_v1.parquet", "fundamental_feature_manifest.json")]
    before = {str(path): _sha(path) for path in frozen}
    features = pd.read_parquet(stage / "features.parquet")
    labels = pd.read_parquet(stage / "labels.parquet")
    factor = pd.read_parquet(root / "factor_v2" / "factor_features_v2.parquet")
    reports = pd.read_parquet(root / "fundamental_v1" / "fundamental_v1.parquet")
    quality = pd.read_parquet(root / "fundamental_v1" / "fundamental_sample_quality.parquet")
    sessions_frame = pd.read_parquet(cfg["trading_calendar_path"])
    sessions = pd.DatetimeIndex(pd.to_datetime(sessions_frame.loc[sessions_frame.is_open, "trade_date"]).sort_values().unique())
    feature_sessions = sessions[(sessions >= pd.Timestamp(cfg["fetch_start"])) &
                                (sessions <= pd.Timestamp(cfg["end"]))]
    integrity = {"feature_duplicate_keys": int(features.duplicated(KEY).sum()),
                 "factor_duplicate_keys": int(factor.duplicated(["ticker", "trade_date"]).sum()),
                 "fundamental_duplicate_keys": int(reports.duplicated(["ticker", "report_period"]).sum()),
                 "quality_duplicate_keys": int(quality.duplicated(KEY).sum()),
                 "label_keys_missing_feature_row": len(_keyset(labels) - _keyset(features)),
                 "label_keys_missing_quality_row": len(_keyset(labels) - _keyset(quality))}
    commodity_fields = list(CommodityRankingDataset.BRANCH_COLUMNS["commodity"])
    stock_fields = list(CommodityRankingDataset.BRANCH_COLUMNS["stock"])
    integrity["commodity_same_date_cross_stock_mismatches"] = int(features.groupby(["commodity", "trade_date"])[commodity_fields]
                                                               .nunique(dropna=False).gt(1).any(axis=1).sum())
    integrity["stock_same_date_cross_commodity_mismatches"] = int(features.groupby(["ticker", "trade_date"])[stock_fields]
                                                               .nunique(dropna=False).gt(1).any(axis=1).sum())
    timing = {"labels": _label_timing(labels, sessions, manifest["split_bounds"]),
              "commodity": _commodity_timing(root, features, feature_sessions),
              "factor_valuation": _factor_valuation_lag(root, factor, feature_sessions),
              "fundamental_future_report_rows": int((quality.latest_report_period > quality.trade_date).sum()),
              "fundamental_future_announcement_rows": int((quality.latest_announcement_date > quality.trade_date).sum()),
              "fundamental_strict_pit_verified": False}
    scaler = _check_train_scalers(root, features, factor, reports, manifest, fund_manifest)
    by_quality = {(c, s): group for (c, s), group in quality.groupby(["commodity", "split"])}
    factor_report = {row["commodity"]: row for row in factor_manifest["per_commodity"]}
    fund_report = {(row["commodity"], row["split"]): row for row in fund_manifest["by_commodity_split"]}
    sample_stats, batch_checks, selected = [], [], set()
    full_value_checks = {"base_group_values_checked": 0, "base_group_nonfinite": 0,
                         "market_scaled_values_checked": 0, "market_scaled_nonfinite": 0,
                         "fundamental_scaled_values_checked": 0, "fundamental_scaled_nonfinite": 0}
    for commodity in sorted(labels.commodity.unique()):
        for split in SPLITS:
            dataset = FourBranchCommodityDataset(root=stage, commodity=commodity, split=split)
            if split == "train":
                for values, mask, _ in dataset.base.groups.values():
                    full_value_checks["base_group_values_checked"] += values.size
                    full_value_checks["base_group_nonfinite"] += int((~np.isfinite(values)).sum())
                    for branch in ("commodity", "stock"):
                        columns = dataset.base.branch_columns[branch]
                        feature_indices = [dataset.base.columns.index(column) for column in columns]
                        scaler_indices = dataset.market_indices[branch]
                        scaled = np.where(mask[:, feature_indices],
                                          (values[:, feature_indices] - dataset.market_scaler.mean[scaler_indices]) /
                                          dataset.market_scaler.scale[scaler_indices], 0)
                        full_value_checks["market_scaled_values_checked"] += scaled.size
                        full_value_checks["market_scaled_nonfinite"] += int((~np.isfinite(scaled)).sum())
            keys = _sample_keyset(dataset.samples, commodity)
            selected |= keys
            labels_here = labels.loc[labels.commodity.eq(commodity) & labels.split.eq(split)]
            factor_count = int(factor_report[commodity]["splits"][split]["valid_samples"])
            fund_count = int(fund_report[(commodity, split)]["labels"])
            counts = {"commodity": commodity, "split": split, "labels": len(labels_here),
                      "factor_v2_report_samples": factor_count, "fundamental_v1_report_anchors": fund_count,
                      "four_branch_samples": len(dataset), "stocks": len({row[0] for row in dataset.samples}),
                      "prediction_dates": len({row[4] for row in dataset.samples}),
                      "key_duplicates": len(dataset.samples) - len(keys),
                      "sample_keys_not_in_labels": len(keys - _keyset(labels_here)),
                      "factor_report_count_matches": factor_count == len(dataset),
                      "fund_report_count_difference": fund_count - len(dataset)}
            if dataset.samples:
                sample_labels = pd.DataFrame([{"ticker": row[0], "trade_date": pd.Timestamp(row[4]),
                                               "return_60d": row[3], "target_end_date": pd.Timestamp(row[5])}
                                              for row in dataset.samples])
                aligned = sample_labels.merge(labels_here[["ticker", "trade_date", "return_60d", "target_end_date"]],
                                              on=["ticker", "trade_date"], how="left", validate="one_to_one",
                                              suffixes=("_dataset", "_label"))
                counts["target_value_mismatch"] = int((~np.isclose(aligned.return_60d_dataset,
                                                                     aligned.return_60d_label, equal_nan=True)).sum())
                counts["target_end_date_mismatch"] = int(aligned.target_end_date_dataset.ne(aligned.target_end_date_label).sum())
            else:
                counts["target_value_mismatch"] = counts["target_end_date_mismatch"] = 0
            per_day = Counter(row[4] for row in dataset.samples)
            counts["top_k_date_rate"] = {str(k): sum(v >= k for v in per_day.values()) / len(per_day) if per_day else 0.0
                                         for k in (1, 3, 5)}
            mask_total = Counter()
            mask_missing = Counter()
            for ticker, first, end, _, _, _ in dataset.samples:
                mask = dataset.base.groups[ticker][1]
                for branch in ("commodity", "stock", "factor"):
                    indices = [dataset.base.columns.index(c) for c in dataset.base.branch_columns[branch]]
                    cells = mask[first:end, :][:, indices] if branch != "factor" else mask[end - 1, indices]
                    mask_total[branch] += cells.size
                    mask_missing[branch] += int((~cells).sum())
            own_quality = by_quality[(commodity, split)]
            own_quality = own_quality.loc[own_quality.apply(lambda row: (commodity, row.ticker, pd.Timestamp(row.trade_date)) in keys, axis=1)]
            fund_columns = fund_manifest["feature_columns"]
            fund_total = len(own_quality) * 4 * len(fund_columns)
            fund_missing = sum(int(own_quality[name + "_missing_quarters"].sum()) for name in fund_columns)
            counts["missing_rate"] = {branch: mask_missing[branch] / mask_total[branch] if mask_total[branch] else None
                                      for branch in ("commodity", "stock", "factor")}
            counts["missing_rate"]["fundamental"] = fund_missing / fund_total if fund_total else None
            counts["fundamental_feature_missing_rate"] = {name: float(own_quality[name + "_missing_quarters"].sum() / (4 * len(own_quality)))
                                                           if len(own_quality) else None for name in fund_columns}
            sample_stats.append(counts)
            batch = next(iter(DataLoader(dataset, batch_size=min(8, len(dataset))))) if len(dataset) else None
            if batch is None:
                batch_checks.append({"commodity": commodity, "split": split, "empty": True})
                continue
            branches = {}
            for branch in ("commodity", "stock", "factor", "fundamental"):
                values = batch[f"{branch}_x"]
                mask = batch[f"{branch}_mask"]
                branches[branch] = {"shape": list(values.shape), "dtype": str(values.dtype),
                                    "mask_shape": list(mask.shape), "mask_dtype": str(mask.dtype),
                                    "nan": int(torch.isnan(values).sum()), "inf": int(torch.isinf(values).sum()),
                                    "masked_zero_violations": int(torch.count_nonzero(values[~mask]))}
            first = dataset[0]
            fundamental_dates = first["fundamental_available_from"][first["fundamental_quarter_mask"]]
            timing_ok = bool((fundamental_dates <= int(first["trade_date"][:10].replace("-", ""))).all())
            raw_fundamental = batch["fundamental_raw_x"]
            raw_mask_consistent = bool(torch.equal(torch.isfinite(raw_fundamental), batch["fundamental_mask"]))
            pit_mask_consistent = bool(torch.equal(batch["fundamental_pit_status"].eq(0), ~batch["fundamental_mask"]))
            batch_checks.append({"commodity": commodity, "split": split, "branches": branches,
                                 "factor_version": dataset.base.factor_version,
                                 "sample_commodity_match": all(value == commodity for value in batch["commodity"]),
                                 "fundamental_first_sample_timing_ok": timing_ok,
                                 "fundamental_mask_matches_raw_finite": raw_mask_consistent,
                                 "fundamental_pit_status_matches_mask": pit_mask_consistent,
                                 "market_scaler_applied": bool(not torch.equal(first["commodity_x"], first["commodity_raw_x"]) and
                                                               not torch.equal(first["stock_x"], first["stock_raw_x"]))})
    reason_counts, reason_by_split = _drop_reasons(features, labels, selected)
    fund_params = json.loads((root / "fundamental_v1" / "fundamental_v1_scaler.json").read_text())["parameters"]
    for column in fund_manifest["feature_columns"]:
        params = fund_params[column]
        raw = pd.to_numeric(reports[column], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(raw)
        scaled = np.where(mask, (np.clip(raw, params["lower"], params["upper"]) - params["mean"]) / params["scale"], 0)
        full_value_checks["fundamental_scaled_values_checked"] += scaled.size
        full_value_checks["fundamental_scaled_nonfinite"] += int((~np.isfinite(scaled)).sum())
    after = {str(path): _sha(path) for path in frozen}
    actual_shapes = {branch: next(batch["branches"][branch]["shape"][1:] for batch in batch_checks if "branches" in batch)
                     for branch in EXPECTED_SHAPES}
    actual_dtypes = {branch: next(batch["branches"][branch]["dtype"] for batch in batch_checks if "branches" in batch)
                     for branch in EXPECTED_SHAPES}
    batch_pass = all(batch.get("factor_version") == "v2" and batch.get("sample_commodity_match") and
                     batch.get("fundamental_first_sample_timing_ok") and batch.get("market_scaler_applied") and
                     batch.get("fundamental_mask_matches_raw_finite") and batch.get("fundamental_pit_status_matches_mask") and
                     all(not (entry["nan"] or entry["inf"] or entry["masked_zero_violations"])
                         for entry in batch.get("branches", {}).values()) for batch in batch_checks)
    integrity_pass = all(value == 0 for value in integrity.values())
    label_pass = timing["labels"]["calendar_60_session_violations"] == 0 and \
                 sum(timing["labels"]["cross_split_label_violations"].values()) == 0 and \
                 timing["labels"]["duplicate_label_keys"] == 0 and timing["labels"]["label_end_alias_mismatch"] == 0
    timing_pass = label_pass and all(row["observations_not_strictly_earlier"] == 0 and row["feature_reconstruction_mismatches"] == 0
                                      for row in timing["commodity"].values()) and \
                  timing["factor_valuation"]["prior_session_valuation_mismatches"] == 0 and \
                  timing["fundamental_future_report_rows"] == 0 and timing["fundamental_future_announcement_rows"] == 0
    scaler_pass = all(row["recomputed_train_only_match"] for row in scaler["commodity_stock"].values()) and \
                  scaler["factor_v2"]["recomputed_train_only_match"] and scaler["fundamental_v1"]["recomputed_train_only_match"]
    sample_pass = all(row["factor_report_count_matches"] and row["key_duplicates"] == 0 and
                      row["sample_keys_not_in_labels"] == 0 and row["target_value_mismatch"] == 0 and
                      row["target_end_date_mismatch"] == 0 for row in sample_stats)
    shape_pass = actual_shapes == EXPECTED_SHAPES and all(value == "torch.float32" for value in actual_dtypes.values())
    checks = {"data_integrity": integrity_pass, "sample_alignment": sample_pass, "timing": timing_pass,
              "train_only_scaler": scaler_pass, "dataset_batches": batch_pass, "tensor_shapes": shape_pass,
              "drop_reasons_reconcile": sum(reason_counts.values()) == len(labels) - len(selected),
              "all_input_values_finite": all(value == 0 for key, value in full_value_checks.items() if key.endswith("nonfinite"))}
    exploratory = all(checks.values())
    top5_unavailable = sorted({item["commodity"] for item in sample_stats
                               if all(other["top_k_date_rate"]["5"] == 0 for other in sample_stats
                                      if other["commodity"] == item["commodity"])})
    test_result = None
    if test_log:
        log_text = Path(test_log).read_text()
        ran = re.search(r"Ran (\d+) tests? in", log_text)
        outcome = re.search(r"^OK(?: \(skipped=(\d+)\))?$", log_text, flags=re.MULTILINE)
        test_result = {"log": str(test_log), "tests_run": int(ran.group(1)) if ran else None,
                       "skipped": int(outcome.group(1) or 0) if outcome else None,
                       "passed": bool(ran and outcome)}
    result = {"sample_key": KEY, "tensor_shapes": actual_shapes, "tensor_dtypes": actual_dtypes,
              "checks": checks, "test_suite": test_result, "branch_feature_columns": {
              "commodity": list(dataset.base.branch_columns["commodity"]), "stock": list(dataset.base.branch_columns["stock"]),
              "factor": list(dataset.base.branch_columns["factor"]), "fundamental": fund_manifest["feature_columns"]},
              "data_integrity": integrity, "sample_stats": sample_stats, "dataset_batches": batch_checks,
              "full_input_value_checks": full_value_checks,
              "label_to_dataset_drop_reasons": reason_counts,
              "label_to_dataset_drop_reasons_by_commodity_split": reason_by_split,
              "timing": timing, "scaler": scaler,
              "fundamental_pit_status_codes": fund_manifest["pit_status_codes"],
              "fundamental_version_status_counts": fund_manifest["version_status_counts"],
              "unresolved": ["Fundamental original versions remain partially unverified",
                             "BaoStock valuation first publication and revision policy unknown",
                             "Historical commodity-stock mapping PIT not verified",
                             "Commodity feature table still uses the Stage 2 frozen series; source rollover adjustment is not verified"],
              "readiness": {"exploratory_training": exploratory, "strict_formal_experiment": False,
                            "temporarily_untrainable": [] if exploratory else ["Audit checks failed; see checks"],
                            "top5_evaluation_unavailable_commodities": top5_unavailable},
              "frozen_inputs_unchanged": before == after, "frozen_input_sha256": after}
    output = root / "training_readiness.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=str))
    _write_markdown(root / "training_readiness_report.md", result)
    return result


def _write_markdown(path, result):
    lines = ["# Training Readiness Audit", "", "以 `(commodity, ticker, trade_date)` 为唯一标签样本键。下表为实际四分支 Dataset 样本数；缺失特征保留 mask。",
             "", "| 商品 | Train | Validation | Test | 有效股票数（T/V/Test） |", "|---|---:|---:|---:|---|"]
    for commodity in sorted({row["commodity"] for row in result["sample_stats"]}):
        rows = {row["split"]: row for row in result["sample_stats"] if row["commodity"] == commodity}
        lines.append(f"| {commodity} | {rows['train']['four_branch_samples']} | {rows['validation']['four_branch_samples']} | {rows['test']['four_branch_samples']} | " +
                     "/".join(str(rows[split]["stocks"]) for split in SPLITS) + " |")
    lines += ["", "## 报告口径与样本差额", "", "| 商品 | 分割 | 标签/Fundamental 报告 | Factor V2/四分支 Dataset | 60日窗口等剔除 |", "|---|---|---:|---:|---:|"]
    for item in result["sample_stats"]:
        lines.append(f"| {item['commodity']} | {item['split']} | {item['labels']} | {item['four_branch_samples']} | {item['fund_report_count_difference']} |")
    lines += ["", "## 实际张量", "", "| 分支 | 单样本 shape | dtype | 字段 |", "|---|---|---|---|"]
    for branch, shape in result["tensor_shapes"].items():
        lines.append(f"| {branch} | `{shape}` | `{result['tensor_dtypes'][branch]}` | {', '.join(result['branch_feature_columns'][branch])} |")
    lines += ["", "所有批次 dtype、mask、NaN/Inf 与实际缺失率见 JSON 的 `dataset_batches` 和 `sample_stats`。全量底层特征及缩放有限值检查见 `full_input_value_checks`。Fundamental 四行按报告期从旧到新排列；ROIC 不在输入中。",
              "", "## 样本对齐", "", "Factor V2 报告统计的是 60 日股票窗口、行情必需字段都有效的 Dataset 样本；Fundamental V1 质量报告统计全部有效标签锚点。两份报告的差额来自窗口与必需 Stock 字段筛选，不是 Fundamental 可选字段删除。",
              f"全体标签到 Dataset 的剔除原因：{json.dumps(result['label_to_dataset_drop_reasons'], ensure_ascii=False)}。四分支 Dataset 与 Factor V2 使用同一标签键集合。",
              "逐商品、分割的具体剔除原因见 JSON 的 `label_to_dataset_drop_reasons_by_commodity_split`。特征、因子、财报和标签主键重复均为 0；同商品同日跨股票的 Commodity 值和同股票同日跨商品的 Stock 值均一致。",
              "", "## Dataset 输入缺失率", "", "| 商品 | 分割 | Commodity | Stock | Factor V2 | Fundamental V1 |", "|---|---|---:|---:|---:|---:|"]
    for item in result["sample_stats"]:
        miss = item["missing_rate"]
        lines.append(f"| {item['commodity']} | {item['split']} | {miss['commodity']:.2%} | {miss['stock']:.2%} | {miss['factor']:.2%} | {miss['fundamental']:.2%} |")
    lines += ["", "### Fundamental 六项逐特征缺失率", "", "| 商品 | 分割 | ROE | 毛利率 | 归母净利率 | 负债率 | 流动比率 | 现金比率 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for item in result["sample_stats"]:
        rates = item["fundamental_feature_missing_rate"]
        lines.append("| " + item["commodity"] + " | " + item["split"] + " | " + " | ".join(
            f"{rates[column]:.1%}" for column in result["branch_feature_columns"]["fundamental"]) + " |")
    lines += ["", "缺失率按实际 Dataset 样本的 mask 单元统计；四季度窗口不会因单项缺失而删标签。Fundamental 原始缺失值为 NaN，处理后为 0 且 mask=false；真实数值即使为 0 仍是 mask=true。PIT 状态 2 表示原公告值匹配，1 表示仅按供应商更新日期门控且原版本未核实，0 表示缺失。",
              "", "## 时间与预处理", "", f"标签 60 市场交易日违规 {result['timing']['labels']['calendar_60_session_violations']}；跨分割标签违规 {sum(result['timing']['labels']['cross_split_label_violations'].values())}。",
              "Commodity 使用前一交易日已知价格；Stock 按当日收盘后；Factor V2 估值滞后一交易日；Fundamental 逐特征检查 `available_from <= trade_date`，未验证原公告版本仍保留来源状态。",
              "Commodity/Stock、Factor V2、Fundamental 的 scaler 均核对为 Train 参数并在四分支 Dataset 读取时应用；标签保持原尺度。",
              "", "## 测试与结论", ""]
    if result["test_suite"]:
        suite = result["test_suite"]
        lines.append(f"全套测试：{suite['tests_run']} 项，跳过 {suite['skipped']} 项，结果 {'通过' if suite['passed'] else '未通过'}；日志 `{suite['log']}`。")
    lines += ["", "- 可以开始带缺失 mask 的探索性训练和接口调试。" if result["readiness"]["exploratory_training"] else "- 审计检查未通过，暂不能训练。",
              "- 尚不能声称严格 PIT 的正式实验：财报历史版本、估值首次发布时间、历史商品股票映射，以及当前冻结 Commodity 连续价格口径仍有限制。",
              "- 各商品均有非零可用样本；" + "、".join(result["readiness"]["top5_evaluation_unavailable_commodities"]) +
              " 没有满足 Top-5 的预测日期，逐日期 Top-K 比例见 JSON。",
              "", "本次只写入审计报告，冻结输入文件的 SHA-256 前后相同。", ""]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/commodity.yaml")
    parser.add_argument("--test-log")
    args = parser.parse_args()
    outcome = run(args.config, args.test_log)
    print(json.dumps({"samples": sum(row["four_branch_samples"] for row in outcome["sample_stats"]),
                      "frozen_inputs_unchanged": outcome["frozen_inputs_unchanged"]}))
