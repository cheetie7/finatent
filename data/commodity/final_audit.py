"""Inspect generated Stage 2 files, branch tensors and train-only scaling."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from torch.utils.data import DataLoader

from data.commodity.dataset import CommodityRankingDataset
from data.commodity.preprocessing import TrainOnlyScaler

FEATURE_META = {
    "commodity_return_1d": ("prices.raw_price", "lagged price pct_change(1)"),
    "commodity_return_20d": ("prices.raw_price", "lagged price pct_change(20)"),
    "commodity_return_60d": ("prices.raw_price", "lagged price pct_change(60)"),
    "commodity_volatility_20d": ("prices.raw_price", "rolling std of 1d return"),
    "stock_return_1d": ("stock_daily_bar.close;stock_adjust_factor.backward_factor", "adjusted close pct_change(1)"),
    "stock_return_20d": ("stock_daily_bar.close;stock_adjust_factor.backward_factor", "adjusted close pct_change(20)"),
    "stock_return_60d": ("stock_daily_bar.close;stock_adjust_factor.backward_factor", "adjusted close pct_change(60)"),
    "stock_volatility_20d": ("stock_daily_bar.close;stock_adjust_factor.backward_factor", "rolling std of 1d return"),
    "log_amount": ("stock_daily_bar.amount_cny", "log1p(amount)"),
    "turnover": ("stock_daily_bar.turnover", "direct"),
    "pb_mrq": ("stock_daily_valuation.pb_mrq", "direct"),
    "pe_ttm": ("stock_daily_valuation.pe_ttm", "direct"),
    "ps_ttm": ("stock_daily_valuation.ps_ttm", "direct"),
    "pcf_ncf_ttm": ("stock_daily_valuation.pcf_ncf_ttm", "direct"),
    "roe_pit": ("financial_statements.roe", "latest available_from asof"),
    "roic_pit": ("financial_statements.roic", "latest available_from asof"),
    "gross_margin_pit": ("financial_statements.gross_margin", "latest available_from asof"),
    "net_margin_pit": ("financial_statements.net_income_parent_ytd_cny,revenue_ytd_cny", "same-report YTD ratio asof"),
    "debt_ratio_pit": ("balance_sheet.TOTAL_LIABILITIES,TOTAL_ASSETS", "same-report ratio asof"),
    "current_ratio_pit": ("balance_sheet.TOTAL_CURRENT_ASSETS,TOTAL_CURRENT_LIAB", "same-report ratio asof"),
}


def run(root=Path("data/commodity/stage2_initial")):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if set(FEATURE_META) != set(manifest["feature_order"]):
        raise ValueError("Feature source manifest does not match generated features")
    features = pd.read_parquet(root / "features.parquet")
    labels = pd.read_parquet(root / "labels.parquet")
    inventory = []
    for path in sorted(root.rglob("*.parquet")):
        table = pq.read_table(path)
        frame = table.to_pandas()
        dates = pd.to_datetime(frame.trade_date) if "trade_date" in frame else None
        key = [c for c in ("ticker", "commodity", "trade_date") if c in frame]
        inventory.append({"file": str(path), "rows": len(frame),
                          "fields": {f.name: str(f.type) for f in table.schema},
                          "first": str(dates.min().date()) if dates is not None else None,
                          "last": str(dates.max().date()) if dates is not None else None,
                          "missing_rate": {c: float(frame[c].isna().mean()) for c in frame},
                          "duplicate_keys": int(frame.duplicated(key).sum()) if len(key) == 3 else None})
    groups = CommodityRankingDataset.BRANCH_COLUMNS
    commodity_fields = list(groups["commodity"])
    shared = features.groupby(["commodity", "trade_date"])[commodity_fields].nunique(dropna=False)
    commodity_mismatch_dates = int(shared.gt(1).any(axis=1).sum())
    if commodity_mismatch_dates:
        raise ValueError("Stocks sharing a commodity/date have different commodity inputs")
    stock_fields = list(groups["stock"] + groups["fundamental"] + groups["factor"])
    stock_shared = features.groupby(["ticker", "trade_date"])[stock_fields].nunique(dropna=False)
    stock_mismatch_dates = int(stock_shared.gt(1).any(axis=1).sum())
    if stock_mismatch_dates:
        raise ValueError("One stock/date has different stock-specific inputs across commodities")
    keys = ["ticker", "commodity", "trade_date"]
    if features.duplicated(keys).any() or labels.duplicated(keys).any():
        raise ValueError("Duplicate feature or label key")
    pre = root / "preprocessing"
    pre.mkdir(exist_ok=True)
    commodity_results = []
    loader_results = []
    scaler_results = []
    for commodity in sorted(labels.commodity.unique()):
        own = features.loc[features.commodity.eq(commodity)]
        own_labels = labels.loc[labels.commodity.eq(commodity)]
        start, end = manifest["split_bounds"]["train"]
        scaler = TrainOnlyScaler.fit(own, manifest["feature_order"], start, end)
        path = pre / f"{commodity}_scaler.json"
        scaler.save(path)
        loaded = TrainOnlyScaler.load(path)
        raw = own[manifest["feature_order"]].to_numpy(dtype=np.float32)
        mask = np.isfinite(raw)
        scaled, preserved = loaded.transform(raw, mask)
        if not np.array_equal(mask, preserved) or not np.isfinite(scaled).all():
            raise ValueError(f"Scaler mask/nonfinite failure: {commodity}")
        count = mask.sum(axis=0)
        mean_before = np.divide(np.where(mask, raw, 0).sum(axis=0), count,
                                out=np.zeros(len(count), dtype=float), where=count > 0)
        scaler_results.append({"commodity": commodity, "train_end": loaded.train_end,
                               "saved_file": str(path), "mean_before": mean_before.tolist(),
                               "mean_after_all_dates": np.mean(scaled, axis=0).tolist(),
                               "train_fit_mean": loaded.mean.tolist(), "train_fit_scale": loaded.scale.tolist()})
        split_stats = {}
        for split in manifest["split_bounds"]:
            ds = CommodityRankingDataset(root=root, commodity=commodity, split=split)
            if len(ds):
                first = ds[0]
                matched = own_labels.loc[own_labels.ticker.eq(first["ticker"]) &
                                         own_labels.trade_date.eq(pd.Timestamp(first["trade_date"])) &
                                         own_labels.split.eq(split)]
                if len(matched) != 1 or not np.isclose(first["return_60d"].item(), matched.return_60d.iloc[0]):
                    raise ValueError("Dataset target/key mismatch")
            batch = next(iter(DataLoader(ds, batch_size=8, shuffle=False))) if len(ds) else None
            checks = {}
            if batch is not None:
                for branch in groups:
                    tensor, branch_mask = batch[f"{branch}_x"], batch[f"{branch}_mask"]
                    checks[branch] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                                      "mask_shape": list(branch_mask.shape),
                                      "nan": int(tensor.isnan().sum()), "inf": int(tensor.isinf().sum())}
                if set(batch["commodity"]) != {commodity}:
                    raise ValueError("Commodity mixed within DataLoader")
            loader_results.append({"commodity": commodity, "split": split,
                                   "valid_samples": len(ds), "batch": checks})
            per_day = pd.Series([row[4] for row in ds.samples]).value_counts()
            label_rows = int(own_labels.split.eq(split).sum())
            split_stats[split] = {"dataset_samples": len(ds),
                                  "label_rows": label_rows,
                                  "joint_valid_rate": len(ds) / label_rows if label_rows else None,
                                  "valid_prediction_dates": int(len(per_day)),
                                  "valid_stocks": int(len({row[0] for row in ds.samples})),
                                  "mean_stocks_per_date": float(per_day.mean()) if len(per_day) else None,
                                  "top1_date_rate": float(per_day.ge(1).mean()) if len(per_day) else None,
                                  "top3_date_rate": float(per_day.ge(3).mean()) if len(per_day) else None,
                                  "top5_date_rate": float(per_day.ge(5).mean()) if len(per_day) else None}
        branch_missing = {name: {col: float(own[col].isna().mean()) for col in cols}
                          for name, cols in groups.items()}
        commodity_results.append({"commodity": commodity,
                                  "mapped_stocks": int(own.ticker.nunique()),
                                  "prediction_dates": int(own_labels.trade_date.nunique()),
                                  "mean_stocks_per_label_date": float(own_labels.groupby("trade_date").ticker.nunique().mean()),
                                  "branch_missing_rate": branch_missing,
                                  "splits": split_stats})
    report = {"files": inventory, "feature_groups": {k: list(v) for k, v in groups.items()},
              "feature_sources": {key: {"source": value[0], "calculation": value[1]}
                                  for key, value in FEATURE_META.items()},
              "commodity_same_date_mismatch_count": commodity_mismatch_dates,
              "stock_same_date_mismatch_count": stock_mismatch_dates,
              "commodity_results": commodity_results, "dataloader": loader_results,
              "scaler": scaler_results,
              "stage3_ready": False,
              "open_issues": ["Fundamental branch is a single latest-report snapshot, not a quarterly sequence",
                              "Commodity futures main-contract rolls are not adjusted",
                              "2024 producer mapping backfilled historically and not PIT verified",
                              "Commodity release timestamps are unknown; inputs shifted one market session",
                              "Scaler is independent; Dataset does not yet apply it automatically"]}
    (root / "final_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    lines = ["# Stage 2 Final Audit", "", f"Parquet 文件：{len(inventory)}；商品数据集：{len(commodity_results)}。",
             "| 商品 | 股票 | 有效日期 | Train Dataset | Validation Dataset | Test Dataset |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for item in commodity_results:
        splits = item["splits"]
        lines.append(f"| {item['commodity']} | {item['mapped_stocks']} | {item['prediction_dates']} | {splits['train']['dataset_samples']} | {splits['validation']['dataset_samples']} | {splits['test']['dataset_samples']} |")
    lines += ["", "## 实际特征来源", "", "| 特征 | 来源 | 计算 |", "| --- | --- | --- |"]
    lines += [f"| {name} | {source} | {method} |" for name, (source, method) in FEATURE_META.items()]
    lines += ["", "四类分支实际维度：Commodity [60,4]；Stock [60,6]；Factor [4]；Fundamental [6]。批次 shape、dtype、NaN、Inf、mask、文件字段及缺失率见 JSON。",
              "Fundamental 当前为最新披露财报快照；累计财务数据未构造单季度序列。量化因子只有估值倍数，未包含完整传统因子库。",
              "Scaler 仅在 Train 日期拟合并存盘，Validation/Test 复用同一参数；标签保持原始收益。", "",
              "## 尚未解决", ""]
    lines += [f"- {issue}" for issue in report["open_issues"]]
    (root / "final_audit.md").write_text("\n".join(lines) + "\n")
    return {"files": len(inventory), "commodities": len(commodity_results),
            "stage3_ready": report["stage3_ready"]}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
