"""PyTorch dataset for one commodity and one time split."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class CommodityRankingDataset(Dataset):
    BRANCH_COLUMNS = {
        "commodity": ("commodity_return_1d", "commodity_return_20d", "commodity_return_60d", "commodity_volatility_20d"),
        "stock": ("stock_return_1d", "stock_return_20d", "stock_return_60d", "stock_volatility_20d", "log_amount", "turnover"),
        "factor": ("pb_mrq", "pe_ttm", "ps_ttm", "pcf_ncf_ttm"),
        "fundamental": ("roe_pit", "roic_pit", "gross_margin_pit", "net_margin_pit", "debt_ratio_pit", "current_ratio_pit"),
    }
    def __init__(self, root="data/commodity/stage2_initial", commodity="gold", split="train", window=60,
                 factor_version="v1", factor_root=None):
        root = Path(root)
        manifest = json.loads((root / "manifest.json").read_text())
        if factor_version not in ("v1", "v2"):
            raise ValueError("Unknown Factor version")
        self.branch_columns = dict(self.BRANCH_COLUMNS)
        self.columns = list(manifest["feature_order"])
        self.factor_version = factor_version
        if factor_version == "v2":
            from data.commodity.factor_v2_preprocessing import FactorV2Preprocessor

            factor_root = Path(factor_root) if factor_root is not None else root.parent / "factor_v2"
            factor_manifest = json.loads((factor_root / "factor_feature_manifest.json").read_text())
            factor_columns = tuple(factor_manifest["factor_columns"])
            self.branch_columns["factor"] = factor_columns
            self.columns = [c for c in self.columns if c not in self.BRANCH_COLUMNS["factor"]] + list(factor_columns)
            self.factor_scaler = FactorV2Preprocessor.load(factor_root / "factor_v2_scaler.json")
            if self.factor_scaler.columns != list(factor_columns):
                raise ValueError("Factor V2 scaler and manifest columns differ")
        if sorted(sum((list(v) for v in self.branch_columns.values()), [])) != sorted(self.columns):
            raise ValueError("Feature manifest differs from Dataset branches")
        self.commodity = commodity
        self.split = split
        if split not in manifest["split_bounds"] or window < 1:
            raise ValueError("Unknown split or invalid window")
        features = pd.read_parquet(root / "features.parquet")
        labels = pd.read_parquet(root / "labels.parquet")
        features = features.loc[features.commodity.eq(commodity)]
        labels = labels.loc[labels.commodity.eq(commodity) & labels.split.eq(split)]
        if factor_version == "v2":
            v2 = pd.read_parquet(factor_root / "factor_features_v2.parquet")
            if v2.duplicated(["ticker", "trade_date"]).any():
                raise ValueError("Duplicate Factor V2 stock/date")
            features = features.drop(columns=list(self.BRANCH_COLUMNS["factor"])).merge(
                v2, on=["ticker", "trade_date"], how="left", validate="many_to_one", indicator=True)
            if features.loc[features.active, "_merge"].ne("both").any():
                raise ValueError("Factor V2 row missing for an active Stage 2 feature key")
            features = features.drop(columns="_merge")
        self.samples = []
        self.groups = {}
        required = self.columns[:8] if factor_version == "v1" else self.branch_columns["stock"]
        required_indices = [self.columns.index(column) for column in required]
        for ticker, group in features.groupby("ticker"):
            group = group.sort_values("trade_date").reset_index(drop=True)
            dates = pd.DatetimeIndex(pd.to_datetime(group.trade_date))
            if dates.has_duplicates:
                raise ValueError(f"Duplicate feature date: {ticker}")
            raw = group[self.columns].to_numpy(dtype=np.float32)
            mask = np.isfinite(raw)
            values = np.where(mask, raw, 0).astype(np.float32)
            if factor_version == "v2":
                indices = [self.columns.index(column) for column in factor_columns]
                transformed, factor_mask = self.factor_scaler.transform(raw[:, indices], mask[:, indices])
                values[:, indices] = transformed
                mask[:, indices] = factor_mask
            active = group.active.to_numpy(dtype=bool)
            self.groups[ticker] = (values, mask, dates)
            for label in labels.loc[labels.ticker.eq(ticker)].itertuples(index=False):
                pos = dates.get_indexer([pd.Timestamp(label.trade_date)])[0]
                first = pos - window + 1
                if first < 0 or not active[first:pos + 1].all():
                    continue
                if not mask[first:pos + 1][:, required_indices].all():
                    continue
                self.samples.append((ticker, first, pos + 1, float(label.return_60d),
                                     str(label.trade_date), str(label.target_end_date)))
        self.samples.sort(key=lambda row: (row[4], row[0]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ticker, first, end, target, date, target_end = self.samples[index]
        values, mask, _ = self.groups[ticker]
        result = {"features": torch.from_numpy(values[first:end].copy()),
                "feature_mask": torch.from_numpy(mask[first:end].copy()),
                "return_60d": torch.tensor(target, dtype=torch.float32),
                "ticker": ticker, "commodity": self.commodity,
                "trade_date": date, "target_end_date": target_end}
        for branch, columns in self.branch_columns.items():
            indices = [self.columns.index(column) for column in columns]
            selection = slice(first, end) if branch in ("commodity", "stock") else end - 1
            result[f"{branch}_x"] = torch.from_numpy(values[selection][:, indices].copy() if isinstance(selection, slice)
                                                    else values[selection, indices].copy())
            result[f"{branch}_mask"] = torch.from_numpy(mask[selection][:, indices].copy() if isinstance(selection, slice)
                                                       else mask[selection, indices].copy())
        return result
