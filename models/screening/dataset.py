"""Load stage-2 scaled observations on the exchange session calendar."""
from collections import Counter
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import yaml


ROOT = Path(__file__).resolve().parents[2]
GROUP_DIMS = {"stock_timeseries": 8, "stock_factors": 20, "industry": 8, "market": 3}
KEYS = ["ts_code", "trade_date", "industry_code"]


def load_config(config):
    if isinstance(config, (str, Path)):
        with Path(config).open() as handle:
            config = yaml.safe_load(handle)
    config = dict(config)
    for key in ("features_path", "labels_path", "splits_path", "manifest_path",
                "calendar_path", "bars_path"):
        path = Path(config[key])
        config[key] = path if path.is_absolute() else ROOT / path
    config["splits"] = {name: [str(day) for day in bounds]
                        for name, bounds in config["splits"].items()}
    return config


def read_table(path):
    frame = pd.read_parquet(path)
    for name in ("trade_date", "target_end_date"):
        if name in frame:
            frame[name] = pd.to_datetime(frame[name])
    return frame


class StockRankingDataset(Dataset):
    def __init__(self, config, split="train"):
        self.config = load_config(config)
        self.split = split
        cfg = self.config
        self.window_length = cfg["window_length"]
        self.manifest = json.loads(cfg["manifest_path"].read_text())
        self.groups = self.manifest["feature_groups"]
        if (cfg["missing_window_policy"] != "skip"
                or cfg["suspension_policy"] != "skip_window"):
            raise ValueError("Supported policies are skip and skip_window")
        if (self.window_length != self.manifest["history_window_sessions"]
                or cfg["prediction_horizon"] != self.manifest["label"]["horizon_sessions"]
                or cfg["splits"] != self.manifest["splits"]):
            raise ValueError("Configuration differs from the stage-2 manifest")
        for group, dimension in GROUP_DIMS.items():
            if len(self.groups[group]) != dimension:
                raise ValueError(f"Invalid feature dimension for {group}")
        columns = [col for group in GROUP_DIMS for col in self.groups[group]]
        if len(set(columns)) != len(columns) or columns != self.manifest["feature_order"]:
            raise ValueError("Invalid manifest feature order")

        features, labels, splits = [read_table(cfg[name + "_path"])
                                    for name in ("features", "labels", "splits")]
        for frame in (features, labels, splits):
            if frame.duplicated(KEYS[:2]).any() or frame[KEYS[:2]].isna().any().any():
                raise ValueError("Duplicate or missing stock-date keys")
        aligned = features[KEYS].merge(labels[KEYS], on=KEYS[:2], suffixes=("", "_label"))
        same = aligned["industry_code"].fillna("") == aligned["industry_code_label"].fillna("")
        if len(aligned) != len(labels) or not same.all():
            raise ValueError("Feature-label industry or anchor mismatch")
        aligned = labels[KEYS].merge(splits[KEYS], on=KEYS[:2], suffixes=("", "_split"))
        if len(aligned) != len(labels) or not (
            aligned["industry_code"].fillna("") == aligned["industry_code_split"].fillna("")
        ).all():
            raise ValueError("Label-split industry or anchor mismatch")
        calendar = read_table(cfg["calendar_path"])
        self.sessions = pd.DatetimeIndex(calendar.loc[calendar["is_open"], "trade_date"].sort_values())
        if self.sessions.has_duplicates or not features["trade_date"].isin(self.sessions).all():
            raise ValueError("Invalid exchange calendar or non-session observations")
        bars = read_table(cfg["bars_path"])
        if bars.duplicated(["ticker", "trade_date"]).any():
            raise ValueError("Duplicate trading status")
        start, end = map(pd.Timestamp, cfg["splits"][split])
        candidates = splits.loc[splits["eligible"] & splits["split"].eq(split)]
        targets = labels.set_index(KEYS[:2])
        self.stocks = {}
        offset = 0
        self.slices = {}
        for group in GROUP_DIMS:
            width = len(self.groups[group])
            self.slices[group] = slice(offset, offset + width)
            offset += width
        self.samples = []
        rejected = Counter()
        counts = Counter()
        for ticker, group in features.groupby("ts_code", sort=True):
            stock = group.set_index("trade_date").reindex(self.sessions)
            values = stock[columns].to_numpy(dtype=np.float32)
            status = bars.loc[bars["ticker"].eq(ticker)].set_index("trade_date")["trade_status"]
            status = status.reindex(self.sessions).eq(1).to_numpy()
            present = self.sessions.isin(group["trade_date"])
            self.stocks[ticker] = values
            for row in candidates.loc[candidates["ts_code"].eq(ticker)].itertuples(index=False):
                target = targets.loc[(ticker, row.trade_date)]
                position = self.sessions.get_loc(row.trade_date)
                expected_end = position + cfg["prediction_horizon"]
                if (not start <= row.trade_date <= end or expected_end >= len(self.sessions)
                        or target["target_end_date"] != self.sessions[expected_end]
                        or not start <= target["target_end_date"] <= end):
                    raise ValueError(f"Invalid target horizon or split boundary: {ticker} {row.trade_date}")
                first = position - self.window_length + 1
                reason = None
                if pd.isna(row.industry_code) or not np.isfinite(np.float32(target["label"])):
                    reason = "missing_target_or_industry"
                elif first < 0 or not present[max(first, 0):position + 1].all():
                    reason = "incomplete_window"
                elif not status[first:position + 1].all():
                    reason = "suspended_or_unknown_status"
                elif not np.isfinite(values[first:position + 1, self.slices["stock_timeseries"]]).all():
                    reason = "nonfinite_sequence"
                elif not np.isfinite(values[position, len(self.groups["stock_timeseries"]):]).all():
                    reason = "nonfinite_anchor_features"
                if reason:
                    rejected[reason] += 1
                    continue
                self.samples.append((ticker, position, float(target["label"]), str(row.industry_code)))
                counts[str(row.industry_code)] += 1
        self.samples.sort(key=lambda item: (self.sessions[item[1]], item[0]))
        self.statistics = {
            "phase2_period_rows": int(splits["period"].eq(split).sum()),
            "phase2_excluded": int((splits["period"].eq(split) & ~splits["eligible"]).sum()),
            "split": split, "stage2_candidates": len(candidates), "valid_samples": len(self.samples),
            "rejected": dict(rejected), "by_industry": dict(sorted(counts.items())),
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ticker, position, label, industry = self.samples[index]
        values = self.stocks[ticker]
        first = position - self.window_length + 1
        return {
            "stock_sequence": torch.from_numpy(values[first:position + 1, self.slices["stock_timeseries"]].copy()),
            "quant_factors": torch.from_numpy(values[position, self.slices["stock_factors"]].copy()),
            "industry_features": torch.from_numpy(values[position, self.slices["industry"]].copy()),
            "market_features": torch.from_numpy(values[position, self.slices["market"]].copy()),
            "label": torch.tensor(label, dtype=torch.float32),
            "ts_code": ticker,
            "trade_date": self.sessions[position].date().isoformat(),
            "industry_code": industry,
        }
