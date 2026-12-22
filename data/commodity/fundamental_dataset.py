"""Quarterly Fundamental V1 overlay on the unchanged Stage 2 ranking dataset."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data.commodity.dataset import CommodityRankingDataset
from data.commodity.preprocessing import TrainOnlyScaler


class FundamentalV1Dataset(Dataset):
    def __init__(self, root="data/commodity/stage2_initial", fundamental_root=None,
                 commodity="gold", split="train", window=60, factor_version="v2"):
        self.base = CommodityRankingDataset(root=root, commodity=commodity, split=split, window=window,
                                            factor_version=factor_version)
        self.samples = self.base.samples
        self.commodity = commodity
        self.split = split
        fundamental_root = Path(fundamental_root) if fundamental_root is not None else Path(root).parent / "fundamental_v1"
        self.manifest = json.loads((fundamental_root / "fundamental_feature_manifest.json").read_text())
        self.columns = list(self.manifest["feature_columns"])
        self.params = json.loads((fundamental_root / "fundamental_v1_scaler.json").read_text())["parameters"]
        frame = pd.read_parquet(fundamental_root / "fundamental_v1.parquet")
        if frame.duplicated(["ticker", "report_period"]).any():
            raise ValueError("Duplicate Fundamental stock/report period")
        self.by_stock = {ticker: {int(row.quarter_id): row for row in group.itertuples(index=False)}
                         for ticker, group in frame.groupby("ticker")}
        old_columns = set(self.base.BRANCH_COLUMNS["fundamental"])
        self.nonfundamental_indices = [index for index, name in enumerate(self.base.columns) if name not in old_columns]

    def __len__(self):
        return len(self.base)

    @staticmethod
    def _date_code(value):
        return int(pd.Timestamp(value).strftime("%Y%m%d")) if pd.notna(value) else 0

    def __getitem__(self, index):
        sample = self.base[index]
        date = pd.Timestamp(sample["trade_date"])
        records = self.by_stock.get(sample["ticker"], {})

        def visible(row, column):
            if row is None:
                return False
            value = getattr(row, column)
            available = getattr(row, column + "_available_from")
            return bool(np.isfinite(value) and pd.notna(available) and pd.Timestamp(available) <= date)

        candidates = [row for row in records.values() if any(visible(row, col) for col in self.columns)]
        latest = max(candidates, key=lambda row: row.quarter_id) if candidates else None
        slots = [records.get(q) for q in range(latest.quarter_id - 3, latest.quarter_id + 1)] if latest else [None] * 4
        raw = np.full((4, len(self.columns)), np.nan, dtype=np.float32)
        values = np.zeros_like(raw)
        mask = np.zeros_like(raw, dtype=bool)
        status = np.zeros_like(raw, dtype=np.int8)
        quarter_mask = np.zeros(4, dtype=bool)
        periods, announcements, availability, age, disclosure_age = [], [], [], [], []
        for quarter, row in enumerate(slots):
            periods.append(self._date_code(row.report_period) if row is not None else 0)
            announcements.append(self._date_code(row.announcement_date) if row is not None else 0)
            age.append((date - pd.Timestamp(row.report_period)).days if row is not None else -1)
            disclosure_age.append((date - pd.Timestamp(row.announcement_date)).days if row is not None and pd.notna(row.announcement_date) else -1)
            known_dates = []
            for index_col, column in enumerate(self.columns):
                if not visible(row, column):
                    continue
                numeric = float(getattr(row, column))
                raw[quarter, index_col] = numeric
                params = self.params[column]
                values[quarter, index_col] = (np.clip(numeric, params["lower"], params["upper"]) - params["mean"]) / params["scale"]
                mask[quarter, index_col] = True
                source_status = getattr(row, column + "_pit_status")
                status[quarter, index_col] = 2 if source_status.startswith("original_pdf") else 1
                known_dates.append(pd.Timestamp(getattr(row, column + "_available_from")))
            quarter_mask[quarter] = mask[quarter].any()
            availability.append(self._date_code(max(known_dates)) if known_dates else 0)
        sample["features"] = sample["features"][:, self.nonfundamental_indices]
        sample["feature_mask"] = sample["feature_mask"][:, self.nonfundamental_indices]
        sample["fundamental_x"] = torch.from_numpy(values)
        sample["fundamental_raw_x"] = torch.from_numpy(raw)
        sample["fundamental_mask"] = torch.from_numpy(mask)
        sample["fundamental_feature_mask"] = sample["fundamental_mask"]
        sample["fundamental_quarter_mask"] = torch.from_numpy(quarter_mask)
        sample["fundamental_pit_status"] = torch.from_numpy(status)
        sample["fundamental_report_period"] = torch.tensor(periods, dtype=torch.int64)
        sample["fundamental_announcement_date"] = torch.tensor(announcements, dtype=torch.int64)
        sample["fundamental_available_from"] = torch.tensor(availability, dtype=torch.int64)
        sample["fundamental_report_age_days"] = torch.tensor(age, dtype=torch.int32)
        sample["fundamental_disclosure_age_days"] = torch.tensor(disclosure_age, dtype=torch.int32)
        sample["fundamental_consecutive_quarters"] = bool(quarter_mask.all())
        return sample


class FourBranchCommodityDataset(FundamentalV1Dataset):
    """Four-branch Dataset with the existing train-fitted market scaler applied."""

    def __init__(self, root="data/commodity/stage2_initial", fundamental_root=None,
                 commodity="gold", split="train", window=60, factor_version="v2"):
        if factor_version != "v2":
            raise ValueError("FourBranchCommodityDataset requires Factor V2")
        super().__init__(root=root, fundamental_root=fundamental_root, commodity=commodity,
                         split=split, window=window, factor_version=factor_version)
        self.market_scaler = TrainOnlyScaler.load(Path(root) / "preprocessing" / f"{commodity}_scaler.json")
        expected_train_end = json.loads((Path(root) / "manifest.json").read_text())["split_bounds"]["train"][1]
        if self.market_scaler.train_end != expected_train_end:
            raise ValueError("Market scaler train boundary differs from Dataset split")
        self.market_indices = {}
        for branch in ("commodity", "stock"):
            columns = self.base.branch_columns[branch]
            self.market_indices[branch] = [self.market_scaler.columns.index(column) for column in columns]
        self.feature_indices = {column: index for index, column in enumerate(
            [self.base.columns[i] for i in self.nonfundamental_indices])}

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        for branch in ("commodity", "stock"):
            key = f"{branch}_x"
            mask_key = f"{branch}_mask"
            raw = sample[key].clone()
            mask = sample[mask_key].numpy()
            indices = self.market_indices[branch]
            mean = self.market_scaler.mean[indices].astype(np.float32)
            scale = self.market_scaler.scale[indices].astype(np.float32)
            scaled = np.where(mask, (raw.numpy() - mean) / scale, 0).astype(np.float32)
            if not np.isfinite(scaled).all():
                raise ValueError(f"Nonfinite scaled {branch} tensor")
            sample[f"{branch}_raw_x"] = raw
            sample[key] = torch.from_numpy(scaled)
            for column_index, column in enumerate(self.base.branch_columns[branch]):
                sample["features"][:, self.feature_indices[column]] = sample[key][:, column_index]
        return sample
