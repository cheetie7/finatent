"""Four-branch Dataset built with strictly dated Fundamental V2 field versions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data.commodity.factor_v2_preprocessing import FactorV2Preprocessor
from data.commodity.preprocessing import TrainOnlyScaler
from data.commodity.fundamental_v1 import FEATURE_COLUMNS, _ratio
from data.commodity.dataset import CommodityRankingDataset

DEFAULT_ROOT = Path("data/commodity/fundamental_v2/dataset")
MULTI_HORIZON_ROOT = DEFAULT_ROOT.parent / "dataset_multi_horizon"
PREDICTION_HORIZONS = (5, 10, 20, 30, 40, 60)
MARKET_COLUMNS = tuple(CommodityRankingDataset.BRANCH_COLUMNS["commodity"] +
                       CommodityRankingDataset.BRANCH_COLUMNS["stock"])
RAW_FIELDS = ("roe", "revenue", "operating_cost", "parent_net_profit", "total_liabilities",
              "total_assets", "current_assets", "current_liabilities", "cash")
COMPONENTS = ((0,), (1, 2), (3, 1), (4, 5), (6, 7), (8, 7))


def fundamental_values(raw):
    """Use the six V1 formulas and denominator/numerator validity checks."""
    roe, revenue, cost, profit, liabilities, assets, current, current_liab, cash = raw
    return np.array([roe, _ratio(revenue-cost, revenue)[0], _ratio(profit, revenue)[0],
                     _ratio(liabilities, assets, True)[0], _ratio(current, current_liab, True)[0],
                     _ratio(cash, current_liab, True)[0]], dtype=np.float64)


def date_code(value):
    if pd.isna(value):
        return 0
    value = pd.Timestamp(value)
    return value.year*10000 + value.month*100 + value.day


def quarter_code(quarter):
    year, position = divmod(quarter-1, 4)
    return date_code(pd.Period(f"{year}Q{position+1}", freq="Q").end_time)


def build_fundamental_windows(anchors, events):
    """Sweep version events in date order. A null revision replaces the prior event."""
    count = len(anchors)
    raw = np.full((count, 4, 6), np.nan, dtype=np.float64)
    periods = np.zeros((count, 4), np.int32)
    available = np.zeros((count, 4, 6), np.int32)
    announced = np.zeros_like(available)
    source_ids = np.full((count, 4, len(RAW_FIELDS)), -1, np.int32)
    event_values = events.value.to_numpy(dtype=np.float64)
    event_available = events.available_from.map(date_code).to_numpy(np.int32)
    event_announced = events.announcement_date.map(date_code).to_numpy(np.int32)
    field_positions = {name: i for i, name in enumerate(RAW_FIELDS)}
    for ticker, group in anchors.groupby("ticker", sort=False):
        records = events.loc[events.ticker.eq(ticker) & events.available_from.notna()].sort_values(
            ["available_from", "announcement_date", "version_id", "field"])
        pending = list(records.itertuples())
        current = {}
        cursor = 0
        latest = None
        for index, anchor in group.sort_values("trade_date").iterrows():
            date = anchor.trade_date
            changed = False
            while cursor < len(pending) and pending[cursor].available_from <= date:
                row = pending[cursor]
                q = row.report_period.year*4 + row.report_period.quarter
                current[(q, field_positions[row.field])] = row.Index
                latest = q if latest is None else max(q, latest)
                cursor += 1
                changed = True
            if latest is None:
                continue
            # Recompute only after a version event, then reuse the same observable state.
            if changed:
                state_raw = np.full((4, 6), np.nan)
                state_periods = np.array([quarter_code(q) for q in range(latest-3, latest+1)], np.int32)
                state_available = np.zeros((4, 6), np.int32)
                state_announced = np.zeros_like(state_available)
                state_sources = np.full((4, len(RAW_FIELDS)), -1, np.int32)
                for slot, q in enumerate(range(latest-3, latest+1)):
                    ids = np.array([current.get((q, f), -1) for f in range(len(RAW_FIELDS))])
                    state_sources[slot] = ids
                    values = np.full(len(RAW_FIELDS), np.nan)
                    values[ids >= 0] = event_values[ids[ids >= 0]]
                    state_raw[slot] = fundamental_values(values)
                    for f, positions in enumerate(COMPONENTS):
                        selected = ids[list(positions)]
                        if np.isfinite(state_raw[slot, f]):
                            assert (selected >= 0).all()
                            state_available[slot, f] = event_available[selected].max()
                            state_announced[slot, f] = event_announced[selected].max()
            raw[index] = state_raw
            periods[index] = state_periods
            available[index] = state_available
            announced[index] = state_announced
            source_ids[index] = state_sources
    return dict(raw=raw, periods=periods, available=available, announced=announced, source_ids=source_ids)


class FundamentalV2Dataset(Dataset):
    """Read a frozen V2 dataset, retaining the four-branch V1 dictionary interface."""
    def __init__(self, root=DEFAULT_ROOT, commodity="gold", split="train", window=60,
                 prediction_horizon=None, sample_mode="common", multi_horizon_root=None):
        self.root = Path(root)
        self.manifest = json.loads((self.root/"manifest.json").read_text())
        if window != 60 or split not in self.manifest["split_bounds"]:
            raise ValueError("V2 supports the frozen 60-session window and defined splits")
        self.commodity, self.split = commodity, split
        self.factor_columns = self.manifest["factor_columns"]
        self.columns = list(MARKET_COLUMNS) + self.factor_columns
        # Calls without a horizon keep the historical 60-day Dataset's exact sample set.
        if prediction_horizon is not None and not isinstance(prediction_horizon, (int, np.integer)):
            raise ValueError("prediction_horizon must be an integer number of market sessions")
        self.prediction_horizon = 60 if prediction_horizon is None else int(prediction_horizon)
        self.sample_mode = "legacy" if prediction_horizon is None else sample_mode
        if self.prediction_horizon not in PREDICTION_HORIZONS or sample_mode not in ("common", "independent"):
            raise ValueError("Unsupported prediction horizon or sample mode")
        data_root = self.root if prediction_horizon is None else (
            Path(multi_horizon_root) if multi_horizon_root is not None else self.root.parent/"dataset_multi_horizon")
        if prediction_horizon is not None:
            expansion = json.loads((data_root/"manifest.json").read_text())
            if Path(expansion["source_root"]).resolve() != self.root.resolve():
                raise ValueError("Multi-horizon index points to another frozen V2 Dataset")
            if expansion["split_bounds"] != self.manifest["split_bounds"]:
                raise ValueError("Multi-horizon Dataset split bounds differ from frozen V2")
        samples = pd.read_parquet(data_root/"labels.parquet")
        keep = samples.commodity.eq(commodity) & samples.split.eq(split)
        if prediction_horizon is not None:
            keep &= samples.prediction_horizon.eq(prediction_horizon)
            if sample_mode == "common":
                keep &= samples.common
        self.samples_frame = samples.loc[keep].reset_index(drop=True).copy()
        if prediction_horizon is None:
            self.samples_frame["target_return"] = self.samples_frame.return_60d
        self.samples_frame[f"return_{self.prediction_horizon}d"] = self.samples_frame.target_return
        self.samples = list(self.samples_frame.itertuples(index=False))
        # Global physical offsets are retained to permit random access without daily joins.
        market = pd.read_parquet(self.root/"features.parquet")
        self.market_raw = market[list(MARKET_COLUMNS)].to_numpy(np.float32)
        self.market_scaler = TrainOnlyScaler.load(self.root/"preprocessing"/f"{commodity}_scaler.json")
        self.market, self.market_mask = self.market_scaler.transform(self.market_raw)
        self.factor_scaler = FactorV2Preprocessor.load(self.root/"preprocessing"/"factor_scaler.json")
        self.factor, self.factor_mask = self.factor_scaler.transform(market[self.factor_columns].to_numpy(dtype=np.float64))
        with np.load(data_root/"fundamental_windows.npz") as data:
            self.fund_raw = data["raw"].astype(np.float32)
            self.periods = data["periods"]
            self.available = data["available"]
            self.announced = data["announced"]
            self.source_ids = data["source_ids"]
        params = json.loads((self.root/"preprocessing"/"fundamental_scaler.json").read_text())["parameters"]
        self.fund_mask = np.isfinite(self.fund_raw)
        self.fund = np.zeros_like(self.fund_raw)
        for f, name in enumerate(FEATURE_COLUMNS):
            p = params[name]
            x = self.fund_raw[:, :, f]
            self.fund[:, :, f] = np.where(self.fund_mask[:, :, f],
                (np.clip(x, p["lower"], p["upper"])-p["mean"])/p["scale"], 0)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        sl = slice(row.window_start, row.window_stop)
        i = row.fundamental_index
        m, fm = self.market[sl], self.market_mask[sl]
        f, fmask = self.factor[sl], self.factor_mask[sl]
        mask = self.fund_mask[i]
        period, available, announced = self.periods[i], self.available[i], self.announced[i]
        date = pd.Timestamp(row.trade_date)
        def ages(codes):
            return np.array([(date-pd.to_datetime(str(x), format="%Y%m%d")).days if x else -1
                             for x in codes], np.int32)
        def tensor(x):
            return torch.from_numpy(np.array(x, copy=True))
        result = dict(ticker=row.ticker, commodity=row.commodity, trade_date=str(row.trade_date),
            target_end_date=str(row.target_end_date), target_return=torch.tensor(row.target_return,dtype=torch.float32),
            prediction_horizon=self.prediction_horizon,
            features=tensor(np.concatenate([m,f],axis=1)), feature_mask=tensor(np.concatenate([fm,fmask],axis=1)),
            commodity_x=tensor(m[:,:4]), commodity_mask=tensor(fm[:,:4]), commodity_raw_x=tensor(self.market_raw[sl,:4]),
            stock_x=tensor(m[:,4:]), stock_mask=tensor(fm[:,4:]), stock_raw_x=tensor(self.market_raw[sl,4:]),
            factor_x=tensor(f[-1]), factor_mask=tensor(fmask[-1]),
            fundamental_x=tensor(self.fund[i]), fundamental_raw_x=tensor(self.fund_raw[i]),
            fundamental_mask=tensor(mask), fundamental_feature_mask=tensor(mask),
            fundamental_quarter_mask=tensor(mask.any(axis=1)),
            fundamental_pit_status=tensor(mask.astype(np.int8)*2),
            fundamental_report_period=tensor(period.astype(np.int64)),
            fundamental_announcement_date=tensor(announced.max(axis=1).astype(np.int64)),
            fundamental_available_from=tensor(available.max(axis=1).astype(np.int64)),
            fundamental_feature_available_from=tensor(available.astype(np.int64)),
            fundamental_feature_announcement_date=tensor(announced.astype(np.int64)),
            fundamental_source_event_ids=tensor(self.source_ids[i].astype(np.int64)),
            fundamental_report_age_days=tensor(ages(period)),
            fundamental_disclosure_age_days=tensor(ages(announced.max(axis=1))),
            fundamental_consecutive_quarters=bool(mask.any(axis=1).all()))
        result[f"return_{self.prediction_horizon}d"] = result["target_return"]
        return result
