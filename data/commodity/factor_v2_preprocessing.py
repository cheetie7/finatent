"""Factor V2 clipping and scaling, fitted on train dates only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


class FactorV2Preprocessor:
    def __init__(self, columns, lower, upper, mean, scale, train_end):
        self.columns = list(columns)
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.train_end = str(train_end)

    @classmethod
    def fit(cls, features, columns, train_start, train_end):
        dates = pd.to_datetime(features.trade_date)
        selected = features.loc[dates.between(train_start, train_end), list(columns)]
        if selected.empty:
            raise ValueError("No training observations for Factor V2")
        raw = selected.to_numpy(dtype=np.float64, copy=True)
        raw[~np.isfinite(raw)] = np.nan
        lower, upper, mean, scale = [], [], [], []
        for index in range(raw.shape[1]):
            valid = raw[np.isfinite(raw[:, index]), index]
            if len(valid):
                lo, hi = np.quantile(valid, [0.005, 0.995])
                clipped = np.clip(valid, lo, hi)
                mu = float(clipped.mean())
                std = float(clipped.std())
            else:
                lo = hi = mu = 0.0
                std = 1.0
            lower.append(float(lo))
            upper.append(float(hi))
            mean.append(mu)
            scale.append(std if std > 0 else 1.0)
        return cls(columns, lower, upper, mean, scale, train_end)

    def transform(self, values, mask=None):
        values = np.asarray(values, dtype=np.float64)
        if values.shape[-1] != len(self.columns):
            raise ValueError("Factor V2 column count differs from fitted scaler")
        mask = np.isfinite(values) if mask is None else np.asarray(mask, dtype=bool) & np.isfinite(values)
        clipped = np.clip(values, self.lower, self.upper)
        scaled = (clipped - self.mean) / self.scale
        return np.where(mask, scaled, 0).astype(np.float32), mask

    def save(self, path):
        record = {"columns": self.columns, "lower": self.lower.tolist(), "upper": self.upper.tolist(),
                  "mean": self.mean.tolist(), "scale": self.scale.tolist(), "train_end": self.train_end}
        Path(path).write_text(json.dumps(record, indent=2, allow_nan=False))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))
