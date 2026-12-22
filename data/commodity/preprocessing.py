"""Train-only standardization for commodity feature columns."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


class TrainOnlyScaler:
    def __init__(self, columns, mean, scale, train_end):
        self.columns = list(columns)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.train_end = str(train_end)

    @classmethod
    def fit(cls, features, columns, train_start, train_end):
        dates = pd.to_datetime(features.trade_date)
        selected = features.loc[dates.between(train_start, train_end), columns]
        if selected.empty or dates.loc[selected.index].gt(pd.Timestamp(train_end)).any():
            raise ValueError("No train observations or non-train rows in scaler fit")
        values = selected.to_numpy(dtype=np.float64, copy=True)
        values[~np.isfinite(values)] = np.nan
        count = np.isfinite(values).sum(axis=0)
        mean = np.divide(np.nansum(values, axis=0), count, out=np.zeros(len(columns)), where=count > 0)
        variance = np.divide(np.nansum((values - mean) ** 2, axis=0), count,
                             out=np.zeros(len(columns)), where=count > 0)
        scale = np.sqrt(variance)
        scale[scale == 0] = 1
        return cls(columns, mean, scale, train_end)

    def transform(self, values, mask=None):
        values = np.asarray(values, dtype=np.float32)
        mask = np.isfinite(values) if mask is None else np.asarray(mask, dtype=bool)
        scaled = (values - self.mean.astype(np.float32)) / self.scale.astype(np.float32)
        return np.where(mask, scaled, 0).astype(np.float32), mask

    def save(self, path):
        Path(path).write_text(json.dumps({"columns": self.columns, "mean": self.mean.tolist(),
                                          "scale": self.scale.tolist(), "train_end": self.train_end}, indent=2))

    @classmethod
    def load(cls, path):
        record = json.loads(Path(path).read_text())
        return cls(**record)
