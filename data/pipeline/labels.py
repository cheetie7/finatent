import numpy as np
import pandas as pd


HORIZON = 20
HISTORY_WINDOW = 60
SPLITS = {
    "train": ("2020-01-01", "2023-12-31"),
    "validation": ("2024-01-01", "2024-12-31"),
    "test": ("2025-01-01", "2025-12-31"),
}


def periods(dates):
    result = pd.Series(pd.NA, index=dates, dtype="string")
    for split, (start, end) in SPLITS.items():
        result.loc[start:end] = split
    return result


def make_labels(stock, daily_return, codes, industry_closes, horizon=HORIZON):
    dates = stock.index
    start_period = periods(dates)
    end_period = start_period.shift(-horizon)
    end_date = dates.to_series().shift(-horizon)
    same_split = start_period.eq(end_period).fillna(False)
    log_gain = np.log1p(daily_return)
    stock_return = np.expm1(log_gain.rolling(horizon).sum().shift(-horizon))
    active = stock["trade_status"].eq(1).fillna(False)
    stock_return = stock_return.where(active & active.shift(-horizon, fill_value=False))
    close_long = industry_closes.stack()
    start_keys = pd.MultiIndex.from_arrays([dates, codes.array])
    end_keys = pd.MultiIndex.from_arrays([end_date.array, codes.array])
    initial = close_long.reindex(start_keys).to_numpy(dtype="float64")
    final = close_long.reindex(end_keys).to_numpy(dtype="float64")
    industry_return = pd.Series(final / initial - 1, index=dates)
    target = (stock_return - industry_return).where(same_split)
    history_rows = stock["close"].notna().rolling(HISTORY_WINDOW).sum().eq(HISTORY_WINDOW)
    eligible = target.notna() & history_rows
    reason = pd.Series(np.select(
        [end_date.isna(), ~same_split, codes.isna(), stock_return.isna(),
         industry_return.isna(), ~history_rows],
        ["missing_future_date", "cross_split", "missing_industry",
         "missing_stock_return", "missing_industry_price", "insufficient_history"],
        default="eligible",
    ), index=dates)
    labels = pd.DataFrame({"target_end_date": end_date, "label": target})
    splits = pd.DataFrame({
        "period": start_period, "split": start_period.where(eligible),
        "eligible": eligible, "reason": reason,
    })
    return labels.loc[start_period.notna()], splits.loc[start_period.notna()]
