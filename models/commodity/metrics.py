"""Regression and within-commodity trading-date Spearman rank metrics."""
import numpy as np
import pandas as pd


def evaluate_predictions(frame, min_group_size=2):
    if min_group_size < 2 or frame.empty:
        raise ValueError("Require predictions and min_group_size >= 2")
    keys = ["commodity", "trade_date", "ticker"]
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("Missing or duplicate prediction sample keys")
    finite = np.isfinite(frame[["prediction", "label"]].to_numpy(dtype=float)).all(axis=1)
    errors = (frame.loc[finite, "prediction"] - frame.loc[finite, "label"]).to_numpy(float)
    detail = []
    invalid = {"too_small": 0, "constant": 0, "nonfinite": 0}
    for (commodity, date), group in frame.groupby(["commodity", "trade_date"], sort=True):
        if not np.isfinite(group[["prediction", "label"]].to_numpy(dtype=float)).all():
            invalid["nonfinite"] += 1
        elif len(group) < min_group_size:
            invalid["too_small"] += 1
        elif group.prediction.nunique() < 2 or group.label.nunique() < 2:
            invalid["constant"] += 1
        else:
            ic = float(group.prediction.rank(method="average").corr(group.label.rank(method="average")))
            if np.isfinite(ic):
                detail.append({"commodity": str(commodity), "trade_date": str(date),
                               "rank_ic": ic, "samples": len(group)})
            else:
                invalid["constant"] += 1
    values = np.asarray([row["rank_ic"] for row in detail])
    avg = float(values.mean()) if len(values) else None
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    # Avoid a meaningless huge IR for mathematically constant ICs with floating error.
    ir = avg / std if std > 1e-12 else None
    return {
        "mae": float(np.abs(errors).mean()) if len(errors) else None,
        "rmse": float(np.sqrt(np.mean(errors ** 2))) if len(errors) else None,
        "mean_rank_ic": avg,
        "rank_ic_ir": ir,
        "valid_dates": len({row["trade_date"] for row in detail}),
        "valid_groups": len(detail),
        "total_dates": int(frame.trade_date.nunique()),
        "total_groups": len(detail) + sum(invalid.values()),
        "invalid_groups": invalid,
        "nonfinite_rows": int((~finite).sum()),
        "samples": len(frame),
        "group_rank_ics": detail,
    }
