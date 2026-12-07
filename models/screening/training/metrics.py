"""Average industry RankIC within each date, then average valid dates."""
import numpy as np
import pandas as pd


def evaluate_predictions(frame, min_group_size=3, top_k=3):
    if min_group_size < 2 or top_k < 1:
        raise ValueError("Require min_group_size >= 2 and top_k >= 1")
    if frame.duplicated(["ts_code", "trade_date"]).any():
        raise ValueError("Duplicate prediction sample IDs")
    groups = []
    errors = []
    invalid = {"too_small": 0, "nonfinite": 0, "constant": 0, "missing_metadata": 0}
    total = 0
    dropped = 0
    for (day, industry), group in frame.groupby(["trade_date", "industry_code"], dropna=False):
        total += 1
        finite = np.isfinite(group[["prediction", "label"]].to_numpy(dtype=float)).all(axis=1)
        clean = group.loc[finite]
        dropped += int((~finite).sum())
        errors.extend((clean["prediction"] - clean["label"]).tolist())
        if group[["trade_date", "industry_code"]].isna().any().any():
            invalid["missing_metadata"] += 1
        elif not finite.all():
            invalid["nonfinite"] += 1
        elif len(group) < min_group_size:
            invalid["too_small"] += 1
        elif group["prediction"].nunique() < 2 or group["label"].nunique() < 2:
            invalid["constant"] += 1
        else:
            rank_ic = group["prediction"].rank().corr(group["label"].rank())
            selected = group.sort_values(["prediction", "ts_code"], ascending=[False, True]).head(top_k)
            groups.append({"trade_date": str(day), "industry_code": str(industry),
                           "rank_ic": float(rank_ic), "samples": len(group),
                           "top_return": float(selected["label"].mean()),
                           "top_hit": float(selected["label"].gt(0).mean())})
    detail = pd.DataFrame(groups, columns=["trade_date", "industry_code", "rank_ic",
                                          "samples", "top_return", "top_hit"])
    daily = detail.groupby("trade_date")["rank_ic"].mean()
    mean = float(daily.mean()) if len(daily) else None
    std = float(daily.std(ddof=1)) if len(daily) > 1 else 0
    industry_summary = {}
    for industry, rows in frame.groupby("industry_code", dropna=False):
        valid = detail.loc[detail["industry_code"].eq(str(industry))]
        industry_summary[str(industry)] = {
            "mean_rank_ic": float(valid["rank_ic"].mean()) if len(valid) else None,
            "valid_groups": len(valid), "total_groups": rows["trade_date"].nunique(),
            "valid_samples": int(valid["samples"].sum()),
            "total_samples": len(rows),
        }
    error = np.array(errors)
    return {
        "mean_rank_ic": mean,
        "rank_ic_ir": mean / std if std > 0 else None,
        "positive_rank_ic_ratio": float(daily.gt(0).mean()) if len(daily) else None,
        "mae": float(np.abs(error).mean()) if len(error) else None,
        "rmse": float(np.sqrt(np.mean(error ** 2))) if len(error) else None,
        "top_k_excess_return": float(detail["top_return"].mean()) if len(detail) else None,
        "top_k_hit_ratio": float(detail["top_hit"].mean()) if len(detail) else None,
        "aggregation": "mean_industry_within_date_then_mean_date",
        "valid_dates": len(daily),
        "per_industry": industry_summary,
        "group_rank_ics": detail[["trade_date", "industry_code", "rank_ic", "samples"]].to_dict("records"),
        "total_groups": total, "valid_groups": len(detail),
        "group_coverage": len(detail) / total if total else 0,
        "invalid_groups": invalid, "nonfinite_rows": dropped,
        "top_k": top_k, "min_group_size": min_group_size,
    }
