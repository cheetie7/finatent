"""Stop on sample, target or metadata differences, without altering any sample set."""
from hashlib import sha256

import numpy as np
import pandas as pd


def dataset_samples(dataset):
    if hasattr(dataset, "samples") and hasattr(dataset, "sessions"):
        records = [(ticker, dataset.sessions[position].date().isoformat(), label, industry)
                   for ticker, position, label, industry in dataset.samples]
    else:
        records = [(s["ts_code"], s["trade_date"], float(s["label"]), s["industry_code"])
                   for s in dataset]
    return pd.DataFrame(records, columns=["ts_code", "trade_date", "label", "industry_code"])


def check_alignment(models):
    reference = None
    summaries = {}
    for name, splits in models.items():
        if reference is not None and set(splits) != set(reference):
            raise ValueError(f"{name}: split names differ")
        summary = {}
        anchors = set()
        for split, frame in splits.items():
            ids = ["ts_code", "trade_date"]
            duplicate = frame.duplicated(ids, keep=False)
            if duplicate.any() or frame[ids + ["label", "industry_code"]].isna().any().any():
                raise ValueError(f"{name}/{split}: duplicate or missing sample data: {frame.loc[duplicate].to_dict('records')}")
            if not np.isfinite(frame["label"].to_numpy(dtype=float)).all():
                raise ValueError(f"{name}/{split}: nonfinite labels")
            current = frame.set_index(ids).sort_index()[["label", "industry_code"]]
            keys = set(current.index)
            if anchors & keys:
                raise ValueError(f"{name}: overlapping split IDs: {sorted(anchors & keys)}")
            anchors.update(keys)
            if reference is not None:
                expected = reference[split].set_index(ids).sort_index()[["label", "industry_code"]]
                if not current.equals(expected):
                    delta = current.merge(expected, left_index=True, right_index=True,
                                          how="outer", suffixes=("_actual", "_expected"), indicator=True)
                    bad = delta["_merge"].ne("both") | delta.label_actual.ne(delta.label_expected) | delta.industry_code_actual.ne(delta.industry_code_expected)
                    raise ValueError(f"{name}/{split}: sample differences: {delta.loc[bad].reset_index().to_dict('records')}")
            summary[split] = {"samples": len(current),
                              "sha256": sha256(current.to_json(orient="split").encode()).hexdigest()}
        if reference is None:
            reference = splits
        elif set(splits) != set(reference):
            raise ValueError(f"{name}: split names differ")
        summaries[name] = summary
    return summaries
