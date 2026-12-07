import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.pipeline.labels import HORIZON, SPLITS


def validate(features, labels, splits, manifest):
    from data.pipeline.build_features import FEATURES, KEYS

    if list(features) != [*KEYS, *FEATURES] or list(manifest["feature_order"]) != list(FEATURES):
        raise ValueError("Feature columns or order do not match the 8/20/8/3 schema")
    if tuple(map(len, manifest["feature_groups"].values())) != (8, 20, 8, 3):
        raise ValueError("Wrong feature group dimensions")
    if list(labels) != [*KEYS, "target_end_date", "label"]:
        raise ValueError("Wrong label schema")
    if list(splits) != [*KEYS, "period", "split", "eligible", "reason"]:
        raise ValueError("Wrong split schema")
    for frame in (features, labels, splits):
        if frame.duplicated(KEYS[:2]).any() or frame[KEYS[:2]].isna().any().any():
            raise ValueError("Duplicate or missing stock-session keys")
    if not labels[KEYS].equals(splits[KEYS]):
        raise ValueError("Label and split keys differ")
    formal_features = features.loc[pd.to_datetime(features["trade_date"]).ge("2020-01-01")]
    if not labels[KEYS].equals(formal_features[KEYS].reset_index(drop=True)):
        raise ValueError("Formal feature and target keys differ")
    if np.isinf(features[list(FEATURES)].to_numpy(dtype="float64")).any() or np.isinf(labels["label"]).any():
        raise ValueError("Infinite feature or label value")
    dates = pd.to_datetime(features["trade_date"])
    if features.groupby("trade_date")[list(manifest["feature_groups"]["market"])].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Market variables must be identical across stocks on a session")
    label_dates = pd.to_datetime(labels["trade_date"])
    end = pd.to_datetime(labels["target_end_date"])
    sessions = pd.DatetimeIndex(dates.unique()).sort_values()
    expected_end = sessions.to_series().shift(-HORIZON)
    expected = label_dates.map(expected_end)
    if not (end.eq(expected) | (end.isna() & expected.isna())).all():
        raise ValueError("Incorrect target session offsets")
    if (splits["split"].notna() != splits["eligible"]).any() or labels.loc[splits["eligible"], "label"].isna().any():
        raise ValueError("Ineligible targets are present in a model split")
    for name, bounds in SPLITS.items():
        in_period = splits["period"].eq(name).fillna(False)
        if not np.array_equal(in_period, label_dates.between(*bounds)):
            raise ValueError("Incorrect calendar split assignment")
        labelled = in_period & labels["label"].notna()
        if not end[labelled].between(*bounds).all():
            raise ValueError(f"{name}: label crosses a split boundary")
    normalization = manifest["normalization"]
    fit_start, fit_end = (pd.Timestamp(normalization[key])
                          for key in ("fit_first_date", "fit_last_date"))
    if not (pd.Timestamp(SPLITS["train"][0]) <= fit_start <= fit_end
            and expected_end.loc[fit_end] <= pd.Timestamp(SPLITS["train"][1])):
        raise ValueError("Normalization fit dates fall outside the purged train period")


def main():
    parser = argparse.ArgumentParser(description="Validate the phase-2 Parquet outputs")
    parser.add_argument("directory", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[1] / "processed")
    args = parser.parse_args()
    tables = [pd.read_parquet(args.directory / f"{name}.parquet")
              for name in ("features", "labels", "splits")]
    manifest = json.loads((args.directory / "feature_manifest.json").read_text())
    validate(*tables, manifest)
    print("Validated feature schema, target offsets and split boundaries")


if __name__ == "__main__":
    main()
