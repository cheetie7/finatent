"""Read-only completeness and industry-alignment audit of existing Dataset samples."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from models.screening.dataloader import build_dataloaders
from models.screening.dataset import ROOT, read_table


FIELDS = {"stock_sequence": "stock_timeseries", "quant_factors": "stock_factors",
          "industry_features": "industry", "market_features": "market"}


def audit_inputs(loaders):
    report = {}
    for name, loader in loaders.items():
        dataset = loader.dataset
        source = read_table(dataset.config["features_path"]).set_index(["ts_code", "trade_date"])
        observations = []
        stats = {field: {"values": 0, "nan": 0, "inf": 0, "dtype": "float32"}
                 for field in FIELDS}
        sample_ids = []
        mask_fields = set()
        for batch in DataLoader(dataset, batch_size=loader.batch_size, shuffle=False):
            mask_fields.update(key for key in batch if "mask" in key.lower())
            for field in FIELDS:
                tensor = batch[field]
                item = stats[field]
                item["values"] += tensor.numel()
                item["nan"] += int(torch.isnan(tensor).sum())
                item["inf"] += int(torch.isinf(tensor).sum())
                if tensor.dtype != torch.float32:
                    raise ValueError(f"{name}/{field}: expected float32")
            for i, (ticker, day, industry) in enumerate(zip(
                batch["ts_code"], batch["trade_date"], batch["industry_code"],
            )):
                anchor = source.loc[(ticker, pd.Timestamp(day))]
                if anchor["industry_code"] != industry:
                    raise ValueError(f"Industry ID mismatch: {ticker} {day}")
                expected = anchor[dataset.groups["industry"]].to_numpy(dtype=np.float32)
                actual = batch["industry_features"][i].numpy()
                if not np.array_equal(actual, expected):
                    raise ValueError(f"Industry feature mismatch: {ticker} {day}")
                observations.append([day, industry, *actual])
                sample_ids.append((ticker, day, industry))
        if mask_fields:
            raise ValueError(f"Unexpected mask fields: {sorted(mask_fields)}")
        for field, item in stats.items():
            item["missing_rate"] = item["nan"] / item["values"]
            if item["nan"] or item["inf"]:
                raise ValueError(f"{name}/{field}: nonfinite inputs: {item}")
        aligned = pd.DataFrame(observations, columns=["day", "industry", *dataset.groups["industry"]])
        if aligned.groupby(["day", "industry"])[dataset.groups["industry"]].nunique().gt(1).any().any():
            raise ValueError(f"{name}: inconsistent features within an industry-day")
        ids = sorted(sample_ids)
        report[dataset.split] = {
            "samples": len(ids), "by_industry": dataset.statistics["by_industry"],
            "sample_ids_sha256": sha256(json.dumps(ids).encode()).hexdigest(),
            "groups": stats, "mask_fields": [], "industry_alignment": "passed",
        }
    return report


def audit_files(loaders):
    dataset = loaders["train_loader"].dataset
    root = dataset.config["calendar_path"].parent
    manifest = dataset.manifest
    checked = {}
    for name, expected in manifest["input_tables"].items():
        path = root / f"{name}.parquet"
        checked[name] = sha256(path.read_bytes()).hexdigest() == expected
    if not all(checked.values()):
        raise ValueError("Local normalized sources differ from the feature manifest")
    fundamentals = read_table(root / "sw_industry_fundamentals.parquet")
    if not (pd.to_datetime(fundamentals["checkpoint_date"]) <= fundamentals["trade_date"]).all():
        raise ValueError("Industry financial checkpoint is later than prediction date")
    for col in (c for c in fundamentals if c.endswith("_report_period")):
        valid = fundamentals[col].notna()
        if not (pd.to_datetime(fundamentals.loc[valid, col]) <= fundamentals.loc[valid, "trade_date"]).all():
            raise ValueError("Future industry report period")
    return {
        "normalized_source_hashes_match": checked,
        "industry_checkpoint_dates": "passed",
        "pit_limitations": [
            "Vendor update dates control availability, but original disclosure vintages are not independently archived.",
            "Historical membership uses effective intervals; contemporaneous publication and later corrections are not fully evidenced.",
            "Historical index and valuation values may contain provider revisions not versioned by this dataset.",
            "Inputs use closing-session data and are usable after that session closes.",
            "The fixed continuously listed universe has retrospective survivorship selection.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/screening.yaml")
    args = parser.parse_args()
    loaders = build_dataloaders(args.config)
    print(json.dumps({"splits": audit_inputs(loaders), "provenance": audit_files(loaders)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
