"""Validation-only checkpoint audit, return decomposition, and commodity ablation analysis."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.commodity.fundamental_v2_dataset import FundamentalV2Dataset
from models.commodity.metrics import evaluate_predictions
from models.commodity.model import create_model
from models.commodity.round1 import BatchedDataset

KEYS = ["commodity", "trade_date", "ticker"]
ABS_METRICS = ["Mean RankIC", "RankICIR", "MAE", "MSE", "RMSE"]
DECOMP_METRICS = ["Industry MAE", "Industry RMSE", "Industry Pearson",
                  "Relative MAE", "Relative RMSE", "Mean RankIC", "RankICIR"]
PAIRS = [
    ("Stock + Factor", "stock_factor", "stock_factor_commodity"),
    ("Stock + Factor + Fundamental", "stock_factor_fundamental", "full_model"),
]


def errors(predicted, actual):
    error = np.asarray(predicted, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    if not len(error):
        return np.nan, np.nan, np.nan
    mse = np.mean(error**2)
    return float(np.abs(error).mean()), float(mse), float(np.sqrt(mse))


def decompose(predictions):
    columns = ["prediction", "label"]
    group = predictions.groupby("trade_date", sort=True)
    daily = group[columns].mean().rename(columns={"prediction": "predicted_industry", "label": "true_industry"})
    daily["stocks"] = group.size()
    joined = predictions.merge(daily.reset_index(), on="trade_date", how="left", validate="many_to_one")
    joined["relative_prediction"] = joined.prediction - joined.predicted_industry
    joined["relative_label"] = joined.label - joined.true_industry
    relative = joined.loc[joined.stocks.ge(2)].copy()
    industry_mae, industry_mse, industry_rmse = errors(daily.predicted_industry, daily.true_industry)
    rel_mae, rel_mse, rel_rmse = errors(relative.relative_prediction, relative.relative_label)
    # Subtracting a cross-sectional mean preserves the ordering of the original predictions.
    rank = evaluate_predictions(relative[KEYS + ["relative_prediction", "relative_label"]].rename(
        columns={"relative_prediction":"prediction", "relative_label":"label"}))
    pearson = daily.predicted_industry.corr(daily.true_industry)
    info = {
        "Industry MAE": industry_mae, "Industry MSE": industry_mse, "Industry RMSE": industry_rmse,
        "Industry Pearson": float(pearson) if pd.notna(pearson) else np.nan,
        "Relative MAE": rel_mae, "Relative MSE": rel_mse, "Relative RMSE": rel_rmse,
        "Mean RankIC": rank["mean_rank_ic"], "RankICIR": rank["rank_ic_ir"],
        "Industry Dates": len(daily), "Relative Dates": int(daily.stocks.ge(2).sum()),
        "Relative Samples": len(relative), "Singleton Dates": int(daily.stocks.eq(1).sum()),
        "Valid RankIC Dates": rank["valid_dates"],
    }
    return info, daily.reset_index(), joined


def equal_weight(table, metrics):
    rows = []
    for scope, commodities in [("8 commodities", None), ("7 excluding copper", "copper")]:
        group = table if commodities is None else table.loc[table.Commodity.ne(commodities)]
        for model, data in group.groupby("Model", sort=False):
            record = {"Scope": scope, "Model": model, "Commodities": data.Commodity.nunique()}
            for metric in metrics:
                record[metric] = data[metric].mean()
                record[metric + " Commodities"] = data[metric].count()
            rows.append(record)
    return pd.DataFrame(rows)


def pair_results(table, keys):
    rows = []
    groups = table.groupby(keys[0], sort=False)
    for key, group in groups:
        by_model = group.set_index("Model")
        for pair, before, after in PAIRS:
            a, b = by_model.loc[before], by_model.loc[after]
            for metric in DECOMP_METRICS:
                higher = metric in ("Industry Pearson", "Mean RankIC", "RankICIR")
                delta = b[metric] - a[metric]
                row = {keys[0]: key, "Pair": pair, "Before Model": before, "After Model": after,
                       "Metric": metric, "Before": a[metric], "After": b[metric],
                       "Delta (after-before)": delta, "Improvement (positive=better)": delta if higher else -delta}
                if keys[0] == "Scope":
                    row["Before Commodities"] = a[metric + " Commodities"]
                    row["After Commodities"] = b[metric + " Commodities"]
                rows.append(row)
    return pd.DataFrame(rows)


def overlap(labels, mapping):
    out = []
    for first, second in [("brent", "crude_sc"), ("lead", "zinc")]:
        for scope, source, keys in [
            ("mapped_stock_pool", mapping, ["ticker"]),
            ("validation_stock_pool", labels, ["ticker"]),
            ("validation_stock_date", labels, ["ticker", "trade_date"]),
        ]:
            a = set(map(tuple, source.loc[source.commodity.eq(first), keys].drop_duplicates().to_numpy()))
            b = set(map(tuple, source.loc[source.commodity.eq(second), keys].drop_duplicates().to_numpy()))
            record = {"Commodity A": first, "Commodity B": second, "Scope": scope,
                      "A Count": len(a), "B Count": len(b), "Intersection": len(a & b),
                      "Union": len(a | b), "Jaccard": len(a & b)/len(a | b)}
            if len(keys) == 1:
                record["Common Tickers"] = ",".join(sorted(x[0] for x in a & b))
                record["Only A"] = ",".join(sorted(x[0] for x in a - b))
                record["Only B"] = ",".join(sorted(x[0] for x in b - a))
            else:
                la = labels[labels.commodity.eq(first)]
                lb = labels[labels.commodity.eq(second)]
                pairs = la.merge(lb, on=keys, suffixes=("_a","_b"), validate="one_to_one")
                record["Common Label Mismatches"] = int((pairs.return_60d_a != pairs.return_60d_b).sum())
            out.append(record)
    return pd.DataFrame(out)


def run(root):
    root = Path(root)
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    identity = json.loads((root/"experiment_identity.json").read_text())
    config = identity["config"]
    original = pd.read_csv(root/"validation_comparison.csv")
    labels = pd.read_parquet(Path(config["dataset_root"])/"labels.parquet")
    labels = labels.loc[labels.split.eq("validation"), ["commodity", "ticker", "trade_date", "return_60d"]].copy()
    labels["trade_date"] = labels.trade_date.map(str)
    mapping = pd.read_parquet("data/commodity/commodity_stock_mapping_initial.parquet")
    overlap(labels, mapping).to_csv(out/"stock_pool_overlap.csv", index=False)
    absolute_rows, decomp_rows, days, decomposition, audits = [], [], [], [], []
    torch.set_num_threads(2)
    for commodity in config["commodities"]:
        source = FundamentalV2Dataset(root=config["dataset_root"], commodity=commodity, split="validation")
        fast = BatchedDataset(source)
        loader = DataLoader(fast, batch_size=128, shuffle=False, collate_fn=fast.collate)
        expected = labels.loc[labels.commodity.eq(commodity)].sort_values(KEYS).reset_index(drop=True)
        for name in config["models"]:
            direct = root/commodity/name
            checkpoint = torch.load(direct/"best_checkpoint.pt", map_location="cpu", weights_only=True)
            old = original[(original.Commodity==commodity)&(original.Model==name)].iloc[0]
            log = pd.read_csv(direct/"training_log.csv")
            assert checkpoint["config"] == config and checkpoint["commodity"] == commodity and checkpoint["model_name"] == name
            assert checkpoint["epoch"] == checkpoint["best_epoch"] == old["Best Epoch"] == log.loc[log.validation_mae.idxmin(),"epoch"]
            predictions = pd.read_parquet(direct/"validation_predictions.parquet").sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(predictions[KEYS], expected[KEYS], check_dtype=False)
            np.testing.assert_array_equal(predictions.label.to_numpy(np.float32),expected.return_60d.to_numpy(np.float32))
            assert np.isfinite(predictions[["prediction","label"]]).all().all()
            # Independently execute the selected checkpoint on CPU. Keep original MPS
            # predictions for statistics so both scopes use identical saved predictions.
            model = create_model(config,name)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            fresh = []
            with torch.inference_mode():
                for batch in loader:
                    values = model({key:batch[key] for key in model.fields})[:,0].numpy()
                    fresh.extend(zip(batch["commodity"],batch["trade_date"],batch["ticker"],values))
            fresh = pd.DataFrame(fresh,columns=KEYS+["cpu_prediction"]).sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(fresh[KEYS], predictions[KEYS], check_dtype=False)
            difference=np.abs(fresh.cpu_prediction-predictions.prediction)
            np.testing.assert_allclose(fresh.cpu_prediction,predictions.prediction,rtol=1e-4,atol=2e-5)
            ev=evaluate_predictions(predictions,min_group_size=config["metrics"]["min_group_size"])
            mae,mse,rmse=errors(predictions.prediction,predictions.label)
            values={"Mean RankIC":ev["mean_rank_ic"],"RankICIR":ev["rank_ic_ir"],"MAE":mae,"MSE":mse,"RMSE":rmse}
            for metric in ABS_METRICS:
                expected_value=old["Validation Loss" if metric=="MSE" else metric]
                np.testing.assert_allclose(values[metric],expected_value,rtol=1e-12,atol=1e-12)
            meta={"Commodity":commodity,"Model":name,"Best Epoch":int(checkpoint["epoch"])}
            absolute_rows.append({**meta,**values,"Samples":len(predictions),"Dates":ev["total_dates"],"Valid RankIC Dates":ev["valid_dates"]})
            info,daily,relative=decompose(predictions)
            np.testing.assert_allclose([info["Mean RankIC"],info["RankICIR"]],[ev["mean_rank_ic"],ev["rank_ic_ir"]],rtol=1e-11,atol=1e-11)
            decomp_rows.append({**meta,**info})
            days.append(daily.assign(commodity=commodity,model=name))
            decomposition.append(relative.assign(model=name))
            audits.append({**meta,"Validation Samples":len(predictions),"CPU vs MPS Max Abs Difference":float(difference.max()),
                           "CPU vs MPS Mean Abs Difference":float(difference.mean()),"Saved Metrics Match":True,"Validation Keys Match":True})
        print(f"Verified {commodity}: {len(expected)} validation samples x 6 checkpoints",flush=True)
    absolute=pd.DataFrame(absolute_rows)
    decomp=pd.DataFrame(decomp_rows)
    absolute_avg=equal_weight(absolute,ABS_METRICS)
    decomp_avg=equal_weight(decomp,DECOMP_METRICS+["Industry MSE","Relative MSE"])
    absolute.to_csv(out/"absolute_metrics_by_commodity.csv",index=False)
    absolute_avg.to_csv(out/"absolute_metrics_equal_weight.csv",index=False)
    decomp.to_csv(out/"decomposed_metrics_by_commodity.csv",index=False)
    decomp_avg.to_csv(out/"decomposed_metrics_equal_weight.csv",index=False)
    pd.concat(days,ignore_index=True).to_csv(out/"daily_industry_returns.csv",index=False)
    pd.concat(decomposition,ignore_index=True).to_csv(out/"stock_relative_returns.csv",index=False)
    pair_results(decomp,["Commodity"]).to_csv(out/"commodity_ablation_by_commodity.csv",index=False)
    pair_results(decomp_avg,["Scope"]).to_csv(out/"commodity_ablation_equal_weight.csv",index=False)
    pd.DataFrame(audits).to_csv(out/"checkpoint_audit.csv",index=False)
    print(f"Done: {out}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("experiments/commodity_v2/round1"))
    run(parser.parse_args().root)
