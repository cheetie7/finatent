"""Run/resume the formal validation-only commodity ablation in a stable directory."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from data.commodity.fundamental_v2_dataset import FundamentalV2Dataset
from models.commodity.runner import read_config
from models.commodity.trainer import Trainer

CONFIG = "config/commodity_models_round1.yaml"
METRICS = ["Train Loss", "Validation Loss", "Mean RankIC", "RankICIR", "MAE", "RMSE"]


class BatchedDataset(Dataset):
    """Vectorized collation of the existing V2 Dataset's already scaled arrays."""
    def __init__(self, source):
        self.source = source
        self.split, self.commodity = source.split, source.commodity
        frame = source.samples_frame
        self.starts = frame.window_start.to_numpy()
        self.ends = frame.window_stop.to_numpy() - 1
        self.fund_ids = frame.fundamental_index.to_numpy()
        self.targets = frame.target_return.to_numpy(np.float32)
        self.prediction_horizon = source.prediction_horizon
        self.sample_mode = source.sample_mode
        self.tickers = frame.ticker.to_numpy()
        self.dates = frame.trade_date.map(str).to_numpy()

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        return index

    def collate(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        source = self.source
        times = self.starts[indices, None] + np.arange(60)[None, :]
        anchors = self.ends[indices]
        fund = self.fund_ids[indices]
        return {
            "commodity_x": torch.from_numpy(source.market[times, :4]),
            "commodity_mask": torch.from_numpy(source.market_mask[times, :4]),
            "stock_x": torch.from_numpy(source.market[times, 4:]),
            "stock_mask": torch.from_numpy(source.market_mask[times, 4:]),
            "factor_x": torch.from_numpy(source.factor[anchors]),
            "factor_mask": torch.from_numpy(source.factor_mask[anchors]),
            "fundamental_x": torch.from_numpy(source.fund[fund]),
            "fundamental_mask": torch.from_numpy(source.fund_mask[fund]),
            "target_return": torch.from_numpy(self.targets[indices]),
            f"return_{self.prediction_horizon}d": torch.from_numpy(self.targets[indices]),
            "ticker": self.tickers[indices].tolist(),
            "trade_date": self.dates[indices].tolist(),
            "commodity": [self.commodity] * len(indices),
        }

    def verify(self):
        indices = np.unique(np.linspace(0, len(self)-1, min(32, len(self)), dtype=int))
        batch = self.collate(indices)
        for j, i in enumerate(indices):
            sample = self.source[int(i)]
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value[j], sample[key], rtol=0, atol=0)
                elif value[j] != sample[key]:
                    raise ValueError(f"Fast batch metadata mismatch: {key}")


def loaders(config, commodity):
    items = []
    for split in ("train", "validation"):
        dataset = BatchedDataset(FundamentalV2Dataset(
            root=config["dataset_root"], commodity=commodity, split=split,
            prediction_horizon=config.get("prediction_horizon"), sample_mode=config.get("sample_mode", "common"),
            multi_horizon_root=config.get("multi_horizon_root")))
        dataset.verify()
        items.append(DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=split=="train",
                                collate_fn=dataset.collate, generator=torch.Generator().manual_seed(config["training"]["seed"]),
                                num_workers=0, drop_last=False))
    return items


def atomic_text(path, content):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp.write(content)
        name = temp.name
    os.replace(name, path)


def atomic_csv(frame, path):
    atomic_text(path, frame.to_csv(index=False))


def save_curves(history, directory, best_epoch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    epoch = history.epoch
    axes[0, 0].plot(epoch, history.train_mse, label="Train")
    axes[0, 0].plot(epoch, history.validation_mse, label="Validation")
    axes[0, 0].set_title("MSE loss")
    axes[0, 0].legend()
    axes[0, 1].plot(epoch, history.validation_mae, label="MAE")
    axes[0, 1].plot(epoch, history.validation_rmse, label="RMSE")
    axes[0, 1].set_title("Validation prediction error")
    axes[0, 1].legend()
    axes[1, 0].plot(epoch, history.validation_mean_rank_ic)
    axes[1, 0].set_title("Validation Mean RankIC")
    axes[1, 1].plot(epoch, history.validation_rank_ic_ir)
    axes[1, 1].set_title("Validation RankICIR")
    for ax in axes.flat:
        ax.axvline(best_epoch, linestyle="--", color="gray", alpha=.7)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.2)
    fig.savefig(directory/"training_curves.png", dpi=130)
    plt.close(fig)


def finish(trainer, validation, directory):
    # Trainer has restored the validation-selected best checkpoint.
    predictions, metrics = trainer.evaluate(validation)
    best = trainer.best_epoch
    history = pd.DataFrame(trainer.history)
    row = history.loc[history.epoch.eq(best)].iloc[0]
    if not np.isclose(metrics["mae"], row.validation_mae, rtol=1e-5, atol=1e-7):
        raise ValueError("Best checkpoint validation MAE mismatch")
    predictions.to_parquet(directory/"validation_predictions.parquet", index=False)
    atomic_text(directory/"validation_metrics.json", json.dumps({"epoch":best, **metrics}, indent=2, allow_nan=False))
    daily = predictions.groupby(["commodity", "trade_date"]).ticker.nunique().rename("stocks").reset_index()
    ranks = pd.DataFrame(metrics["group_rank_ics"], columns=["commodity", "trade_date", "rank_ic", "samples"])
    daily = daily.merge(ranks[["commodity","trade_date","rank_ic"]], on=["commodity","trade_date"], how="left")
    daily["valid_rank_ic"] = daily.rank_ic.notna()
    daily["model"] = trainer.model_name
    atomic_csv(daily, directory/"validation_daily.csv")
    save_curves(history, directory, best)
    summary = {
        "Commodity":trainer.commodity, "Model":trainer.model_name, "Best Epoch":best,
        "Completed Epochs":trainer.completed_epoch, "Train Loss":float(row.train_mse),
        "Validation Loss":metrics["rmse"]**2, "Mean RankIC":metrics["mean_rank_ic"],
        "RankICIR":metrics["rank_ic_ir"], "MAE":metrics["mae"], "RMSE":metrics["rmse"],
        "Parameters":sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
        "Valid Dates":metrics["valid_dates"], "Total Dates":metrics["total_dates"],
        "Validation Samples":metrics["samples"], "Validation Stocks per Date Min":int(daily.stocks.min()),
        "Validation Stocks per Date Mean":float(daily.stocks.mean()),
        "Validation Stocks per Date Max":int(daily.stocks.max()),
    }
    atomic_text(directory/"completion.json", json.dumps(summary, indent=2, allow_nan=False))
    return summary


def summarize(root, config):
    summaries = []
    daily = []
    for commodity in config["commodities"]:
        for model in config["models"]:
            d = root/commodity/model
            if (d/"completion.json").exists():
                summaries.append(json.loads((d/"completion.json").read_text()))
                daily.append(pd.read_csv(d/"validation_daily.csv"))
    if not summaries:
        return 0
    frame = pd.DataFrame(summaries)
    atomic_csv(frame, root/"validation_comparison.csv")
    atomic_csv(pd.concat(daily, ignore_index=True), root/"validation_daily.csv")
    # Each commodity has equal weight, skipping only undefined metrics.
    records = []
    for model, group in frame.groupby("Model", sort=False):
        record = {"Model":model, "Completed Commodities":len(group)}
        for metric in METRICS:
            x = pd.to_numeric(group[metric], errors="coerce")
            record[metric] = x.mean()
            record[metric+" Commodities"] = int(x.count())
        records.append(record)
    atomic_csv(pd.DataFrame(records), root/"model_equal_weight.csv")
    return len(frame)


def run(config, root):
    root.mkdir(parents=True, exist_ok=True)
    with (root/".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest=Path(config["dataset_root"])/"manifest.json"
        identity={"config":config, "dataset_manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()}
        path=root/"experiment_identity.json"
        if path.exists():
            if json.loads(path.read_text()) != identity:
                raise ValueError("Existing batch config or dataset manifest differs")
        else:
            atomic_text(path,json.dumps(identity,indent=2))
        if config["training"]["device"] != "mps" or not torch.backends.mps.is_available():
            raise RuntimeError("Mac MPS GPU is required for this experiment")
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("CPU fallback is disabled for formal GPU training")
        torch.set_num_threads(2)
        total=len(config["commodities"])*len(config["models"])
        completed=summarize(root,config)
        for commodity in config["commodities"]:
            train=validation=None
            for model in config["models"]:
                directory=root/commodity/model
                if (directory/"completion.json").exists():
                    print(f"SKIP {commodity}/{model}",flush=True)
                    continue
                if train is None:
                    train,validation=loaders(config,commodity)
                print(f"START {commodity}/{model} | {len(train.dataset)} train, {len(validation.dataset)} validation | {completed}/{total} complete",flush=True)
                trainer=Trainer(config,commodity,model,directory)
                (directory/"resolved_config.json").write_text(json.dumps(config,indent=2))
                last=directory/"last_checkpoint.pt"
                if last.exists():
                    trainer.resume(last)
                trainer.fit(train,validation)
                result=finish(trainer,validation,directory)
                completed=summarize(root,config)
                print(f"DONE {completed}/{total} {commodity}/{model} best_epoch={result['Best Epoch']} MAE={result['MAE']:.6f} MeanRankIC={result['Mean RankIC']}",flush=True)
                del trainer
                torch.mps.empty_cache()
        if completed!=total:
            raise RuntimeError(f"Completed {completed}/{total} only")
        print(pd.read_csv(root/"model_equal_weight.csv").to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default=CONFIG)
    parser.add_argument("--output-dir",type=Path)
    args=parser.parse_args()
    config=read_config(args.config)
    run(config,args.output_dir or Path(config["output_dir"]))


if __name__=="__main__":
    main()
