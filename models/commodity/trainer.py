"""Train one commodity/model pair, selecting checkpoints only by validation MAE."""
import json
import math
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from data.commodity.fundamental_v2_dataset import FundamentalV2Dataset
from models.commodity.metrics import evaluate_predictions
from models.commodity.model import create_model, parameter_count
from models.screening.dataloader import seed_worker
from models.screening.training.checkpoint import CheckpointManager


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def dataset_split(loader):
    dataset = loader.dataset
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset.split, dataset.commodity


def make_loader(config, commodity, split):
    cfg = config["training"]
    dataset = FundamentalV2Dataset(root=config["dataset_root"], commodity=commodity, split=split,
                                   prediction_horizon=config.get("prediction_horizon"),
                                   sample_mode=config.get("sample_mode", "common"),
                                   multi_horizon_root=config.get("multi_horizon_root"))
    if len(dataset) == 0:
        raise ValueError(f"No samples: {commodity} {split}")
    return DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=split == "train",
                      num_workers=cfg["num_workers"], worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(cfg["seed"]),
                      pin_memory=str(cfg["device"]).startswith("cuda"), drop_last=False)


def make_scheduler(optimizer, config):
    cfg = dict(config)
    kind = cfg.pop("type")
    if kind == "none":
        return None
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", **cfg)
    if kind == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, **cfg)
    raise ValueError(f"Unknown scheduler: {kind}")


class Trainer:
    def __init__(self, config, commodity, model_name, directory):
        self.config = config
        self.cfg = config["training"]
        self.commodity = commodity
        self.model_name = model_name
        self.directory = Path(directory)
        self.checkpoints = CheckpointManager(directory)
        self.device = torch.device(self.cfg["device"])
        if self.cfg["epochs"] < 1 or self.cfg["patience"] < 1 or self.cfg["min_delta"] < 0:
            raise ValueError("Invalid epochs, patience or min_delta")
        seed_everything(self.cfg["seed"])
        self.model = create_model(config, model_name).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.cfg["learning_rate"],
                                           weight_decay=self.cfg["weight_decay"])
        self.scheduler = make_scheduler(self.optimizer, self.cfg["scheduler"])
        self.loss_fn = nn.MSELoss()
        self.completed_epoch = 0
        self.best_mae = math.inf
        self.best_epoch = 0
        self.early_best = math.inf
        self.stale = 0
        self.history = []

    def _batch(self, batch):
        inputs = {key: batch[key].to(self.device) for key in self.model.fields}
        targets = batch["target_return" if "target_return" in batch else "return_60d"].to(self.device).reshape(-1, 1)
        prediction = self.model(inputs)
        if prediction.shape != targets.shape or not torch.isfinite(prediction).all() or not torch.isfinite(targets).all():
            raise ValueError("Nonfinite or incompatible predictions/targets")
        return prediction, targets

    def train_epoch(self, loader, epoch):
        self.model.train()
        # Epoch-specific seeds make resumed shuffle and initialization reproducible.
        epoch_seed = self.cfg["seed"] + epoch
        seed_everything(epoch_seed)
        if loader.generator is not None:
            loader.generator.manual_seed(epoch_seed)
        total, absolute_total, count = 0.0, 0.0, 0
        for batch in loader:
            self.optimizer.zero_grad(set_to_none=True)
            prediction, target = self._batch(batch)
            loss = self.loss_fn(prediction, target)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            gradients = [p.grad for p in self.model.parameters() if p.requires_grad]
            if any(g is None for g in gradients) or not torch.stack([torch.isfinite(g).all() for g in gradients]).all():
                raise RuntimeError("Missing or nonfinite gradient")
            if self.cfg["gradient_clip_norm"] is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["gradient_clip_norm"], error_if_nonfinite=True)
            self.optimizer.step()
            if not torch.stack([torch.isfinite(p).all() for p in self.model.parameters()]).all():
                raise RuntimeError("Nonfinite model parameter")
            total += float(loss.detach()) * len(target)
            absolute_total += float((prediction.detach() - target).abs().mean()) * len(target)
            count += len(target)
        if not count:
            raise ValueError("Empty training loader")
        return total / count, absolute_total / count

    def evaluate(self, loader):
        self.model.eval()
        rows = []
        with torch.inference_mode():
            for batch in loader:
                prediction, target = self._batch(batch)
                rows.extend(zip(batch["commodity"], batch["trade_date"], batch["ticker"],
                                prediction[:, 0].cpu().tolist(), target[:, 0].cpu().tolist()))
        frame = pd.DataFrame(rows, columns=["commodity", "trade_date", "ticker", "prediction", "label"])
        if set(frame.commodity) != {self.commodity}:
            raise ValueError("Empty or mixed-commodity evaluation loader")
        metrics = evaluate_predictions(frame, **self.config["metrics"])
        return frame, metrics

    def _state(self):
        return {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "config": self.config,
            "commodity": self.commodity,
            "model_name": self.model_name,
            "epoch": self.completed_epoch,
            "best_validation_mae": self.best_mae,
            "best_epoch": self.best_epoch,
            "early_best": self.early_best,
            "stale_epochs": self.stale,
            "history": self.history,
        }

    def resume(self, path):
        path = Path(path)
        if path.resolve() != (self.directory / "last_checkpoint.pt").resolve():
            raise ValueError("Resume from last_checkpoint.pt in the original run directory")
        state = torch.load(path, map_location="cpu", weights_only=True)
        # Extending total epochs or changing execution device is supported.
        previous = state["config"]
        for name in ("dataset_root", "models", "encoders", "head_hidden_sizes", "metrics",
                     "prediction_horizon", "sample_mode", "multi_horizon_root"):
            if previous.get(name) != self.config.get(name):
                raise ValueError(f"Resume configuration changed: {name}")
        if previous.get("fusion_dropout", 0.0) != self.config.get("fusion_dropout", 0.0):
            raise ValueError("Resume configuration changed: fusion_dropout")
        if "commodity" in self.config["models"][self.model_name]:
            old_window = previous.get("commodity_lookback", previous["encoders"]["commodity"].get("sequence_length", 60))
            new_window = self.config.get("commodity_lookback", self.config["encoders"]["commodity"].get("sequence_length", 60))
            if old_window != new_window:
                raise ValueError("Resume configuration changed: commodity_lookback")
        for key, value in previous["training"].items():
            if key not in ("epochs", "device") and self.cfg.get(key) != value:
                raise ValueError(f"Resume training configuration changed: {key}")
        if (state["commodity"], state["model_name"]) != (self.commodity, self.model_name):
            raise ValueError("Resume commodity/model differs")
        if not (self.directory / "best_checkpoint.pt").is_file():
            raise FileNotFoundError("Missing best checkpoint for resumed run")
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.completed_epoch = state["epoch"]
        self.best_mae = state["best_validation_mae"]
        self.best_epoch = state["best_epoch"]
        self.early_best = state["early_best"]
        self.stale = state["stale_epochs"]
        self.history = state["history"]

    def fit(self, train_loader, validation_loader):
        if dataset_split(train_loader) != ("train", self.commodity) or dataset_split(validation_loader) != ("validation", self.commodity):
            raise ValueError("fit requires Train and Validation loaders for this commodity")
        for epoch in range(self.completed_epoch + 1, self.cfg["epochs"] + 1):
            if self.stale >= self.cfg["patience"]:
                break
            lr = self.optimizer.param_groups[0]["lr"]
            loss, train_mae = self.train_epoch(train_loader, epoch)
            predictions, metrics = self.evaluate(validation_loader)
            mae = metrics["mae"]
            if mae is None or not math.isfinite(mae):
                raise RuntimeError("Validation MAE is unavailable")
            improved = mae < self.best_mae
            if improved:
                self.best_mae, self.best_epoch = mae, epoch
            if mae < self.early_best - self.cfg["min_delta"]:
                self.early_best, self.stale = mae, 0
            else:
                self.stale += 1
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(mae)
            elif self.scheduler is not None:
                self.scheduler.step()
            self.completed_epoch = epoch
            row = {"epoch": epoch, "train_mse": loss, "train_mae": train_mae, "validation_mse": metrics["rmse"]**2,
                   "validation_mae": mae, "validation_rmse": metrics["rmse"],
                   "validation_mean_rank_ic": metrics["mean_rank_ic"], "validation_rank_ic_ir": metrics["rank_ic_ir"],
                   "validation_valid_dates": metrics["valid_dates"], "learning_rate": lr,
                   "next_learning_rate": self.optimizer.param_groups[0]["lr"], "stale_epochs": self.stale}
            self.history.append(row)
            state = self._state()
            if improved:
                self.checkpoints.save("best_checkpoint.pt", state)
                predictions.to_parquet(self.directory / "validation_predictions.parquet", index=False)
                (self.directory / "validation_metrics.json").write_text(json.dumps(
                    {"epoch": epoch, **metrics}, indent=2, allow_nan=False))
            self.checkpoints.save("last_checkpoint.pt", state)
            pd.DataFrame(self.history).to_csv(self.directory / "training_log.csv", index=False)
            print(f"{self.commodity}/{self.model_name} epoch={epoch} train_mse={loss:.6f} "
                  f"validation_mae={mae:.6f} valid_dates={metrics['valid_dates']} stale={self.stale}", flush=True)
        if not self.best_epoch:
            raise RuntimeError("No best validation checkpoint")
        self.checkpoints.load("best_checkpoint.pt", self.model, device=self.device)
        (self.directory / "run_summary.json").write_text(json.dumps({
            "commodity": self.commodity, "model": self.model_name, "parameters": parameter_count(self.model),
            "completed_epoch": self.completed_epoch, "best_epoch": self.best_epoch,
            "best_validation_mae": self.best_mae,
        }, indent=2))
        return self.best_mae
