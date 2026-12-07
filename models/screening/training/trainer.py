"""Shared train/validation loop and validation RankIC early stopping."""
import csv
import json
import math
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from models.screening.training.checkpoint import CheckpointManager
from models.screening.training.metrics import evaluate_predictions


class Trainer:
    def __init__(self, model, model_config, config, directory):
        self.device = torch.device(config["device"])
        self.model = model.to(self.device)
        self.model_config = model_config
        self.config = config
        self.directory = Path(directory)
        self.checkpoints = CheckpointManager(directory)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                          weight_decay=config["weight_decay"])
        self.loss_fn = nn.HuberLoss(delta=config["huber_delta"])

    def batch(self, batch):
        inputs = {key: batch[key].to(self.device) for key in self.model.fields}
        target = batch["label"].to(self.device).unsqueeze(-1)
        prediction = self.model(inputs)
        if prediction.shape != target.shape or not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
            raise ValueError("Nonfinite values or incompatible prediction/target shape")
        return prediction, target

    def train_epoch(self, loader):
        self.model.train()
        total, count = 0.0, 0
        for index, batch in enumerate(loader):
            limit = self.config.get("max_train_batches")
            if limit is not None and index >= limit:
                break
            self.optimizer.zero_grad(set_to_none=True)
            prediction, target = self.batch(batch)
            loss = self.loss_fn(prediction, target)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            gradients = [p.grad for p in self.model.parameters() if p.requires_grad]
            if any(g is None or not torch.isfinite(g).all() for g in gradients):
                raise RuntimeError("Missing or nonfinite gradients")
            if self.config["gradient_clip_norm"] is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config["gradient_clip_norm"],
                                         error_if_nonfinite=True)
            self.optimizer.step()
            if any(not torch.isfinite(p).all() for p in self.model.parameters()):
                raise RuntimeError("Nonfinite model parameter")
            total += float(loss.detach()) * len(target)
            count += len(target)
        if count == 0:
            raise ValueError("No training samples")
        return total / count

    def validate(self, loader):
        self.model.eval()
        total, count, rows = 0.0, 0, []
        with torch.inference_mode():
            for batch in loader:
                prediction, target = self.batch(batch)
                total += float(self.loss_fn(prediction, target)) * len(target)
                count += len(target)
                rows.extend(zip(batch["ts_code"], batch["trade_date"], batch["industry_code"],
                                prediction[:, 0].cpu().tolist(), target[:, 0].cpu().tolist()))
        if count == 0:
            raise ValueError("No validation samples")
        frame = pd.DataFrame(rows, columns=["ts_code", "trade_date", "industry_code", "prediction", "label"])
        metrics = evaluate_predictions(frame, **self.config["metrics"])
        return total / count, frame, metrics

    def fit(self, train_loader, val_loader):
        if self.config["epochs"] < 1 or self.config["patience"] < 1:
            raise ValueError("epochs and patience must be positive")
        best, stale = None, 0
        columns = ["epoch", "train_loss", "validation_loss", "validation_rank_ic",
                   "validation_rank_ic_ir", "validation_mae", "validation_rmse", "learning_rate"]
        with (self.directory / "training_log.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for epoch in range(1, self.config["epochs"] + 1):
                train_loss = self.train_epoch(train_loader)
                val_loss, predictions, metrics = self.validate(val_loader)
                score = metrics["mean_rank_ic"]
                if score is None or not math.isfinite(score):
                    raise ValueError(f"Epoch {epoch}: no valid Validation Mean RankIC: {metrics}")
                improved = score is not None and math.isfinite(score) and (
                    best is None or score > best + self.config["min_delta"]
                )
                if improved:
                    best, stale = score, 0
                else:
                    stale += 1
                state = {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "epoch": epoch, "best_validation_rank_ic": best,
                    "model_config": self.model_config, "training_config": self.config,
                    "random_seed": self.config["random_seed"],
                }
                self.checkpoints.save("last_checkpoint.pt", state)
                if improved:
                    self.checkpoints.save("best_checkpoint.pt", state)
                    predictions.to_parquet(self.directory / "validation_predictions.parquet", index=False)
                    (self.directory / "validation_metrics.json").write_text(json.dumps(
                        {"epoch": epoch, "validation_loss": val_loss, **metrics}, indent=2, allow_nan=False) + "\n")
                writer.writerow(dict(zip(columns, [
                    epoch, train_loss, val_loss, score, metrics["rank_ic_ir"],
                    metrics["mae"], metrics["rmse"], self.optimizer.param_groups[0]["lr"],
                ])))
                handle.flush()
                print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
                      f"val_rank_ic={score:.6f} stale={stale}", flush=True)
                if stale >= self.config["patience"]:
                    break
        if best is None:
            raise ValueError("No valid validation RankIC. Last checkpoint/log retained; best selection unavailable.")
        self.checkpoints.load("best_checkpoint.pt", self.model, self.optimizer, self.device)
        return best
