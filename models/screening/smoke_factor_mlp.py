"""Run a reproducible CPU training smoke test on one train-only batch."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
import yaml

from models.screening.dataloader import build_dataloaders
from models.screening.dataset import ROOT, load_config
from models.screening.diagnostics import diagnose_model
from models.screening.factor_mlp import FactorMLP


def run_smoke(config_path=ROOT / "config/factor_mlp.yaml"):
    config = yaml.safe_load(Path(config_path).read_text())
    smoke = config["smoke"]
    seed = smoke["random_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data_config = load_config(ROOT / config["data_config"])
    data_config["random_seed"] = seed
    loader = build_dataloaders(data_config)["train_loader"]
    groups = loader.dataset.groups
    model_config = config["model"]
    if (model_config["factor_dim"] != len(groups["stock_factors"])
            or model_config["market_dim"] != len(groups["market"])):
        raise ValueError("Model dimensions differ from the dataset manifest")
    model = FactorMLP(**model_config)
    batch = next(iter(loader))
    inputs = {name: batch[name] for name in ("quant_factors", "market_features")}
    target = batch["label"].unsqueeze(-1)
    diagnostics = diagnose_model(model, inputs)
    if target.shape != (len(target), 1) or not torch.isfinite(target).all():
        raise ValueError("Expected finite scalar labels with shape [B,1]")
    optimizer = torch.optim.AdamW(model.parameters(), lr=smoke["learning_rate"],
                                  weight_decay=smoke["weight_decay"])
    loss_fn = nn.HuberLoss(delta=smoke["huber_delta"])
    if smoke["steps"] < 1:
        raise ValueError("Smoke test requires at least one update")
    losses, gradient_norms = [], []
    initial = [parameter.detach().clone() for parameter in model.parameters()]
    model.train()
    for _ in range(smoke["steps"]):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(**inputs)
        if prediction.shape != target.shape or not torch.isfinite(prediction).all():
            raise RuntimeError("Invalid prediction shape or nonfinite predictions")
        loss = loss_fn(prediction, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        if any(gradient is None or not torch.isfinite(gradient).all() for gradient in gradients):
            raise RuntimeError("Missing or nonfinite gradients")
        norm = torch.stack([gradient.norm() for gradient in gradients]).norm()
        if norm <= 0:
            raise RuntimeError("All gradients are zero")
        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise RuntimeError("Nonfinite parameters after optimizer update")
        losses.append(float(loss.detach()))
        gradient_norms.append(float(norm))
    changed = any(not torch.equal(before, after) for before, after in zip(initial, model.parameters()))
    if not changed:
        raise RuntimeError("AdamW failed to update parameters")
    return {
        **diagnostics, "split": loader.dataset.split, "random_seed": seed,
        "label_shape": list(batch["label"].shape), "loss_target_shape": list(target.shape),
        "feature_order": {key: groups[key] for key in ("stock_factors", "market")},
        "losses": losses, "gradient_norms": gradient_norms, "parameters_updated": changed,
        "post_update_predictions_finite": diagnose_model(model, inputs)["predictions_finite"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/factor_mlp.yaml")
    print(json.dumps(run_smoke(parser.parse_args().config), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
