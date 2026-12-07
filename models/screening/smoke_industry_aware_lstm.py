"""Diagnose Industry-Aware LSTM and run train-only updates using the Factor MLP smoke settings."""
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
from models.screening.industry_aware_lstm import IndustryAwareLSTM
from models.screening.audit_industry_inputs import audit_inputs, audit_files


def diagnose_industry_aware(model, inputs):
    shapes = {}

    def capture(name):
        def hook(module, args, output):
            shapes[name] = list(output.shape)
        return hook

    handles = [
        model.time_series_encoder.register_forward_hook(capture("lstm_hidden_shape")),
        model.factor_encoder.register_forward_hook(capture("factor_representation_shape")),
        model.industry_encoder.register_forward_hook(capture("industry_representation_shape")),
        model.market_encoder.register_forward_hook(capture("market_representation_shape")),
        model.regression_head.register_forward_pre_hook(
            lambda module, args: shapes.update(fusion_shape=list(args[0].shape)),
        ),
    ]
    try:
        report = diagnose_model(model, inputs)
    finally:
        for handle in handles:
            handle.remove()
    return {
        **report, **shapes,
        "component_parameters": {
            "lstm": sum(p.numel() for p in model.time_series_encoder.parameters()),
            "factor_encoder": sum(p.numel() for p in model.factor_encoder.parameters()),
            "industry_encoder": sum(p.numel() for p in model.industry_encoder.parameters()),
            "market_encoder": sum(p.numel() for p in model.market_encoder.parameters()),
            "regression_head": sum(p.numel() for p in model.regression_head.parameters()),
        },
    }


def run_smoke(config_path=ROOT / "config/industry_aware_lstm.yaml", device="cpu"):
    config = yaml.safe_load(Path(config_path).read_text())
    baseline = yaml.safe_load((ROOT / config["baseline_config"]).read_text())
    smoke = baseline["smoke"]
    stock_baseline = yaml.safe_load((ROOT / config["stock_lstm_config"]).read_text())
    if config["data_config"] != baseline["data_config"]:
        raise ValueError("Industry-Aware LSTM and Factor MLP must use the same dataset configuration")
    for key in ("input_size", "hidden_size", "window_length"):
        if config["model"][key] != stock_baseline["model"][key]:
            raise ValueError(f"Time-series branch differs from Stock LSTM: {key}")
    for key in ("factor_dim", "factor_hidden_dims", "market_dim", "market_hidden_dim", "dropout"):
        if config["model"][key] != baseline["model"][key]:
            raise ValueError(f"Encoder settings differ from Factor MLP: {key}")
    fusion_baseline = yaml.safe_load((ROOT / config["fusion_baseline_config"]).read_text())
    if fusion_baseline["data_config"] != config["data_config"]:
        raise ValueError("Proposed model and fusion baseline must share the same data configuration")
    for key, value in fusion_baseline["model"].items():
        if config["model"][key] != value:
            raise ValueError(f"Proposed model differs from fusion baseline: {key}")
    seed = smoke["random_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(device)
    data_config = load_config(ROOT / config["data_config"])
    data_config["random_seed"] = seed
    loaders = build_dataloaders(data_config)
    audit = {"splits": audit_inputs(loaders), "provenance": audit_files(loaders)}
    loader = loaders["train_loader"]
    groups = loader.dataset.groups
    model_config = config["model"]
    if (model_config["input_size"] != len(groups["stock_timeseries"])
            or model_config["factor_dim"] != len(groups["stock_factors"])
            or model_config["industry_dim"] != len(groups["industry"])
            or model_config["market_dim"] != len(groups["market"])
            or model_config["window_length"] != loader.dataset.window_length):
        raise ValueError("Model dimensions differ from the dataset manifest")
    model = IndustryAwareLSTM(**model_config).to(device)
    batch = next(iter(loader))
    inputs = {name: batch[name].to(device) for name in ("stock_sequence", "quant_factors", "industry_features", "market_features")}
    target = batch["label"].to(device).unsqueeze(-1)
    report = diagnose_industry_aware(model, inputs)
    if target.shape != (len(target), 1) or not torch.isfinite(target).all():
        raise ValueError("Expected finite targets with shape [B,1]")
    optimizer = torch.optim.AdamW(model.parameters(), lr=smoke["learning_rate"],
                                  weight_decay=smoke["weight_decay"])
    loss_fn = nn.HuberLoss(delta=smoke["huber_delta"])
    if smoke["steps"] < 1:
        raise ValueError("Smoke test requires at least one update")
    initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    losses, gradient_norms = [], []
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
        step_norms = {}
        for name, module in (("lstm", model.time_series_encoder),
                             ("factor_encoder", model.factor_encoder),
                             ("industry_encoder", model.industry_encoder),
                             ("market_encoder", model.market_encoder),
                             ("regression_head", model.regression_head)):
            gradients = [parameter.grad for parameter in module.parameters()]
            if any(g is None or not torch.isfinite(g).all() for g in gradients):
                raise RuntimeError(f"{name}: missing or nonfinite gradients")
            norm = torch.stack([g.norm() for g in gradients]).norm()
            if not torch.isfinite(norm) or norm <= 0:
                raise RuntimeError(f"{name}: invalid gradient norm")
            step_norms[name] = float(norm)
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError("Nonfinite parameters after update")
        losses.append(float(loss.detach()))
        gradient_norms.append(step_norms)
    changed = {
        component: any(not torch.equal(initial[name], parameter)
                       for name, parameter in model.named_parameters()
                       if name.startswith(component + "."))
        for component in ("time_series_encoder", "factor_encoder", "industry_encoder", "market_encoder", "regression_head")
    }
    if not all(changed.values()):
        raise RuntimeError("An encoder or regression head did not update")
    return {
        **report, "data_audit": audit, "split": loader.dataset.split, "device": str(device), "random_seed": seed,
        "label_shape": list(batch["label"].shape), "loss_target_shape": list(target.shape),
        "training_configuration": smoke,
        "feature_order": {name: groups[name] for name in ("stock_timeseries", "stock_factors", "industry", "market")},
        "losses": losses, "gradient_norms": gradient_norms, "components_updated": changed,
        "post_update_predictions_finite": diagnose_model(model, inputs)["predictions_finite"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/industry_aware_lstm.yaml")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(json.dumps(run_smoke(args.config, args.device), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
