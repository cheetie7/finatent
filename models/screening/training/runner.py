"""Launch an isolated configured experiment, or an explicit small training smoke run."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from tempfile import mkdtemp

import numpy as np
import torch
import yaml

from models.screening.dataset import ROOT, load_config
from models.screening.dataloader import build_dataloaders
from models.screening.training.alignment import check_alignment, dataset_samples
from models.screening.training.registry import create_model, REGISTRY
from models.screening.training.trainer import Trainer


def run(config_path=ROOT / "config/experiment.yaml", model_name=None, smoke=False, output_dir=None):
    config = yaml.safe_load(Path(config_path).read_text())
    name = model_name or config["model"]
    if name not in REGISTRY or set(config["models"]) != set(REGISTRY):
        raise ValueError("Experiment configuration must define all four registered models")
    settings = config["training"].copy()
    if smoke:
        settings.update(config["smoke"])
    seed = settings["random_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    models, datasets, loader_cache = {}, {}, {}
    for candidate, path in config["models"].items():
        model_config = yaml.safe_load((ROOT / path).read_text())
        models[candidate] = model_config["model"]
        data = load_config(ROOT / model_config["data_config"])
        data.update(config.get("loader", {}))
        data["random_seed"] = seed
        # Identical configurations share the exact Dataset and sample set.
        cache_key = repr(data)
        if cache_key not in loader_cache:
            loader_cache[cache_key] = build_dataloaders(data)
        loaders = loader_cache[cache_key]
        datasets[candidate] = {
            split: dataset_samples(loaders[key].dataset)
            for split, key in (("train", "train_loader"), ("validation", "val_loader"), ("test", "test_loader"))
        }
        if candidate == name:
            selected = loaders
    alignment = check_alignment(datasets)
    parent = Path(output_dir or config["output_dir"])
    parent = parent if parent.is_absolute() else ROOT / parent
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=f"{name}-", dir=parent))
    resolved = {**config, "model": name, "training": settings, "smoke_run": smoke,
                "resolved_model_config": models[name]}
    (directory / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    metadata = {
        "model": name, "smoke_run": smoke, "random_seed": seed,
        "selection_split": "validation", "alignment": alignment,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "torch_version": str(torch.__version__), "status": "running",
        "metric_policy": "mean industry RankIC within date, then mean valid dates; nonannualized daily RankICIR",
        "loader_overrides": config.get("loader", {}),
    }
    path = directory / "experiment_metadata.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    try:
        trainer = Trainer(create_model(name, models[name]),
                          {"name": name, "parameters": models[name]}, settings, directory)
        score = trainer.fit(selected["train_loader"], selected["val_loader"])
    except Exception as exc:
        metadata.update(status="failed", error=str(exc))
        raise
    else:
        metadata.update(status="complete", best_validation_rank_ic=score,
                        trainable_parameters=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad))
        from models.screening.training.summary import plot_training
        plot_training(directory)
    finally:
        path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/experiment.yaml")
    parser.add_argument("--model", choices=REGISTRY)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    print(run(args.config, args.model, args.smoke, args.output_dir))


if __name__ == "__main__":
    main()
