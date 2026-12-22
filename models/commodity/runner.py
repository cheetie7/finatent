"""Run selected commodity/model experiments or explicitly evaluate a saved best checkpoint."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd
import torch
import yaml

from models.commodity.trainer import Trainer, make_loader

DEFAULT_CONFIG = "config/commodity_models.yaml"


def read_config(path):
    with Path(path).open() as handle:
        return yaml.safe_load(handle)


def run_experiment(config, commodity, model_name, directory, resume=None):
    trainer = Trainer(config, commodity, model_name, directory)
    if resume is not None:
        trainer.resume(resume)
    (Path(directory) / "resolved_config.json").write_text(json.dumps(config, indent=2))
    train = make_loader(config, commodity, "train")
    validation = make_loader(config, commodity, "validation")
    # Test is not constructed or read during model fitting or selection.
    trainer.fit(train, validation)
    return json.loads((Path(directory) / "run_summary.json").read_text())


def evaluate_checkpoint(path, split, device=None):
    path = Path(path)
    if path.name != "best_checkpoint.pt":
        raise ValueError("Evaluation uses the validation-selected best_checkpoint.pt")
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = deepcopy(state["config"])
    if device is not None:
        config["training"]["device"] = device
    trainer = Trainer(config, state["commodity"], state["model_name"], path.parent)
    trainer.model.load_state_dict(state["model_state_dict"])
    loader = make_loader(config, state["commodity"], split)
    predictions, metrics = trainer.evaluate(loader)
    predictions.to_parquet(path.parent / f"{split}_evaluation_predictions.parquet", index=False)
    (path.parent / f"{split}_evaluation_metrics.json").write_text(json.dumps(
        {"checkpoint_epoch": state["epoch"], **metrics}, indent=2, allow_nan=False))
    print(json.dumps({k:v for k,v in metrics.items() if k != "group_rank_ics"}, ensure_ascii=False, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--commodity", action="append", help="Repeat to select multiple commodities")
    parser.add_argument("--model", action="append", help="Repeat to select multiple models")
    parser.add_argument("--all", action="store_true", help="All configured commodities and models (or filtered selections)")
    parser.add_argument("--output-dir")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", type=Path, help="Resume an experiment from its last_checkpoint.pt")
    parser.add_argument("--evaluate-checkpoint", type=Path, help="Explicitly evaluate a best_checkpoint.pt")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    if args.evaluate_checkpoint:
        if args.resume or args.all or args.model or args.commodity or args.epochs or args.seed is not None:
            parser.error("Checkpoint evaluation uses the saved model and experiment configuration")
        evaluate_checkpoint(args.evaluate_checkpoint, args.split, args.device)
        return
    if args.resume:
        if args.all or args.commodity or args.model or args.seed is not None or args.output_dir:
            parser.error("Resume uses the original commodity, model, seed and run directory")
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        config = deepcopy(state["config"])
        if args.epochs is not None:
            config["training"]["epochs"] = args.epochs
        if args.device is not None:
            config["training"]["device"] = args.device
        run_experiment(config, state["commodity"], state["model_name"], args.resume.parent, args.resume)
        return
    config = read_config(args.config)
    for name in ("seed", "device", "epochs"):
        if getattr(args, name) is not None:
            config["training"][name] = getattr(args, name)
    selection = config["experiment"]
    commodities = args.commodity or (config["commodities"] if args.all else selection["commodities"])
    models = args.model or (list(config["models"]) if args.all else selection["models"])
    if not commodities or not models or set(commodities) - set(config["commodities"]) or set(models) - config["models"].keys():
        parser.error("Unknown or empty commodity/model selection")
    output = Path(args.output_dir or config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    batch = Path(mkdtemp(prefix="run-", dir=output))
    summaries = []
    for commodity in dict.fromkeys(commodities):
        for model in dict.fromkeys(models):
            directory = batch / commodity / model
            summary = run_experiment(config, commodity, model, directory)
            summaries.append({**summary, "run_directory": str(directory)})
            pd.DataFrame(summaries).to_csv(batch / "validation_comparison.csv", index=False)
    print(f"Results: {batch}")


if __name__ == "__main__":
    main()
