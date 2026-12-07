"""Seeded loaders that reuse the preprocessing parameters saved by stage 2."""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.screening.dataset import StockRankingDataset, load_config


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def build_dataloaders(config):
    cfg = load_config(config)
    loaders = {}
    for name in ("train", "validation", "test"):
        dataset = StockRankingDataset(cfg, name)
        if not len(dataset):
            raise ValueError(f"No complete samples in {name}: {dataset.statistics}")
        generator = torch.Generator().manual_seed(cfg["random_seed"])
        loaders[name] = DataLoader(
            dataset, batch_size=cfg["batch_size"], shuffle=name == "train",
            num_workers=cfg["num_workers"], pin_memory=cfg["pin_memory"],
            worker_init_fn=seed_worker, generator=generator,
        )
    return {"train_loader": loaders["train"], "val_loader": loaders["validation"],
            "test_loader": loaders["test"]}
