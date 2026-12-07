from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from models.screening.dataset import ROOT, StockRankingDataset, load_config
from models.screening.dataloader import build_dataloaders


class ScreeningDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ROOT / "config/screening.yaml")
        cls.loaders = build_dataloaders(cls.config)
        cls.dataset = cls.loaders["train_loader"].dataset

    def test_single_sample_dimensions_and_finiteness(self):
        sample = self.dataset[0]
        shapes = {"stock_sequence": (60, 8), "quant_factors": (20,),
                  "industry_features": (8,), "market_features": (3,), "label": ()}
        for key, shape in shapes.items():
            self.assertEqual(tuple(sample[key].shape), shape)
            self.assertEqual(sample[key].dtype, torch.float32)
            self.assertTrue(torch.isfinite(sample[key]).all())

    def test_batch_shapes_and_sampler(self):
        batch = next(iter(self.loaders["val_loader"]))
        self.assertEqual(batch["stock_sequence"].shape, (32, 60, 8))
        for field, width in (("quant_factors", 20), ("industry_features", 8), ("market_features", 3)):
            self.assertEqual(batch[field].shape, (32, width))
        self.assertEqual(batch["label"].shape, (32,))
        self.assertEqual(len(batch["trade_date"]), 32)
        self.assertIsInstance(self.loaders["train_loader"].sampler, RandomSampler)
        self.assertIsInstance(self.loaders["test_loader"].sampler, SequentialSampler)

    def test_exact_historical_window_and_anchor_alignment(self):
        features = pd.read_parquet(self.config["features_path"])
        features["trade_date"] = pd.to_datetime(features["trade_date"])
        labels = pd.read_parquet(self.config["labels_path"])
        for loader in self.loaders.values():
            dataset = loader.dataset
            for index in (0, len(dataset) - 1):
                sample = dataset[index]
                day = pd.Timestamp(sample["trade_date"])
                position = dataset.sessions.get_loc(day)
                dates = dataset.sessions[position - 59:position + 1]
                self.assertEqual(len(dates), 60)
                self.assertEqual(dates[-1], day)
                expected = features.loc[features["ts_code"].eq(sample["ts_code"])].set_index("trade_date")
                sequence = expected.loc[dates, dataset.groups["stock_timeseries"]].to_numpy(dtype=np.float32)
                np.testing.assert_array_equal(sample["stock_sequence"].numpy(), sequence)
                for output, group in (("quant_factors", "stock_factors"), ("industry_features", "industry"),
                                      ("market_features", "market")):
                    np.testing.assert_array_equal(sample[output].numpy(),
                                                  expected.loc[day, dataset.groups[group]].to_numpy(dtype=np.float32))
                match = labels.loc[labels["ts_code"].eq(sample["ts_code"]) &
                                   pd.to_datetime(labels["trade_date"]).eq(day)].iloc[0]
                self.assertEqual(match["industry_code"], sample["industry_code"])
                self.assertAlmostEqual(float(sample["label"]), match["label"], places=6)
        val = self.loaders["val_loader"].dataset
        first_day = pd.Timestamp(val[0]["trade_date"])
        self.assertLess(val.sessions[val.sessions.get_loc(first_day) - 59], pd.Timestamp("2024-01-01"))

    def test_splits_have_no_duplicate_anchors_and_no_target_leakage(self):
        anchors = []
        labels = pd.read_parquet(self.config["labels_path"])
        labels["trade_date"] = pd.to_datetime(labels["trade_date"])
        labels["target_end_date"] = pd.to_datetime(labels["target_end_date"])
        for loader in self.loaders.values():
            dataset = loader.dataset
            start, end = map(pd.Timestamp, self.config["splits"][dataset.split])
            keys = [(ticker, dataset.sessions[position]) for ticker, position, *_ in dataset.samples]
            anchors.extend(keys)
            selected = labels.set_index(["ts_code", "trade_date"]).loc[keys]
            self.assertTrue(selected["target_end_date"].between(start, end).all())
            self.assertEqual(sum(dataset.statistics["by_industry"].values()), len(dataset))
        self.assertEqual(len(anchors), len(set(anchors)))

    def test_missing_window_is_skipped_with_statistics(self):
        sample = self.dataset[0]
        with TemporaryDirectory() as folder:
            frame = pd.read_parquet(self.config["features_path"])
            day = pd.Timestamp(sample["trade_date"])
            mask = frame["ts_code"].eq(sample["ts_code"]) & pd.to_datetime(frame["trade_date"]).eq(day)
            frame.loc[mask, self.dataset.groups["stock_timeseries"][0]] = np.nan
            path = Path(folder) / "features.parquet"
            frame.to_parquet(path, index=False)
            modified = StockRankingDataset({**self.config, "features_path": path})
            self.assertLess(len(modified), len(self.dataset))
            self.assertGreater(modified.statistics["rejected"]["nonfinite_sequence"],
                               self.dataset.statistics["rejected"].get("nonfinite_sequence", 0))

    def test_feature_column_order_is_explicit(self):
        with TemporaryDirectory() as folder:
            frame = pd.read_parquet(self.config["features_path"])
            path = Path(folder) / "features.parquet"
            frame[list(reversed(frame.columns))].to_parquet(path, index=False)
            reordered = StockRankingDataset({**self.config, "features_path": path})
            self.assertTrue(torch.equal(reordered[0]["stock_sequence"], self.dataset[0]["stock_sequence"]))

    def test_loading_is_reproducible(self):
        for loader in self.loaders.values():
            first = build_dataloaders(self.config)[
                {"train": "train_loader", "validation": "val_loader", "test": "test_loader"}[loader.dataset.split]
            ]
            second = build_dataloaders(self.config)[
                {"train": "train_loader", "validation": "val_loader", "test": "test_loader"}[loader.dataset.split]
            ]
            a, b = next(iter(first)), next(iter(second))
            self.assertEqual(a["ts_code"], b["ts_code"])
            self.assertEqual(a["trade_date"], b["trade_date"])
            self.assertTrue(torch.equal(a["stock_sequence"], b["stock_sequence"]))


if __name__ == "__main__":
    unittest.main()
