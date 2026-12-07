from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

from models.screening.dataset import ROOT
from models.screening.training.alignment import check_alignment
from models.screening.training.metrics import evaluate_predictions
from models.screening.training.registry import create_model
from models.screening.training.runner import run
from models.screening.training.checkpoint import CheckpointManager
from models.screening.training.trainer import Trainer


class TrainingTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({
            "ts_code": ["A", "B", "C"] * 2,
            "trade_date": ["2024-01-02"] * 3 + ["2024-01-03"] * 3,
            "industry_code": ["X"] * 6,
            "prediction": [1, 2, 3, 1, 2, 3],
            "label": [1, 2, 3, 3, 2, 1],
        })

    def test_grouped_metrics_and_invalid_groups(self):
        frame = self.frame()
        m = evaluate_predictions(frame, top_k=1)
        self.assertAlmostEqual(m["mean_rank_ic"], 0)
        self.assertAlmostEqual(m["rank_ic_ir"], 0)
        self.assertAlmostEqual(m["positive_rank_ic_ratio"], .5)
        self.assertAlmostEqual(m["mae"], 4 / 6)
        self.assertAlmostEqual(m["rmse"], np.sqrt(8 / 6))
        self.assertEqual(m["top_k_excess_return"], 2)
        self.assertEqual(m["top_k_hit_ratio"], 1)
        self.assertEqual(m["valid_groups"], 2)
        frame.loc[3:, "prediction"] = 1
        self.assertEqual(evaluate_predictions(frame)["invalid_groups"]["constant"], 1)
        frame.loc[0, "label"] = np.nan
        m = evaluate_predictions(frame)
        self.assertEqual(m["valid_groups"], 0)
        self.assertIsNone(m["mean_rank_ic"])
        self.assertEqual(m["nonfinite_rows"], 1)
        small = self.frame().iloc[:2]
        self.assertEqual(evaluate_predictions(small)["invalid_groups"]["too_small"], 1)
        small = self.frame()
        small.loc[3:, "industry_code"] = "Y"
        self.assertEqual(evaluate_predictions(small)["total_groups"], 2)

    def test_rank_ic_averages_industries_before_dates(self):
        frame = self.frame()
        extra = frame.iloc[:3].copy()
        extra["ts_code"] = ["D", "E", "F"]
        extra["industry_code"] = "Y"
        extra["label"] = [3, 2, 1]
        # First date has +1 and -1, second date has -1: daily mean is -0.5.
        metrics = evaluate_predictions(pd.concat([frame, extra]))
        self.assertAlmostEqual(metrics["mean_rank_ic"], -.5)
        self.assertEqual(metrics["valid_dates"], 2)
        self.assertEqual(metrics["per_industry"]["Y"]["valid_samples"], 3)

    def test_missing_rank_ic_aborts_selection(self):
        config = yaml.safe_load((ROOT / "config/experiment.yaml").read_text())["training"]
        with TemporaryDirectory() as directory:
            trainer = Trainer(create_model("factor_mlp", {}), {}, config, directory)
            with patch.object(trainer, "train_epoch", return_value=.1), patch.object(
                trainer, "validate", return_value=(.1, self.frame(), {"mean_rank_ic": None}),
            ):
                with self.assertRaisesRegex(ValueError, "no valid Validation"):
                    trainer.fit([], [])

    def test_alignment_stops_on_each_type_of_difference(self):
        frame = self.frame().drop(columns="prediction")
        self.assertEqual(len(check_alignment({"a": {"train": frame}, "b": {"train": frame.copy()}})), 2)
        variants = [frame.iloc[:-1], pd.concat([frame, frame.iloc[:1]]),
                    frame.assign(label=frame.label + .1), frame.assign(industry_code="Y")]
        for changed in variants:
            with self.assertRaises(ValueError):
                check_alignment({"a": {"train": frame}, "b": {"train": changed}})

    def test_early_stopping_keeps_best_and_last_epochs_separate(self):
        config = yaml.safe_load((ROOT / "config/experiment.yaml").read_text())["training"]
        config.update(epochs=10, patience=2)
        with TemporaryDirectory() as directory:
            trainer = Trainer(create_model("factor_mlp", {}), {}, config, directory)
            scores = [.3, .2, .1]
            validation = [(1.0, self.frame(), {
                "mean_rank_ic": score, "rank_ic_ir": 1., "mae": 1., "rmse": 1.,
            }) for score in scores]
            with patch.object(trainer, "train_epoch", return_value=.1), patch.object(
                trainer, "validate", side_effect=validation,
            ):
                self.assertEqual(trainer.fit([], []), .3)
            state = trainer.checkpoints.load("last_checkpoint.pt", trainer.model)
            self.assertEqual(state["epoch"], 3)
            best = trainer.checkpoints.load("best_checkpoint.pt", trainer.model)
            self.assertEqual(best["epoch"], 1)

    def test_validation_uses_inference_mode_and_preserves_no_gradients(self):
        config = yaml.safe_load((ROOT / "config/experiment.yaml").read_text())["training"]
        batch = {"quant_factors": torch.randn(3, 20), "market_features": torch.randn(3, 3),
                 "label": torch.tensor([.1, .2, .3]), "ts_code": ["A", "B", "C"],
                 "trade_date": ["2024-01-02"] * 3, "industry_code": ["X"] * 3}
        with TemporaryDirectory() as directory:
            trainer = Trainer(create_model("factor_mlp", {}), {}, config, directory)
            observations = []
            handle = trainer.model.register_forward_hook(
                lambda module, args, output: observations.append(
                    (module.training, torch.is_inference_mode_enabled(), output.requires_grad)))
            trainer.validate([batch])
            handle.remove()
            self.assertEqual(observations, [(False, True, False)])
            self.assertTrue(all(p.grad is None for p in trainer.model.parameters()))

    def test_real_smoke_all_models_checkpoint_and_artifacts(self):
        names = ("factor_mlp", "stock_lstm", "lstm_factors", "industry_aware")
        required = {"config.yaml", "training_log.csv", "validation_metrics.json",
                    "best_checkpoint.pt", "last_checkpoint.pt", "validation_predictions.parquet",
                    "experiment_metadata.json"}
        with TemporaryDirectory() as directory:
            alignments = []
            for name in names:
                with self.subTest(model=name):
                    out = run(model_name=name, smoke=True, output_dir=directory)
                    self.assertTrue(required <= {p.name for p in out.iterdir()})
                    metadata = json.loads((out / "experiment_metadata.json").read_text())
                    self.assertEqual(metadata["status"], "complete")
                    alignments.append(metadata["alignment"])
                    log = pd.read_csv(out / "training_log.csv")
                    self.assertTrue(np.isfinite(log["train_loss"]).all())
                    self.assertTrue(np.isfinite(log["validation_loss"]).all())
                    metrics = json.loads((out / "validation_metrics.json").read_text())
                    self.assertGreater(metrics["valid_groups"], 0)
                    raw = yaml.safe_load((ROOT / yaml.safe_load(
                        (ROOT / "config/experiment.yaml").read_text())["models"][name]).read_text())
                    model = create_model(name, raw["model"])
                    optimizer = torch.optim.AdamW(model.parameters())
                    manager = CheckpointManager(out)
                    best = manager.load("best_checkpoint.pt", model, optimizer)
                    last = manager.load("last_checkpoint.pt", model, optimizer)
                    self.assertAlmostEqual(best["best_validation_rank_ic"], log.validation_rank_ic.max())
                    self.assertEqual(last["epoch"], 2)
                    self.assertEqual(best["training_config"]["random_seed"], 42)
            self.assertTrue(all(alignment == alignments[0] for alignment in alignments))


if __name__ == "__main__":
    unittest.main()
