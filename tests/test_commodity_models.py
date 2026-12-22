import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from data.commodity.fundamental_v2_dataset import FundamentalV2Dataset
from models.commodity.metrics import evaluate_predictions
from models.commodity.model import create_model, parameter_count
from models.commodity.runner import read_config, run_experiment, evaluate_checkpoint, main
from models.commodity.trainer import Trainer, make_loader

CONFIG = "config/commodity_models.yaml"
EXPECTED_BRANCHES = {
    "factor_mlp": ("factor",),
    "stock_lstm": ("stock",),
    "stock_factor": ("stock", "factor"),
    "stock_factor_commodity": ("stock", "factor", "commodity"),
    "stock_factor_fundamental": ("stock", "factor", "fundamental"),
    "full_model": ("stock", "factor", "commodity", "fundamental"),
}


class MetricTests(unittest.TestCase):
    def test_rank_ic_and_invalid_dates(self):
        rows = []
        for day, pred, labels in [
            ("2024-01-02", [1, 2, 3], [1, 2, 3]),
            ("2024-01-03", [3, 2, 1], [1, 2, 3]),
            ("2024-01-04", [1, 1, 1], [1, 2, 3]),
            ("2024-01-05", [1], [2]),
        ]:
            rows.extend(("copper", day, str(i), p, y) for i, (p, y) in enumerate(zip(pred, labels)))
        frame = pd.DataFrame(rows, columns=["commodity", "trade_date", "ticker", "prediction", "label"])
        metrics = evaluate_predictions(frame)
        error = frame.prediction - frame.label
        self.assertAlmostEqual(metrics["mae"], error.abs().mean())
        self.assertAlmostEqual(metrics["rmse"], np.sqrt((error**2).mean()))
        self.assertAlmostEqual(metrics["mean_rank_ic"], 0.)
        self.assertAlmostEqual(metrics["rank_ic_ir"], 0.)
        self.assertEqual(metrics["valid_dates"], 2)
        self.assertEqual(metrics["invalid_groups"], {"too_small": 1, "constant": 1, "nonfinite": 0})

    def test_grouping_ties_and_ir(self):
        frame = pd.DataFrame([
            ("a", "d1", "x", 1., 1.), ("a", "d1", "y", 1., 2.), ("a", "d1", "z", 3., 3.),
            ("b", "d1", "x", 2., 1.), ("b", "d1", "y", 1., 2.),
            ("a", "d2", "x", 1., 1.), ("a", "d2", "y", 2., 2.),
            ("a", "d3", "x", np.nan, 1.), ("a", "d3", "y", 2., 2.),
        ], columns=["commodity", "trade_date", "ticker", "prediction", "label"])
        metrics = evaluate_predictions(frame)
        ics = np.array([np.sqrt(3)/2, 1., -1.])
        self.assertAlmostEqual(metrics["mean_rank_ic"], ics.mean())
        self.assertAlmostEqual(metrics["rank_ic_ir"], ics.mean()/ics.std(ddof=1))
        self.assertEqual(metrics["valid_dates"], 2)
        self.assertEqual(metrics["valid_groups"], 3)
        self.assertEqual(metrics["invalid_groups"]["nonfinite"], 1)
        self.assertIsNone(evaluate_predictions(frame.iloc[:3])["rank_ic_ir"])
        with self.assertRaises(ValueError):
            evaluate_predictions(pd.concat([frame, frame.iloc[:1]]))


class RealDatasetModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.config = read_config(CONFIG)
        cls.train = FundamentalV2Dataset(commodity="copper", split="train")
        cls.val = FundamentalV2Dataset(commodity="copper", split="validation")
        cls.batch = next(iter(DataLoader(cls.train, batch_size=16)))
        cls.train_subset = Subset(cls.train, list(range(16)))
        # The validation smoke test deliberately includes complete date cross-sections.
        dates = cls.val.samples_frame.trade_date.drop_duplicates().iloc[:3]
        cls.val_subset = Subset(cls.val, cls.val.samples_frame.index[cls.val.samples_frame.trade_date.isin(dates)].tolist())

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def loaders(self):
        return (
            DataLoader(self.train_subset, batch_size=8, shuffle=True,
                       generator=torch.Generator().manual_seed(42)),
            DataLoader(self.val_subset, batch_size=8, shuffle=False),
        )

    def smoke_config(self, epochs=1):
        config = copy.deepcopy(self.config)
        config["training"]["epochs"] = epochs
        config["training"]["batch_size"] = 8
        config["training"]["device"] = "cpu"
        return config

    def test_all_architectures_forward_backward_mask_and_dimensions(self):
        dimensions = {"commodity": 32, "stock": 64, "factor": 32, "fundamental": 32}
        for name, branches in EXPECTED_BRANCHES.items():
            with self.subTest(model=name):
                model = create_model(self.config, name)
                self.assertEqual(model.branches, branches)
                self.assertEqual(tuple(model.encoders), branches)
                self.assertEqual(model.embedding_size, sum(dimensions[x] for x in branches))
                batch = {field: self.batch[field].clone() for field in model.fields}
                embeddings = model.encode(batch)
                self.assertEqual({key: tuple(x.shape) for key, x in embeddings.items()},
                                 {key: (16, dimensions[key]) for key in branches})
                prediction = model(batch)
                self.assertEqual(tuple(prediction.shape), (16, 1))
                loss = torch.nn.functional.mse_loss(prediction, self.batch["return_60d"][:, None])
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                # Force absent inputs and make their stored values NaN, Inf or extreme.
                for branch in branches:
                    batch[branch+"_mask"][0] = False
                baseline = model(batch).detach()
                for branch in branches:
                    batch[branch+"_x"][0] = float("nan")
                    batch[branch+"_x"][1][~batch[branch+"_mask"][1]] = float("inf")
                torch.testing.assert_close(model(batch), baseline)
                print(f"{name}: {parameter_count(model):,} parameters, embedding={model.embedding_size}")

    def test_fusion_dropout_modes_and_legacy_compatibility(self):
        config = copy.deepcopy(self.config)
        config["encoders"]["commodity"]["hidden_size"] = 8
        torch.manual_seed(42)
        legacy = create_model(config, "full_model").eval()
        self.assertEqual(legacy.embedding_size, 136)
        with torch.inference_mode():
            expected = legacy(self.batch)
        for probability in (0.0, 0.1, 0.2, 0.3, 0.5):
            config["fusion_dropout"] = probability
            torch.manual_seed(42)
            model = create_model(config, "full_model")
            self.assertEqual(list(model.state_dict()), list(legacy.state_dict()))
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, legacy.state_dict()[name], rtol=0, atol=0)
            model.load_state_dict(legacy.state_dict(), strict=True)
            dropouts = [m for m in model.head.modules() if isinstance(m, torch.nn.Dropout)]
            self.assertEqual(len(dropouts), 2 if probability else 0)
            self.assertTrue(all(m.p == probability for m in dropouts))
            self.assertFalse(any(isinstance(m, torch.nn.Dropout) for m in model.encoders.modules()))
            model.eval()
            with torch.inference_mode():
                torch.testing.assert_close(model(self.batch), expected, rtol=0, atol=0)
                torch.testing.assert_close(model(self.batch), expected, rtol=0, atol=0)
                model.train()
                first, second = model(self.batch), model(self.batch)
                if probability:
                    self.assertFalse(torch.equal(first, second))
                else:
                    torch.testing.assert_close(first, expected, rtol=0, atol=0)
                    torch.testing.assert_close(second, expected, rtol=0, atol=0)

    def test_commodity_lookback_uses_only_recent_steps_and_preserves_other_branches(self):
        config=copy.deepcopy(self.config)
        config["encoders"]["commodity"]["hidden_size"]=8
        config["fusion_dropout"]=0.1
        torch.manual_seed(42)
        legacy=create_model(config,"full_model").eval()
        with torch.inference_mode():
            old_output=legacy(self.batch)
            old_embeddings=legacy.encode(self.batch)
        for lookback in (5,10,20,30,60):
            selected=copy.deepcopy(config);selected["commodity_lookback"]=lookback
            torch.manual_seed(42)
            model=create_model(selected,"full_model").eval()
            self.assertEqual(model.encoders["commodity"].sequence_length,lookback)
            self.assertEqual(model.encoders["stock"].sequence_length,60)
            self.assertEqual(list(model.state_dict()),list(legacy.state_dict()))
            for key,value in model.state_dict().items():
                torch.testing.assert_close(value,legacy.state_dict()[key],rtol=0,atol=0)
            batch={k:v.clone() if isinstance(v,torch.Tensor) else v for k,v in self.batch.items()}
            batch["commodity_mask"][:,-1,0]=False
            with torch.inference_mode():
                encoded=model.encode(batch)
                expected=model.encoders["commodity"](batch["commodity_x"][:,-lookback:,:],batch["commodity_mask"][:,-lookback:,:])
                torch.testing.assert_close(encoded["commodity"],expected,rtol=0,atol=0)
                for branch in ("stock","factor","fundamental"):
                    torch.testing.assert_close(encoded[branch],old_embeddings[branch],rtol=0,atol=0)
                if lookback<60:
                    original=model(batch)
                    batch["commodity_x"][:,:-lookback,:]=1e6
                    batch["commodity_mask"][:,:-lookback,:]=False
                    torch.testing.assert_close(model(batch),original,rtol=0,atol=0)
                else:
                    torch.testing.assert_close(model(self.batch),old_output,rtol=0,atol=0)
            model.train()
            loss=model(self.batch).square().mean();loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        with self.assertRaises(ValueError):
            create_model(dict(config,commodity_lookback=61),"full_model")

    def test_mask_concatenation_preserves_quarter_order(self):
        model = create_model(self.config, "full_model")
        for branch in ("factor", "fundamental"):
            encoder = model.encoders[branch]
            x = torch.arange(12 if branch == "factor" else 24, dtype=torch.float32)
            x = x.reshape(1, 12) if branch == "factor" else x.reshape(1, 4, 6)
            mask = x.remainder(2).eq(0)
            received = []
            handle = encoder.network[0].register_forward_pre_hook(lambda module, args: received.append(args[0].detach()))
            encoder(x, mask)
            handle.remove()
            expected = torch.cat((torch.where(mask, x, 0.), mask.float()), dim=-1).flatten(1)
            torch.testing.assert_close(received[0], expected)
        self.assertIsInstance(model.head[-1], torch.nn.Linear)

    def test_all_models_smoke_training_evaluation_and_checkpoint(self):
        for name in EXPECTED_BRANCHES:
            with self.subTest(model=name), tempfile.TemporaryDirectory() as directory:
                train, val = self.loaders()
                config = self.smoke_config()
                with patch("models.commodity.runner.make_loader", side_effect=[train, val]) as loader:
                    summary = run_experiment(config, "copper", name, directory)
                    self.assertEqual([args.args[2] for args in loader.call_args_list], ["train", "validation"])
                self.assertEqual(summary["completed_epoch"], 1)
                path = Path(directory)
                best = torch.load(path/"best_checkpoint.pt", weights_only=True)
                last = torch.load(path/"last_checkpoint.pt", weights_only=True)
                self.assertEqual(best["epoch"], 1)
                self.assertEqual(last["epoch"], 1)
                for key in best["model_state_dict"]:
                    torch.testing.assert_close(best["model_state_dict"][key], last["model_state_dict"][key])
                with patch("models.commodity.runner.make_loader", return_value=val):
                    metrics = evaluate_checkpoint(path/"best_checkpoint.pt", "validation", "cpu")
                saved = json.loads((path/"validation_metrics.json").read_text())
                self.assertAlmostEqual(metrics["mae"], saved["mae"])
                self.assertEqual(metrics["samples"], len(self.val_subset))
                self.assertEqual(metrics["valid_dates"] + sum(metrics["invalid_groups"].values()), 3)
                self.assertTrue((path/"training_log.csv").exists())

    def test_actual_loader_and_batch_cli(self):
        config = self.smoke_config()
        loader = make_loader(config, "copper", "validation")
        data = next(iter(loader))
        self.assertEqual(tuple(data["fundamental_x"].shape), (8, 4, 6))
        self.assertEqual(loader.dataset.split, "validation")
        with tempfile.TemporaryDirectory() as directory:
            # Exercise the Cartesian-product orchestration without launching 48 trainings.
            def record(config, commodity, model, run_directory):
                return {"commodity": commodity, "model": model, "best_validation_mae": 1.}
            with patch("models.commodity.runner.run_experiment", side_effect=record) as run:
                with patch("sys.argv", ["runner", "--config", CONFIG, "--all", "--output-dir", directory]):
                    main()
                self.assertEqual(run.call_count, 8*6)
            result = pd.read_csv(next(Path(directory).glob("run-*/validation_comparison.csv")))
            self.assertEqual(len(result), 48)
            self.assertFalse(result.duplicated(["commodity", "model"]).any())

    def test_resume_matches_uninterrupted_and_best_mae(self):
        name = "factor_mlp"
        with tempfile.TemporaryDirectory() as split, tempfile.TemporaryDirectory() as continuous:
            first = Trainer(self.smoke_config(1), "copper", name, split)
            first.fit(*self.loaders())
            resumed = Trainer(self.smoke_config(2), "copper", name, split)
            resumed.resume(Path(split)/"last_checkpoint.pt")
            resumed.fit(*self.loaders())
            full = Trainer(self.smoke_config(2), "copper", name, continuous)
            full.fit(*self.loaders())
            a = torch.load(Path(split)/"last_checkpoint.pt", weights_only=True)
            b = torch.load(Path(continuous)/"last_checkpoint.pt", weights_only=True)
            self.assertEqual(a["history"], b["history"])
            self.assertEqual(a["scheduler_state_dict"], b["scheduler_state_dict"])
            for key in a["model_state_dict"]:
                torch.testing.assert_close(a["model_state_dict"][key], b["model_state_dict"][key], rtol=0, atol=0)
            self.assertEqual(a["best_validation_mae"], min(row["validation_mae"] for row in a["history"]))
            self.assertEqual(len(pd.read_csv(Path(split)/"training_log.csv")), 2)

    def test_selection_excludes_test_and_early_stopping(self):
        config = self.smoke_config(5)
        config["training"]["patience"] = 1
        config["training"]["scheduler"]["patience"] = 0
        with tempfile.TemporaryDirectory() as directory:
            trainer = Trainer(config, "copper", "factor_mlp", directory)
            train, val = self.loaders()
            with self.assertRaises(ValueError):
                trainer.fit(train, train)
            with patch.object(self.val, "split", "test"):
                with self.assertRaises(ValueError):
                    trainer.fit(train, val)
            frame, metrics = trainer.evaluate(val)
            with patch.object(trainer, "evaluate", return_value=(frame, metrics)):
                trainer.fit(train, val)
            self.assertEqual(trainer.completed_epoch, 2)
            self.assertEqual(trainer.best_epoch, 1)
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], .0005)


if __name__ == "__main__":
    unittest.main()
