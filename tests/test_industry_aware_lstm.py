import unittest
from hashlib import sha256
import json

import yaml

import torch
from torch import nn

from models.screening.encoders import FactorEncoder, MarketEncoder
from models.screening.factor_mlp import FactorMLP
from models.screening.industry_aware_lstm import IndustryAwareLSTM
from models.screening.industry_encoder import IndustryEncoder
from models.screening.smoke_industry_aware_lstm import diagnose_industry_aware, run_smoke
from models.screening.stock_lstm import StockLSTM
from models.screening.dataloader import build_dataloaders
from models.screening.dataset import ROOT
from models.screening.time_series_encoder import TimeSeriesEncoder


def inputs(batch=4):
    return {"stock_sequence": torch.randn(batch, 60, 8),
            "quant_factors": torch.randn(batch, 20),
            "industry_features": torch.randn(batch, 8),
            "market_features": torch.randn(batch, 3)}


class IndustryAwareTests(unittest.TestCase):
    def test_reuses_encoders_and_preserves_branch_outputs(self):
        model = IndustryAwareLSTM().eval()
        stock = StockLSTM().eval()
        factor = FactorMLP().eval()
        self.assertIsInstance(model.time_series_encoder, TimeSeriesEncoder)
        self.assertIsInstance(model.factor_encoder, FactorEncoder)
        self.assertIsInstance(model.industry_encoder, IndustryEncoder)
        self.assertIsInstance(model.market_encoder, MarketEncoder)
        model.time_series_encoder.load_state_dict(stock.time_series_encoder.state_dict())
        model.factor_encoder.load_state_dict(factor.factor_encoder.state_dict())
        model.market_encoder.load_state_dict(factor.market_encoder.state_dict())
        batch = inputs()
        history = model.time_series_encoder(batch["stock_sequence"])
        factors = model.factor_encoder(batch["quant_factors"])
        industry = model.industry_encoder(batch["industry_features"])
        market = model.market_encoder(batch["market_features"])
        torch.testing.assert_close(history, stock.time_series_encoder(batch["stock_sequence"]))
        torch.testing.assert_close(factors, factor.factor_encoder(batch["quant_factors"]))
        torch.testing.assert_close(market, factor.market_encoder(batch["market_features"]))
        expected = model.regression_head(torch.cat((history, factors, industry, market), dim=1))
        torch.testing.assert_close(model(**batch), expected)

    def test_shapes_head_and_unbounded_output(self):
        model = IndustryAwareLSTM()
        self.assertEqual([(layer.in_features, layer.out_features)
                          for layer in model.regression_head if isinstance(layer, nn.Linear)],
                         [(120, 64), (64, 32), (32, 1)])
        for size in (1, 7, 32):
            report = diagnose_industry_aware(model, inputs(size))
            self.assertEqual(report["lstm_hidden_shape"], [size, 64])
            self.assertEqual(report["factor_representation_shape"], [size, 32])
            self.assertEqual(report["industry_representation_shape"], [size, 16])
            self.assertEqual(report["market_representation_shape"], [size, 8])
            self.assertEqual(report["fusion_shape"], [size, 120])
            self.assertEqual(report["output_shape"], [size, 1])
            self.assertEqual(sum(report["component_parameters"].values()), report["total_parameters"])
            self.assertTrue(report["predictions_finite"])
        with torch.no_grad():
            model.regression_head[-1].weight.zero_()
            model.regression_head[-1].bias.fill_(-4)
        self.assertEqual(model(**inputs(1)).item(), -4)

    def test_configurable_hidden_dimensions(self):
        model = IndustryAwareLSTM(input_size=4, hidden_size=12, window_length=10, factor_dim=6,
                                factor_hidden_dims=(15, 5), market_dim=2, market_hidden_dim=3,
                                industry_dim=5, industry_hidden_dims=(9, 4),
                                head_hidden_dims=(16, 7), dropout=.1)
        result = model(torch.randn(3, 10, 4), torch.randn(3, 6), torch.randn(3, 5), torch.randn(3, 2))
        self.assertEqual(result.shape, (3, 1))

    def test_rejects_wrong_shapes_and_missing_values(self):
        model = IndustryAwareLSTM()
        cases = [
            ("stock_sequence", torch.ones(4, 59, 8)),
            ("quant_factors", torch.ones(4, 19)),
            ("industry_features", torch.ones(4, 9)),
            ("industry_features", torch.full((4, 8), float("nan"))),
            ("industry_features", torch.full((4, 8), float("inf"))),
            ("market_features", torch.ones(3, 3)),
            ("stock_sequence", torch.full((4, 60, 8), float("nan"))),
            ("quant_factors", torch.full((4, 20), float("inf"))),
            ("market_features", torch.full((4, 3), float("nan"))),
        ]
        for field, tensor in cases:
            with self.subTest(field=field):
                batch = inputs()
                batch[field] = tensor
                with self.assertRaises(ValueError):
                    model(**batch)

    def test_diagnostics_are_non_mutating(self):
        model = IndustryAwareLSTM()
        model.factor_encoder.eval()
        modes = [m.training for m in model.modules()]
        batch = inputs()
        rng = torch.get_rng_state()
        diagnose_industry_aware(model, batch)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(modes, [m.training for m in model.modules()])
        for module in model.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_real_train_batch_smoke_repeats_and_updates_all_components(self):
        first, second = run_smoke(), run_smoke()
        self.assertEqual(first, second)
        self.assertEqual(first["split"], "train")
        self.assertEqual(first["output_shape"], [32, 1])
        self.assertEqual(first["loss_target_shape"], [32, 1])
        self.assertTrue(all(first["components_updated"].values()))
        self.assertTrue(first["post_update_predictions_finite"])
        baseline = yaml.safe_load((ROOT / "config/lstm_factor.yaml").read_text())
        baseline_loaders = build_dataloaders(ROOT / baseline["data_config"])
        for loader in baseline_loaders.values():
            dataset = loader.dataset
            ids = sorted((ticker, dataset.sessions[position].date().isoformat(), industry)
                         for ticker, position, label, industry in dataset.samples)
            self.assertEqual(
                sha256(json.dumps(ids).encode()).hexdigest(),
                first["data_audit"]["splits"][dataset.split]["sample_ids_sha256"],
            )
        self.assertEqual(first["total_parameters"], 33873)
        self.assertEqual(first["component_parameters"]["industry_encoder"], 1616)
        self.assertEqual(first["component_parameters"]["regression_head"], 9857)
        for split in first["data_audit"]["splits"].values():
            self.assertEqual(split["industry_alignment"], "passed")
            self.assertEqual(split["mask_fields"], [])
            for group in split["groups"].values():
                self.assertEqual(group["nan"], 0)
                self.assertEqual(group["inf"], 0)
                self.assertEqual(group["dtype"], "float32")
        for step in first["gradient_norms"]:
            self.assertTrue(all(value > 0 for value in step.values()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable on this machine")
    def test_cuda_forward_backward(self):
        model = IndustryAwareLSTM().cuda()
        batch = {name: value.cuda() for name, value in inputs(2).items()}
        model(**batch).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
